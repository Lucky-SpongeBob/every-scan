#!/usr/bin/env python3
"""Read-only live BEV observer for semantic topology shadow mode.

This node intentionally has no motion publisher.  It consumes the overlay-free
global BEV safety image and current semantic detections, runs the topology MVP
at low frequency, and records what the graph would report.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String

from semantic_topology.extractor import TopologyConfig
from semantic_topology.fallback import (
    FrontierFallbackConfig,
    build_verified_frontier_fallback,
)
from semantic_topology.global_bev import (
    GlobalBEVConfig,
    SessionGlobalBEV,
    viewport_observation_state,
)
from semantic_topology.memory import (
    MapCorrection,
    MemoryConfig,
    SemanticTopologyMemory,
)
from semantic_topology.planner import TopologyPlanner
from semantic_topology.renderer import (
    render_topology_overlay,
    summarize_topology,
)
from semantic_topology.shadow import (
    BoundedJsonlRecorder,
    ShadowStabilityMetrics,
    build_shadow_record,
    semantic_object_signature,
    snapshot_from_safety_image,
)
from semantic_topology.verification import (
    verify_next_topology_leg,
    verify_topology_plan,
)


DEFAULT_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)


class SemanticTopologyObserverNode(Node):
    def __init__(self, args):
        super().__init__("semantic_topology_observer")
        self.args = args
        # The production BEV viewport follows the robot.  Topology instead
        # operates on a session-global canvas and must retain every observed
        # connected component, not only the component containing the robot.
        self.global_bev = SessionGlobalBEV(
            GlobalBEVConfig(
                resolution_m=float(
                    args.global_topology_resolution_m
                ),
                confirmation_updates=int(
                    args.global_topology_confirmations
                ),
                reversal_confirmations=int(
                    args.global_topology_reversal_confirmations
                ),
                max_dimension=int(
                    args.global_topology_max_dimension
                ),
            )
        )
        self.memory = SemanticTopologyMemory(
            topology_config=TopologyConfig(
                restrict_to_robot_component=False,
            ),
            memory_config=MemoryConfig(
                stale_after_misses=int(
                    args.node_stale_after_misses
                ),
                expire_after_misses=int(
                    args.node_expire_after_misses
                ),
            ),
        )
        self.planner = TopologyPlanner(self.memory)
        self.stability_metrics = ShadowStabilityMetrics()
        self.frontier_fallback_config = FrontierFallbackConfig(
            window_range_m=float(
                args.frontier_fallback_window_range_m
            ),
            window_size=int(
                args.frontier_fallback_window_size
            ),
            min_range_m=float(
                args.frontier_fallback_min_range_m
            ),
            max_range_m=float(
                args.frontier_fallback_max_range_m
            ),
            max_candidates=int(
                args.frontier_fallback_max_candidates
            ),
        )
        self.recorder = BoundedJsonlRecorder(
            args.record_path,
            latest_path=args.latest_path,
            max_bytes=args.record_max_bytes,
        )
        self.target_label = str(args.target_label or "").strip()
        self._query_generation = 0
        self._last_query_generation = -1

        self._latest_image = None
        self._latest_image_stamp = None
        self._latest_image_received_at = None
        self._latest_meta = None
        self._latest_meta_stamp = None
        self._latest_meta_received_at = None
        self._semantic_objects = []
        self._semantic_objects_received_at = None
        self._semantic_signature = ()
        self._last_observation_at = 0.0
        self._last_revision = None
        self._last_error = ""
        self._node_started_at = time.time()
        self._applied_correction_stamps = set()
        self._applied_correction_order = deque()
        self._map_correction_count = 0
        self._last_map_correction = None

        self.status_pub = self.create_publisher(
            String,
            args.status_topic,
            DEFAULT_QOS,
        )
        self.summary_pub = self.create_publisher(
            String,
            args.summary_topic,
            10,
        )
        self.overlay_pub = self.create_publisher(
            Image,
            args.overlay_topic,
            DEFAULT_QOS,
        )
        self.create_subscription(
            Image,
            args.global_safety_image_topic,
            self._image_callback,
            DEFAULT_QOS,
        )
        self.create_subscription(
            String,
            args.global_meta_topic,
            self._meta_callback,
            10,
        )
        correction_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            TransformStamped,
            args.map_correction_topic,
            self._map_correction_callback,
            correction_qos,
        )
        semantic_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            String,
            args.semantic_objects_topic,
            self._semantic_objects_callback,
            semantic_qos,
        )
        self.create_subscription(
            String,
            args.query_topic,
            self._query_callback,
            10,
        )
        self.timer = self.create_timer(
            max(0.1, float(args.interval)),
            self._process,
        )
        self.get_logger().info(
            "Semantic topology shadow observer ready; "
            "motion_commands_published=false, update=%.2fs, "
            "viewport_size=%d, global_max=%d, global_resolution=%.3fm"
            % (
                float(args.interval),
                int(args.processing_size),
                int(args.global_topology_max_dimension),
                float(args.global_topology_resolution_m),
            )
        )

    def _image_callback(self, message):
        try:
            image = _image_message_to_bgr(message)
        except ValueError as exc:
            self.get_logger().warning(
                "Rejected global BEV safety image: %s" % exc
            )
            return
        self._latest_image = image
        self._latest_image_stamp = _stamp_value(message.header.stamp)
        self._latest_image_received_at = time.monotonic()

    def _meta_callback(self, message):
        try:
            meta = json.loads(message.data)
        except (TypeError, ValueError) as exc:
            self.get_logger().warning(
                "Rejected global BEV metadata: %s" % exc
            )
            return
        if not isinstance(meta, dict):
            return
        self._latest_meta = meta
        try:
            self._latest_meta_stamp = float(meta.get("stamp", 0.0))
        except (TypeError, ValueError):
            self._latest_meta_stamp = 0.0
        self._latest_meta_received_at = time.monotonic()

    def _map_correction_callback(self, message):
        try:
            correction = _map_correction_values(message)
        except ValueError as exc:
            self.get_logger().warning(
                "Ignored invalid topology map correction: %s" % exc
            )
            return
        stamp_key = (
            int(message.header.stamp.sec),
            int(message.header.stamp.nanosec),
        )
        stamp_seconds = float(stamp_key[0]) + float(stamp_key[1]) * 1e-9
        if (
            stamp_seconds > 0.0
            and stamp_seconds < self._node_started_at - 0.25
        ):
            return
        if stamp_key in self._applied_correction_stamps:
            return
        dx, dy, dyaw_rad = correction
        self.global_bev.apply_map_correction(
            dx,
            dy,
            dyaw_rad,
        )
        self.memory.record_map_correction(
            MapCorrection(
                dx=dx,
                dy=dy,
                dyaw_rad=dyaw_rad,
            )
        )
        # Any image/meta captured before this callback belongs to the old
        # coordinate frame.  Do not merge it back into the transformed canvas.
        self._latest_image = None
        self._latest_image_stamp = None
        self._latest_image_received_at = None
        self._latest_meta = None
        self._latest_meta_stamp = None
        self._latest_meta_received_at = None
        self._semantic_objects = []
        self._semantic_objects_received_at = None
        self._semantic_signature = ()
        self._applied_correction_stamps.add(stamp_key)
        self._applied_correction_order.append(stamp_key)
        while len(self._applied_correction_order) > 1024:
            expired = self._applied_correction_order.popleft()
            self._applied_correction_stamps.discard(expired)
        self._map_correction_count += 1
        self._last_map_correction = {
            "dx": round(float(dx), 6),
            "dy": round(float(dy), 6),
            "dyaw_rad": round(float(dyaw_rad), 6),
            "stamp": round(
                float(message.header.stamp.sec)
                + float(message.header.stamp.nanosec) * 1e-9,
                6,
            ),
            "count": int(self._map_correction_count),
        }
        self.get_logger().warning(
            "Applied topology map correction: dx=%.3fm dy=%.3fm "
            "yaw=%.2fdeg; canvas and graph transformed, navigation edges "
            "require current-BEV revalidation"
            % (
                float(dx),
                float(dy),
                float(dyaw_rad) * 180.0 / 3.141592653589793,
            )
        )

    def _semantic_objects_callback(self, message):
        try:
            payload = json.loads(message.data)
        except (TypeError, ValueError):
            return
        objects = (
            payload.get("objects")
            if isinstance(payload, dict)
            else payload
        )
        if not isinstance(objects, list):
            objects = []
        self._semantic_objects = [
            dict(item) for item in objects if isinstance(item, dict)
        ]
        self._semantic_objects_received_at = time.monotonic()
        self._semantic_signature = semantic_object_signature(
            self._semantic_objects
        )

    def _query_callback(self, message):
        text = str(message.data).strip()
        if not text:
            self.target_label = ""
        elif text.startswith("{"):
            try:
                payload = json.loads(text)
            except ValueError:
                self.get_logger().warning(
                    "Ignored invalid shadow query JSON"
                )
                return
            if not isinstance(payload, dict):
                return
            self.target_label = str(
                payload.get("target_label", "")
            ).strip()
        else:
            self.target_label = text
        self._query_generation += 1
        self.get_logger().info(
            "Shadow query target updated to %r; no motion target published"
            % self.target_label
        )

    def _process(self):
        now = time.monotonic()
        if now - self._last_observation_at < max(
            0.5,
            float(self.args.minimum_interval),
        ):
            return
        if (
            self._latest_image is None
            or self._latest_meta is None
            or self._latest_image_received_at is None
            or self._latest_meta_received_at is None
        ):
            return
        image_age = now - self._latest_image_received_at
        meta_age = now - self._latest_meta_received_at
        if (
            image_age > float(self.args.max_source_age_s)
            or meta_age > float(self.args.max_source_age_s)
        ):
            return
        if abs(
            float(self._latest_image_stamp or 0.0)
            - float(self._latest_meta_stamp or 0.0)
        ) > max(0.005, float(self.args.stamp_tolerance_s)):
            return

        semantic_objects = list(self._semantic_objects)
        if (
            self._semantic_objects_received_at is None
            or now - self._semantic_objects_received_at
            > float(self.args.semantic_objects_max_age_s)
        ):
            semantic_objects = []

        started = time.monotonic()
        try:
            viewport_snapshot, viewport_source = (
                snapshot_from_safety_image(
                    self._latest_image,
                    self._latest_meta,
                    processing_size=int(self.args.processing_size),
                    stamp_override=self._latest_image_stamp,
                )
            )
            snapshot = self.global_bev.update(viewport_snapshot)
            if not np.any(snapshot.walkable):
                return
            if snapshot.robot_xy is not None:
                robot_pixel = snapshot.world_to_pixel(
                    *snapshot.robot_xy
                )
                if (
                    robot_pixel is None
                    or not bool(
                        snapshot.walkable[
                            robot_pixel[1],
                            robot_pixel[0],
                        ]
                    )
                ):
                    # A new epoch or the first viewport needs one more
                    # revision to pass the global canvas confirmation rule.
                    return
            global_diagnostics = self.global_bev.diagnostics()
            source = {
                "revision": int(viewport_source["revision"]),
                "map_epoch": int(viewport_source["map_epoch"]),
                "source_size": int(viewport_source["source_size"]),
                "processing_size": max(
                    int(snapshot.width),
                    int(snapshot.height),
                ),
                "processing_resolution_m": round(
                    float(snapshot.resolution_m),
                    6,
                ),
                "view_range_m": round(
                    float(
                        max(snapshot.width, snapshot.height)
                        * snapshot.resolution_m
                    ),
                    6,
                ),
                "center_xy": [
                    round(
                        float(
                            snapshot.origin_x
                            + snapshot.width * snapshot.resolution_m / 2.0
                        ),
                        6,
                    ),
                    round(
                        float(
                            snapshot.origin_y
                            + snapshot.height * snapshot.resolution_m / 2.0
                        ),
                        6,
                    ),
                ],
                "walkable_cells": int(
                    np.count_nonzero(snapshot.walkable)
                ),
                "blocked_cells": int(
                    np.count_nonzero(snapshot.blocked)
                ),
                "unknown_cells": int(
                    np.count_nonzero(snapshot.unknown)
                ),
                "current_viewport": viewport_source,
                "global_memory": global_diagnostics,
            }
            topology = self.memory.update(
                snapshot,
                semantic_objects=semantic_objects,
            )
            viewport_state_counts = {}
            for node in topology.nodes.values():
                state = viewport_observation_state(
                    viewport_snapshot,
                    node.anchor_xy,
                )
                node.evidence["viewport_observation"] = state
                viewport_state_counts[state] = (
                    viewport_state_counts.get(state, 0) + 1
                )
            summary = summarize_topology(topology, compact=False)
            exploration_plan = self.planner.plan_unknown_target(
                self.target_label or "unspecified_target"
            )
            exploration_memory_verification = verify_topology_plan(
                snapshot,
                topology,
                exploration_plan,
                config=None,
            )
            exploration_verification = verify_next_topology_leg(
                viewport_snapshot,
                topology,
                exploration_plan,
                config=None,
            )
            target_plan = None
            target_verification = None
            target_memory_verification = None
            if self.target_label:
                target_plan = self.planner.plan(self.target_label)
                target_memory_verification = verify_topology_plan(
                    snapshot,
                    topology,
                    target_plan,
                    config=None,
                )
                target_verification = verify_next_topology_leg(
                    viewport_snapshot,
                    topology,
                    target_plan,
                    config=None,
                )
            primary_plan = (
                target_plan
                if target_plan is not None
                else exploration_plan
            )
            primary_verification = (
                target_verification
                if target_plan is not None
                else exploration_verification
            )
            fallback_requested = (
                not primary_plan.route_node_ids
                or primary_verification is None
                or not primary_verification.valid
            )
            fallback_plan = None
            if fallback_requested:
                fallback_plan = build_verified_frontier_fallback(
                    viewport_snapshot,
                    semantic_objects,
                    config=self.frontier_fallback_config,
                )
            fallback_verified = bool(
                isinstance(fallback_plan, dict)
                and fallback_plan.get("status")
                == "verified_frontier_available"
            )
            runtime_stability = self.stability_metrics.update(
                active_node_ids=[
                    node.id for node in topology.active_nodes()
                ],
                active_edge_count=len(topology.active_edges()),
                topology_route_available=bool(
                    primary_plan.route_node_ids
                ),
                topology_route_verified=bool(
                    primary_verification is not None
                    and primary_verification.valid
                ),
                fallback_requested=fallback_requested,
                fallback_verified=fallback_verified,
            )
            record = build_shadow_record(
                observed_at=time.time(),
                update_duration_ms=(time.monotonic() - started) * 1000.0,
                source=source,
                topology_payload=topology.to_dict(),
                summary=summary,
                exploration_plan=exploration_plan.to_dict(),
                exploration_verification=exploration_verification.to_dict(),
                target_label=self.target_label,
                target_plan=(
                    target_plan.to_dict()
                    if target_plan is not None
                    else None
                ),
                target_verification=(
                    target_verification.to_dict()
                    if target_verification is not None
                    else None
                ),
                source_age_s=image_age,
                fallback_plan=fallback_plan,
                runtime_stability=runtime_stability,
                diagnostics={
                    "semantic_objects_received": len(semantic_objects),
                    "semantic_object_signature_size": len(
                        self._semantic_signature
                    ),
                    "target_query_generation": self._query_generation,
                    "node_has_motion_publishers": False,
                    "topology_scope": "session_global_bev",
                    "robot_component_restriction": False,
                    "viewport_node_states": viewport_state_counts,
                    "verification_scope": (
                        "current_live_viewport_next_leg"
                    ),
                    "memory_route_global_valid": bool(
                        (
                            target_memory_verification
                            if target_memory_verification is not None
                            else exploration_memory_verification
                        ).valid
                    ),
                    "memory_route_global_reason": str(
                        (
                            target_memory_verification
                            if target_memory_verification is not None
                            else exploration_memory_verification
                        ).reason
                    ),
                    "live_leg_reason": str(
                        (
                            primary_verification.reason
                            if primary_verification is not None
                            else "no_primary_verification"
                        )
                    ),
                    "map_corrections_applied": int(
                        self._map_correction_count
                    ),
                    "last_map_correction": (
                        dict(self._last_map_correction)
                        if isinstance(self._last_map_correction, dict)
                        else None
                    ),
                    "fallback_requested": bool(fallback_requested),
                    "fallback_status": (
                        fallback_plan.get("status")
                        if isinstance(fallback_plan, dict)
                        else None
                    ),
                },
            )
            self.recorder.write(record)
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                )
            )
            self.summary_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "mode": "shadow_observation",
                            "control_impact": "none",
                            "observed_at": record["observed_at"],
                            "source": source,
                            "summary": summary,
                            "exploration_plan": record[
                                "exploration_plan"
                            ],
                            "exploration_verification": record[
                                "exploration_verification"
                            ],
                            "target_label": self.target_label,
                            "target_plan": record["target_plan"],
                            "target_verification": record[
                                "target_verification"
                            ],
                            "fallback_plan": record[
                                "fallback_plan"
                            ],
                            "runtime_stability": record[
                                "runtime_stability"
                            ],
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                )
            )
            overlay = render_topology_overlay(
                snapshot,
                topology,
                minimum_width=int(self.args.overlay_width),
                fallback_plan=fallback_plan,
            )
            image_message = Image()
            image_message.header.stamp = (
                self.get_clock().now().to_msg()
            )
            image_message.header.frame_id = "world"
            image_message.height = int(overlay.shape[0])
            image_message.width = int(overlay.shape[1])
            image_message.encoding = "bgr8"
            image_message.is_bigendian = 0
            image_message.step = int(overlay.shape[1] * 3)
            image_message.data = overlay.tobytes()
            self.overlay_pub.publish(image_message)
            self._last_observation_at = time.monotonic()
            self._last_revision = int(snapshot.revision)
            self._last_error = ""
            self._last_query_generation = self._query_generation
            self.get_logger().info(
                "Shadow topology revision=%d nodes=%d active=%d "
                "canvas=%dx%d route=%s fallback=%s "
                "duration=%.0fms; recorded only, no motion"
                % (
                    int(snapshot.revision),
                    len(topology.nodes),
                    len(topology.active_nodes()),
                    int(snapshot.width),
                    int(snapshot.height),
                    (
                        "verified"
                        if (
                            primary_verification is not None
                            and primary_verification.valid
                        )
                        else "unavailable"
                    ),
                    (
                        str(fallback_plan.get("status"))
                        if isinstance(fallback_plan, dict)
                        else "not_needed"
                    ),
                    (time.monotonic() - started) * 1000.0,
                )
            )
        except Exception as exc:
            elapsed = (time.monotonic() - started) * 1000.0
            message = "%s: %s" % (type(exc).__name__, exc)
            self._last_error = message
            self._last_observation_at = time.monotonic()
            self.get_logger().warning(
                "Shadow topology update failed in %.0fms: %s"
                % (elapsed, message)
            )
            try:
                self.recorder.write_error(
                    message,
                    {
                        "source_revision": (
                            self._latest_meta.get("revision")
                            if isinstance(self._latest_meta, dict)
                            else None
                        ),
                        "image_age_s": image_age,
                        "meta_age_s": meta_age,
                    },
                )
            except Exception:
                pass


def _image_message_to_bgr(message):
    if message.encoding not in ("bgr8", "rgb8"):
        raise ValueError(
            "unsupported encoding %r" % str(message.encoding)
        )
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    if height <= 0 or width <= 0 or step < width * 3:
        raise ValueError("invalid image geometry")
    raw = np.frombuffer(message.data, dtype=np.uint8)
    expected = step * height
    if raw.size < expected:
        raise ValueError("image payload is shorter than step * height")
    rows = raw[:expected].reshape((height, step))
    image = rows[:, :width * 3].reshape((height, width, 3)).copy()
    if message.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image


def _stamp_value(stamp):
    return float(int(stamp.sec)) + float(int(stamp.nanosec)) * 1e-9


def _map_correction_values(message):
    transform = message.transform
    translation = transform.translation
    rotation = transform.rotation
    values = (
        float(translation.x),
        float(translation.y),
        float(rotation.x),
        float(rotation.y),
        float(rotation.z),
        float(rotation.w),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite map correction")
    qx, qy, qz, qw = values[2:]
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        raise ValueError("zero map correction quaternion")
    yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    return values[0], values[1], yaw


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--global-safety-image-topic",
        default="/bev_map/global_safety_image",
    )
    parser.add_argument(
        "--global-meta-topic",
        default="/bev_map/global_meta",
    )
    parser.add_argument(
        "--map-correction-topic",
        default="/LIO/pgo/map_correction",
    )
    parser.add_argument(
        "--semantic-objects-topic",
        default="/vlm_pixel_shadow/semantic_objects",
    )
    parser.add_argument(
        "--query-topic",
        default="/semantic_topology/shadow_query",
        help="diagnostic shadow query only; never sends a navigation goal",
    )
    parser.add_argument(
        "--status-topic",
        default="/semantic_topology/shadow_status",
    )
    parser.add_argument(
        "--summary-topic",
        default="/semantic_topology/summary",
    )
    parser.add_argument(
        "--overlay-topic",
        default="/semantic_topology/overlay",
    )
    parser.add_argument(
        "--record-path",
        default=os.environ.get(
            "SCAN_TOPOLOGY_RECORD_PATH",
            "/tmp/scan_planner_local_logs/"
            "semantic_topology_shadow.jsonl",
        ),
    )
    parser.add_argument(
        "--latest-path",
        default=os.environ.get(
            "SCAN_TOPOLOGY_LATEST_PATH",
            "/tmp/scan_planner_local_logs/"
            "semantic_topology_shadow_latest.json",
        ),
    )
    parser.add_argument(
        "--record-max-bytes",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_TOPOLOGY_RECORD_MAX_BYTES",
                str(5 * 1024 * 1024),
            )
        ),
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=float(
            os.environ.get("SCAN_SEMANTIC_TOPOLOGY_INTERVAL", "3.0")
        ),
    )
    parser.add_argument(
        "--minimum-interval",
        type=float,
        default=float(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_MIN_INTERVAL",
                "2.5",
            )
        ),
    )
    parser.add_argument(
        "--processing-size",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_SIZE",
                "256",
            )
        ),
    )
    parser.add_argument(
        "--overlay-width",
        type=int,
        default=768,
    )
    parser.add_argument(
        "--max-source-age-s",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--semantic-objects-max-age-s",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--stamp-tolerance-s",
        type=float,
        default=0.005,
    )
    parser.add_argument(
        "--global-topology-resolution-m",
        type=float,
        default=float(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_GLOBAL_RESOLUTION_M",
                "0.08",
            )
        ),
    )
    parser.add_argument(
        "--global-topology-confirmations",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_GLOBAL_CONFIRMATIONS",
                "2",
            )
        ),
    )
    parser.add_argument(
        "--global-topology-reversal-confirmations",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_GLOBAL_REVERSAL_CONFIRMATIONS",
                "3",
            )
        ),
    )
    parser.add_argument(
        "--global-topology-max-dimension",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_GLOBAL_MAX_DIMENSION",
                "320",
            )
        ),
    )
    parser.add_argument(
        "--node-stale-after-misses",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_NODE_STALE_MISSES",
                "12",
            )
        ),
    )
    parser.add_argument(
        "--node-expire-after-misses",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_SEMANTIC_TOPOLOGY_NODE_EXPIRE_MISSES",
                "200",
            )
        ),
    )
    parser.add_argument(
        "--frontier-fallback-window-range-m",
        type=float,
        default=12.0,
    )
    parser.add_argument(
        "--frontier-fallback-window-size",
        type=int,
        default=160,
    )
    parser.add_argument(
        "--frontier-fallback-min-range-m",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--frontier-fallback-max-range-m",
        type=float,
        default=5.5,
    )
    parser.add_argument(
        "--frontier-fallback-max-candidates",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--target-label",
        default=os.environ.get(
            "SCAN_SEMANTIC_TOPOLOGY_TARGET",
            "",
        ),
        help="optional read-only query recorded by shadow planning",
    )
    return parser.parse_args()


def main():
    cv2.setNumThreads(1)
    rclpy.init(args=None)
    node = None
    try:
        node = SemanticTopologyObserverNode(parse_args())
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
