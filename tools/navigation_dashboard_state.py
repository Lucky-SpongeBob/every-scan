#!/usr/bin/env python3
"""Thread-safe state helpers for the autonomous-navigation dashboard.

This module intentionally has no ROS dependency so the event normalization,
retention, and image-health behavior can be tested without a running robot.
"""

from collections import OrderedDict, deque
from copy import deepcopy
import hashlib
import json
import math
import threading
import time


SCHEMA_VERSION = 1
DEFAULT_EVENT_LIMIT = 1000
DEFAULT_RESPONSE_LIMIT = 250
DEFAULT_STALE_AFTER_S = 3.0
DEFAULT_MAP_STALE_AFTER_S = 300.0
TOPOLOGY_STALE_AFTER_S = 8.0
ROBOT_STALE_AFTER_S = 2.0
BATTERY_STALE_AFTER_S = 5.0
BEV_EXECUTION_WAYPOINT_RADIUS_M = 0.35
BEV_EXECUTION_WAYPOINT_HOLD_S = 0.75
BEV_EXECUTION_MIN_SEND_INTERVAL_S = 0.7
BEV_EXECUTION_GOAL_RADIUS_M = 0.45
BEV_EXECUTION_GOAL_HOLD_S = 1.2
BEV_EXECUTION_MIN_DURATION_S = 2.0
BEV_EXECUTION_SETTLE_LINEAR_SPEED_MPS = 0.08
BEV_EXECUTION_SETTLE_YAW_RATE_RADPS = 0.12

BEV_ROUTE_MIN_SEGMENT_M = 0.8
BEV_ROUTE_TURN_ANGLE_RAD = math.radians(20.0)

IMAGE_KEYS = (
    "front_raw",
    "front_overlay",
    "panorama_raw",
    "panorama_overlay",
    "geometric_map",
    "topology_overlay",
)

MAP_META_KEYS = ("geometric",)

SEVERITIES = ("info", "success", "warning", "error")


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def json_safe(value, depth=0):
    """Convert arbitrary event values into bounded, JSON-serializable data."""
    if depth > 12:
        return "<max-depth>"
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        return "<bytes:%d>" % len(value)
    if isinstance(value, dict):
        return {
            str(key): json_safe(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [
            json_safe(item, depth + 1)
            for item in list(value)[:500]
        ]
    try:
        return str(value)
    except Exception:
        return "<unprintable>"


def parse_json_object(raw):
    """Parse a JSON object and return an empty dict for invalid input."""
    if isinstance(raw, dict):
        return deepcopy(raw)
    try:
        parsed = json.loads(str(raw))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _xy_pair(value):
    if isinstance(value, dict):
        value = (
            value.get("x", value.get("world_x")),
            value.get("y", value.get("world_y")),
        )
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x = _finite_number(value[0])
    y = _finite_number(value[1])
    if x is None or y is None:
        return None
    return x, y


def extract_map_projection(payload, received_at=None):
    """Return the compact geometry needed for clicks and overlays."""
    payload = payload if isinstance(payload, dict) else {}
    size = _finite_number(payload.get("size"))
    view_range = _finite_number(payload.get("view_range_m"))
    center_x = _finite_number(payload.get("center_x"))
    center_y = _finite_number(payload.get("center_y"))
    map_rect = payload.get("map_rect")
    if size is None or view_range is None or center_x is None or center_y is None:
        return None
    if view_range <= 0.0 or size <= 0.0:
        return None
    if not isinstance(map_rect, (list, tuple)) or len(map_rect) < 4:
        return None
    try:
        left = int(round(float(map_rect[0])))
        top = int(round(float(map_rect[1])))
        width = int(round(float(map_rect[2])))
        height = int(round(float(map_rect[3])))
    except (TypeError, ValueError, OverflowError):
        return None
    if width <= 1 or height <= 1:
        return None
    return {
        "size": int(round(size)),
        "map_rect": [left, top, width, height],
        "center_x": center_x,
        "center_y": center_y,
        "view_range_m": view_range,
        "robot_x": _finite_number(payload.get("robot_x")),
        "robot_y": _finite_number(payload.get("robot_y")),
        "robot_yaw": _finite_number(payload.get("robot_yaw")),
        "source_stamp": _finite_number(payload.get("stamp")),
        "received_at": (
            time.time()
            if received_at is None
            else float(received_at)
        ),
        "candidate_count": len(payload.get("candidates") or []),
        "semantic_count": len(payload.get("semantic_objects") or []),
    }


def normalized_map_to_world(projection, norm_x, norm_y):
    """Convert coordinates inside the map rectangle to world metres."""
    if not isinstance(projection, dict):
        return None
    x = _finite_number(norm_x)
    y = _finite_number(norm_y)
    if x is None or y is None or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    center_x = _finite_number(projection.get("center_x"))
    center_y = _finite_number(projection.get("center_y"))
    view_range = _finite_number(projection.get("view_range_m"))
    if (
        center_x is None
        or center_y is None
        or view_range is None
        or view_range <= 0.0
    ):
        return None
    return {
        "x": center_x + (x - 0.5) * view_range,
        "y": center_y + (0.5 - y) * view_range,
    }


def normalize_topology_summary(payload, received_at=None):
    """Compact the read-only shadow topology message for the dashboard."""
    payload = payload if isinstance(payload, dict) else {}
    source = payload.get("source")
    source = source if isinstance(source, dict) else {}
    summary = payload.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    rooms = _compact_topology_regions(
        summary.get("rooms"),
        include_objects=True,
    )
    corridors = _compact_topology_regions(
        summary.get("corridors"),
    )
    portals = _compact_topology_regions(
        summary.get("portals"),
    )
    objects = []
    for item in _bounded_items(summary.get("objects"), 32):
        if not isinstance(item, dict):
            continue
        objects.append(
            {
                "id": str(item.get("id") or ""),
                "label": str(item.get("label") or ""),
                "confidence": _finite_number(item.get("confidence")),
                "room_id": (
                    str(item.get("room_id"))
                    if item.get("room_id") is not None
                    else None
                ),
            }
        )
    exploration_plan = _compact_topology_plan(
        payload.get("exploration_plan")
    )
    exploration_verification = _compact_topology_verification(
        payload.get("exploration_verification")
    )
    target_plan = _compact_topology_plan(payload.get("target_plan"))
    target_verification = _compact_topology_verification(
        payload.get("target_verification")
    )
    fallback_plan = _compact_topology_fallback(
        payload.get("fallback_plan")
    )
    received = (
        time.time()
        if received_at is None
        else float(received_at)
    )
    revision = _finite_number(source.get("revision"))
    processing_size = _finite_number(source.get("processing_size"))
    resolution = _finite_number(source.get("processing_resolution_m"))
    epoch = _finite_number(source.get("map_epoch"))
    return {
        "available": bool(source or summary),
        "mode": str(payload.get("mode") or "shadow_observation"),
        "control_impact": str(
            payload.get("control_impact") or "none"
        ),
        "motion_commands_published": bool(
            payload.get("motion_commands_published", False)
        ),
        "received_at": received,
        "stale_after_s": TOPOLOGY_STALE_AFTER_S,
        "source": {
            "revision": (
                int(round(revision))
                if revision is not None
                else None
            ),
            "map_epoch": (
                int(round(epoch)) if epoch is not None else None
            ),
            "processing_size": (
                int(round(processing_size))
                if processing_size is not None
                else None
            ),
            "processing_resolution_m": resolution,
        },
        "summary": {
            "current_region_id": (
                str(summary.get("current_region_id"))
                if summary.get("current_region_id") is not None
                else None
            ),
            "counts": {
                "rooms": len(rooms),
                "corridors": len(corridors),
                "portals": len(portals),
                "objects": len(objects),
            },
            "rooms": rooms,
            "corridors": corridors,
            "portals": portals,
            "objects": objects,
        },
        "exploration_plan": exploration_plan,
        "exploration_verification": exploration_verification,
        "target_label": str(payload.get("target_label") or ""),
        "target_plan": target_plan,
        "target_verification": target_verification,
        "fallback_plan": fallback_plan,
    }


def _bounded_items(value, limit):
    if not isinstance(value, (list, tuple)):
        return []
    return list(value[:max(0, int(limit))])


def _compact_topology_regions(value, include_objects=False):
    result = []
    for item in _bounded_items(value, 24):
        if not isinstance(item, dict):
            continue
        record = {
            "id": str(item.get("id") or ""),
            "label": str(item.get("label") or ""),
            "state": (
                str(item.get("state"))
                if item.get("state") is not None
                else None
            ),
        }
        length = _finite_number(item.get("length_m"))
        if length is not None:
            record["length_m"] = length
        width = _finite_number(item.get("width_m"))
        if width is not None:
            record["width_m"] = width
        if include_objects:
            record["objects"] = [
                str(object_label)
                for object_label in _bounded_items(
                    item.get("objects"),
                    16,
                )
            ]
        result.append(record)
    return result


def _compact_topology_plan(value):
    if not isinstance(value, dict) or not value:
        return None
    route = []
    for item in _bounded_items(value.get("route"), 24):
        if not isinstance(item, dict):
            continue
        route.append(
            {
                "node_id": str(item.get("node_id") or ""),
                "kind": str(item.get("kind") or ""),
                "label": str(item.get("label") or ""),
            }
        )
    return {
        "status": str(value.get("status") or ""),
        "current_region_id": (
            str(value.get("current_region_id"))
            if value.get("current_region_id") is not None
            else None
        ),
        "goal_region_id": (
            str(value.get("goal_region_id"))
            if value.get("goal_region_id") is not None
            else None
        ),
        "route_node_ids": [
            str(item)
            for item in _bounded_items(value.get("route_node_ids"), 24)
        ],
        "route": route,
        "cost": _finite_number(value.get("cost")),
        "score": _finite_number(value.get("score")),
        "reason": str(value.get("reason") or ""),
        "fallback": str(value.get("fallback") or ""),
    }


def _compact_topology_verification(value):
    if not isinstance(value, dict) or not value:
        return None
    return {
        "valid": bool(value.get("valid")),
        "reason": str(value.get("reason") or ""),
        "rejected_node_id": (
            str(value.get("rejected_node_id"))
            if value.get("rejected_node_id") is not None
            else None
        ),
        "total_length_m": _finite_number(
            value.get("total_length_m")
        ),
        "segment_count": len(
            _bounded_items(value.get("segments"), 32)
        ),
        "waypoint_count": len(
            _bounded_items(value.get("waypoints_world_xy"), 128)
        ),
    }


def _compact_topology_fallback(value):
    if not isinstance(value, dict) or not value:
        return None
    candidates = []
    for item in _bounded_items(value.get("candidates"), 12):
        if not isinstance(item, dict):
            continue
        candidates.append(
            {
                "id": str(item.get("id") or ""),
                "world_x": _finite_number(item.get("world_x")),
                "world_y": _finite_number(item.get("world_y")),
                "clearance_m": _finite_number(
                    item.get("clearance_m")
                ),
                "path_length_m": _finite_number(
                    item.get("path_length_m")
                ),
                "verified": bool(item.get("verified")),
            }
        )
    selected = value.get("selected")
    selected = selected if isinstance(selected, dict) else None
    checked_count = _finite_number(value.get("checked_count"))
    verified_count = _finite_number(value.get("verified_count"))
    return {
        "status": str(value.get("status") or ""),
        "source": str(value.get("source") or ""),
        "reason": str(value.get("reason") or ""),
        "checked_count": (
            int(checked_count)
            if checked_count is not None
            else len(candidates)
        ),
        "verified_count": (
            int(verified_count)
            if verified_count is not None
            else sum(
                1 for item in candidates if item["verified"]
            )
        ),
        "selected": (
            {
                "id": str(selected.get("id") or ""),
                "world_x": _finite_number(selected.get("world_x")),
                "world_y": _finite_number(selected.get("world_y")),
                "path_length_m": _finite_number(
                    selected.get("path_length_m")
                ),
                "verified": bool(selected.get("verified")),
            }
            if selected is not None
            else None
        ),
        "candidates": candidates,
    }


def world_to_normalized_map(projection, world_x, world_y):
    """Project world XY back into normalized map-rectangle coordinates."""
    if not isinstance(projection, dict):
        return None
    world_x = _finite_number(world_x)
    world_y = _finite_number(world_y)
    center_x = _finite_number(projection.get("center_x"))
    center_y = _finite_number(projection.get("center_y"))
    view_range = _finite_number(projection.get("view_range_m"))
    if (
        world_x is None
        or world_y is None
        or center_x is None
        or center_y is None
        or view_range is None
        or view_range <= 0.0
    ):
        return None
    norm_x = 0.5 + (world_x - center_x) / view_range
    norm_y = 0.5 - (world_y - center_y) / view_range
    if not (0.0 <= norm_x <= 1.0 and 0.0 <= norm_y <= 1.0):
        return None
    return {"norm_x": norm_x, "norm_y": norm_y}


def build_bev_waypoint_route(
    path_points,
    waypoint_points,
    robot_xy,
    goal_xy,
    min_spacing_m=0.25,
    min_segment_m=BEV_ROUTE_MIN_SEGMENT_M,
    turn_angle_rad=BEV_ROUTE_TURN_ANGLE_RAD,
):
    """Build a stable route with dense straight sections merged.

    Sending every 0.5 m A* waypoint to SCAN makes each point a brand-new goal
    and repeatedly resets the local trajectory and heading controller.  Keep
    real corners, but merge points on nearly straight sections.
    """
    goal = _xy_pair(goal_xy)
    if goal is None:
        return []
    robot = _xy_pair(robot_xy)
    source = list(waypoint_points or [])
    if not source:
        source = list(path_points or [])
    candidates = []
    for item in source:
        point = _xy_pair(item)
        if point is None:
            continue
        if (
            robot is not None
            and math.hypot(point[0] - robot[0], point[1] - robot[1])
            < min_spacing_m
        ):
            continue
        if (
            candidates
            and math.hypot(
                point[0] - candidates[-1][0],
                point[1] - candidates[-1][1],
            ) < min_spacing_m
        ):
            continue
        candidates.append(point)

    def heading_change(previous, current, following):
        incoming = (
            current[0] - previous[0],
            current[1] - previous[1],
        )
        outgoing = (
            following[0] - current[0],
            following[1] - current[1],
        )
        lengths = (
            math.hypot(incoming[0], incoming[1]),
            math.hypot(outgoing[0], outgoing[1]),
        )
        if lengths[0] <= 1e-9 or lengths[1] <= 1e-9:
            return 0.0
        cosine = (
            incoming[0] * outgoing[0]
            + incoming[1] * outgoing[1]
        ) / (lengths[0] * lengths[1])
        return math.acos(max(-1.0, min(1.0, cosine)))

    minimum_segment = max(0.0, float(min_segment_m))
    minimum_turn = max(0.0, float(turn_angle_rad))
    route = []
    for index, point in enumerate(candidates):
        if not route:
            route.append(point)
            continue
        segment = math.hypot(
            point[0] - route[-1][0],
            point[1] - route[-1][1],
        )
        if index + 1 < len(candidates):
            following = candidates[index + 1]
        elif math.hypot(
            point[0] - goal[0],
            point[1] - goal[1],
        ) > 1e-9:
            following = goal
        else:
            following = point
        turn = heading_change(route[-1], point, following)
        if segment >= minimum_segment or turn >= minimum_turn:
            route.append(point)
    if (
        not route
        or math.hypot(
            route[-1][0] - goal[0],
            route[-1][1] - goal[1],
        )
        > 0.05
    ):
        route.append(goal)
    return route


def quaternion_to_yaw(x, y, z, w):
    """Return planar yaw from a quaternion."""
    values = [
        _finite_number(value)
        for value in (x, y, z, w)
    ]
    if any(value is None for value in values):
        return None
    x, y, z, w = values
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def normalize_severity(value, *, accepted=None, payload=None):
    text = str(value or "").strip().lower()
    if text in SEVERITIES:
        return text
    if text in ("ok", "completed", "complete"):
        return "success"
    if text in ("failed", "failure", "fatal", "exception"):
        return "error"
    if text in ("warn", "rejected", "retry"):
        return "warning"

    payload = payload if isinstance(payload, dict) else {}
    error_type = str(payload.get("error_type") or "")
    if (
        payload.get("error")
        or error_type in (
            "vlm_request_error",
            "postprocessing_error",
            "navigation_error",
        )
    ):
        return "error"
    if accepted is False:
        return "warning"
    if accepted is True or payload.get("mission_complete"):
        return "success"
    if payload.get("ok") is False:
        return "warning"
    return "info"


def _short_hash(value):
    try:
        encoded = json.dumps(
            json_safe(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except Exception:
        encoded = repr(value).encode("utf-8", "replace")
    return hashlib.sha1(encoded).hexdigest()[:20]


def _format_vector(value, count=3, precision=3):
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return ""
    parsed = []
    for item in value[:count]:
        number = _finite_number(item)
        if number is None:
            return ""
        parsed.append(number)
    return "[" + ", ".join(
        ("%%.%df" % precision) % number
        for number in parsed
    ) + "]"


def decision_message(payload):
    """Build a concise human-readable summary of a VLM decision result."""
    if not isinstance(payload, dict):
        return ""
    for key in ("message", "reason", "error"):
        text = str(payload.get(key) or "").strip()
        if text:
            return text

    action = str(payload.get("action") or "").strip()
    route_source = str(payload.get("route_source") or "").strip()
    candidate_id = payload.get("candidate_id")
    target_xyz = _format_vector(payload.get("target_xyz"))

    if payload.get("mission_complete"):
        return "VLM 判定任务完成"
    if action in ("rotate", "look_around"):
        angle = _finite_number(
            payload.get("rotate_deg", payload.get("angle"))
        )
        return (
            "VLM 请求原地转向 %.1f°" % angle
            if angle is not None
            else "VLM 请求原地旋转观察"
        )
    if action == "backup":
        distance = _finite_number(payload.get("backup_distance_m"))
        return (
            "VLM 请求后退 %.2f m" % distance
            if distance is not None
            else "VLM 请求后退"
        )

    pieces = []
    if route_source:
        pieces.append("选点来源=%s" % route_source)
    if candidate_id is not None:
        pieces.append("候选=#%s" % candidate_id)
    if target_xyz:
        pieces.append("目标=%s" % target_xyz)
    if pieces:
        return "；".join(pieces)
    if payload.get("walkable"):
        return "VLM 返回可执行目标"
    return "VLM 已返回决策"


class DashboardState(object):
    """In-memory dashboard state with bounded image and decision history."""

    def __init__(
        self,
        event_limit=DEFAULT_EVENT_LIMIT,
        stale_after_s=DEFAULT_STALE_AFTER_S,
        map_stale_after_s=DEFAULT_MAP_STALE_AFTER_S,
    ):
        self.event_limit = max(20, int(event_limit))
        self.stale_after_s = max(0.1, float(stale_after_s))
        self.map_stale_after_s = max(
            self.stale_after_s,
            float(map_stale_after_s),
        )
        self._lock = threading.RLock()
        self._events = deque(maxlen=self.event_limit)
        self._event_sequence = 0
        self._dedup = OrderedDict()
        self._images = {}
        self._latest_status = {}
        self._latest_auto_status = {}
        self._latest_tasks = {}
        self._map_meta = {}
        self._battery = {}
        self._odometry = {}
        self._planning_status = {}
        self._topology_summary = {}
        self._bev_pending = None
        self._bev_planning = False
        self._bev_plan_status = {}
        self._bev_plan_path = []
        self._bev_waypoints = []
        self._bev_navigation = {
            "active": False,
            "completed": False,
            "goal": None,
            "route": [],
            "index": 0,
            "started_at": None,
            "completed_at": None,
            "last_sent_at": None,
            "within_since": None,
            "goal_within_since": None,
        }
        self._last_auto_signature = None
        self._started_at = time.time()

    def set_image(
        self,
        key,
        data,
        *,
        content_type,
        topic="",
        source_stamp=None,
        width=None,
        height=None,
        encoding="",
    ):
        """Store one encoded image and its freshness metadata."""
        if key not in IMAGE_KEYS:
            raise ValueError("unknown image key: %s" % key)
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("image data must be bytes")
        now = time.time()
        with self._lock:
            previous = self._images.get(key)
            sequence = 1 if previous is None else previous["sequence"] + 1
            stamp = _finite_number(source_stamp)
            self._images[key] = {
                "sequence": sequence,
                "data": bytes(data),
                "content_type": str(content_type or "application/octet-stream"),
                "topic": str(topic or ""),
                "source_stamp": stamp,
                "received_at": now,
                "width": int(width) if width is not None else None,
                "height": int(height) if height is not None else None,
                "encoding": str(encoding or ""),
            }

    def get_image(self, key):
        with self._lock:
            item = self._images.get(key)
            if item is None:
                return None
            return {
                "sequence": item["sequence"],
                "data": item["data"],
                "content_type": item["content_type"],
                "topic": item["topic"],
                "source_stamp": item["source_stamp"],
                "received_at": item["received_at"],
                "width": item["width"],
                "height": item["height"],
                "encoding": item["encoding"],
            }

    def image_metadata(self, now=None):
        now = time.time() if now is None else float(now)
        with self._lock:
            result = {}
            for key in IMAGE_KEYS:
                item = self._images.get(key)
                if item is None:
                    result[key] = {
                        "available": False,
                        "fresh": False,
                        "sequence": 0,
                        "topic": "",
                        "age_s": None,
                        "source_stamp": None,
                        "width": None,
                        "height": None,
                        "encoding": "",
                    }
                    continue
                age = max(0.0, now - item["received_at"])
                if key == "geometric_map":
                    stale_after = self.map_stale_after_s
                elif key == "topology_overlay":
                    stale_after = max(
                        self.stale_after_s,
                        TOPOLOGY_STALE_AFTER_S,
                    )
                else:
                    stale_after = self.stale_after_s
                result[key] = {
                    "available": True,
                    "fresh": age <= stale_after,
                    "stale_after_s": stale_after,
                    "sequence": item["sequence"],
                    "topic": item["topic"],
                    "age_s": round(age, 3),
                    "source_stamp": item["source_stamp"],
                    "width": item["width"],
                    "height": item["height"],
                    "encoding": item["encoding"],
                }
            return result

    def _append_locked(self, event, dedup_key=None):
        if dedup_key is not None and dedup_key in self._dedup:
            return None
        self._event_sequence += 1
        record = dict(event)
        record["seq"] = self._event_sequence
        record.setdefault("timestamp", time.time())
        record.setdefault("schema_version", SCHEMA_VERSION)
        self._events.append(record)
        if dedup_key is not None:
            self._dedup[dedup_key] = self._event_sequence
            if len(self._dedup) > self.event_limit * 2:
                self._dedup.popitem(last=False)
        return dict(record)

    def ingest_decision_event(self, payload):
        """Ingest the structured event published by vlm_pixel_shadow."""
        payload = payload if isinstance(payload, dict) else {}
        phase = str(payload.get("phase") or "decision")
        message = str(
            payload.get("message")
            or decision_message(payload.get("decision"))
            or payload.get("error")
        ).strip()
        accepted = payload.get("accepted")
        if accepted is not None:
            accepted = bool(accepted)
        severity = normalize_severity(
            payload.get("severity"),
            accepted=accepted,
            payload=payload,
        )
        event_id = str(payload.get("event_id") or "").strip()
        dedup_key = (
            "event:%s" % event_id
            if event_id
            else "decision:%s:%s" % (
                phase,
                _short_hash(payload),
            )
        )
        event = {
            "kind": "decision",
            "event_id": event_id,
            "timestamp": _finite_number(payload.get("timestamp"))
            or time.time(),
            "phase": phase,
            "title": str(payload.get("title") or phase),
            "message": message,
            "severity": severity,
            "accepted": accepted,
            "status": str(payload.get("status") or ""),
            "error_code": str(payload.get("error_code") or ""),
            "cycle": payload.get("cycle"),
            "attempt": payload.get("attempt"),
            "instruction": str(payload.get("instruction") or ""),
            "subtask": str(payload.get("subtask") or ""),
            "decision": json_safe(payload.get("decision")),
            "reasoning": str(payload.get("reasoning") or ""),
            "details": json_safe(payload.get("details")),
            "source": "vlm_decision_events",
        }
        with self._lock:
            return self._append_locked(event, dedup_key=dedup_key)

    def ingest_reasoning(self, payload):
        """Convert the retained /vlm_pixel_shadow/vlm_reasoning topic."""
        payload = payload if isinstance(payload, dict) else {}
        cycle = payload.get("auto_cycle")
        attempt = payload.get("attempt")
        decision = payload.get("decision")
        digest = _short_hash(
            {
                "cycle": cycle,
                "attempt": attempt,
                "decision": decision,
                "reasoning": payload.get("reasoning"),
                "final_content": payload.get("final_content"),
            }
        )
        event = {
            "kind": "reasoning",
            "event_id": "reasoning:%s" % digest,
            "timestamp": _finite_number(payload.get("unix_time"))
            or time.time(),
            "phase": "vlm_response",
            "title": "VLM 原始决策",
            "message": decision_message(decision),
            "severity": normalize_severity(
                payload.get("severity"),
                payload=decision if isinstance(decision, dict) else {},
            ),
            "accepted": None,
            "status": "model_response",
            "error_code": "",
            "cycle": cycle,
            "attempt": attempt,
            "instruction": str(
                payload.get("navigation_instruction") or ""
            ),
            "subtask": "",
            "decision": json_safe(decision),
            "reasoning": str(payload.get("reasoning") or ""),
            "final_content": str(payload.get("final_content") or ""),
            "details": {
                "selection_mode": payload.get("selection_mode"),
                "elapsed_ms": payload.get("elapsed_ms"),
                "finish_reason": payload.get("finish_reason"),
                "reasoning_chars": payload.get("reasoning_chars"),
            },
            "source": "vlm_reasoning",
        }
        with self._lock:
            return self._append_locked(
                event,
                dedup_key="reasoning:%s" % digest,
            )

    def ingest_result(self, payload):
        """Convert final /vlm_pixel_shadow/status results into timeline rows."""
        payload = payload if isinstance(payload, dict) else {}
        if not payload:
            return None
        error = str(payload.get("error") or "").strip()
        reason = str(payload.get("reason") or "").strip()
        message = (
            str(payload.get("message") or "").strip()
            or reason
            or error
            or decision_message(payload)
        )
        ok = payload.get("ok")
        cancelled = bool(payload.get("task_cancelled"))
        accepted = None
        if not cancelled and ok is not None:
            accepted = bool(
                ok
                and (
                    payload.get("walkable")
                    or payload.get("mission_complete")
                )
            )
        severity = normalize_severity(
            None,
            accepted=accepted,
            payload=payload,
        )
        if cancelled:
            severity = "info"
        digest = _short_hash(
            {
                "unix_time": payload.get("unix_time"),
                "error_type": payload.get("error_type"),
                "error": error,
                "reason": reason,
                "action": payload.get("action"),
                "target_xyz": payload.get("target_xyz"),
                "goal_publishing": payload.get("goal_publishing"),
                "task_cancelled": cancelled,
                "task_generation": payload.get("task_generation"),
            }
        )
        event = {
            "kind": "result",
            "event_id": "result:%s" % digest,
            "timestamp": _finite_number(payload.get("unix_time"))
            or time.time(),
            "phase": str(
                payload.get("error_phase")
                or payload.get("error_type")
                or "query_result"
            ),
            "title": (
                "任务已取消"
                if cancelled
                else (
                    "本轮执行结果"
                    if accepted
                    else "本轮结果未执行"
                )
            ),
            "message": message,
            "severity": severity,
            "accepted": accepted,
            "status": (
                "cancelled"
                if cancelled
                else ("accepted" if accepted else "not_executable")
            ),
            "error_code": str(payload.get("error_type") or ""),
            "cycle": payload.get("auto_cycle"),
            "attempt": payload.get("attempt"),
            "instruction": "",
            "subtask": "",
            "decision": json_safe(payload),
            "reasoning": "",
            "details": {
                "goal_publishing": payload.get("goal_publishing"),
                "action": payload.get("action"),
                "route_source": payload.get("route_source"),
                "candidate_id": payload.get("candidate_id"),
                "target_xyz": payload.get("target_xyz"),
                "global_plan": payload.get("global_plan"),
            },
            "source": "vlm_status",
        }
        with self._lock:
            self._latest_status = json_safe(payload)
            return self._append_locked(
                event,
                dedup_key="result:%s" % digest,
            )

    def ingest_auto_status(self, payload):
        """Store navigation state and append only meaningful transitions."""
        payload = payload if isinstance(payload, dict) else {}
        if not payload:
            return None
        with self._lock:
            previous_auto_active = bool(
                self._latest_auto_status.get("auto_active", False)
            )
            self._latest_auto_status = json_safe(payload)
            signature = (
                bool(payload.get("auto_active")),
                str(payload.get("auto_phase") or ""),
                payload.get("auto_cycle"),
                str(payload.get("auto_action") or ""),
                str(payload.get("auto_message") or ""),
                payload.get("subtask_index"),
                bool(payload.get("mission_complete")),
                str(payload.get("motion_state") or ""),
            )
            if signature == self._last_auto_signature:
                return None
            self._last_auto_signature = signature
            active = bool(payload.get("auto_active"))
            if not active and not previous_auto_active:
                return None
            message = str(
                payload.get("auto_message") or ""
            ).strip()
            severity = "info"
            if "停止" in message and (
                "异常" in message or "失败" in message
            ):
                severity = "error"
            elif payload.get("mission_complete"):
                severity = "success"
            event = {
                "kind": "state",
                "event_id": "",
                "timestamp": time.time(),
                "phase": str(payload.get("auto_phase") or "idle"),
                "title": "自主导航状态",
                "message": message,
                "severity": severity,
                "accepted": None,
                "status": str(payload.get("auto_phase") or ""),
                "error_code": "",
                "cycle": payload.get("auto_cycle"),
                "attempt": None,
                "instruction": str(
                    payload.get("navigation_instruction") or ""
                ),
                "subtask": str(payload.get("current_subtask") or ""),
                "decision": json_safe(payload),
                "reasoning": "",
                "details": {
                    "motion_state": payload.get("motion_state"),
                    "motion_stable_s": payload.get("motion_stable_s"),
                    "subtask_index": payload.get("subtask_index"),
                    "subtask_count": payload.get("subtask_count"),
                    "return_to_origin": payload.get("return_to_origin"),
                },
                "source": "vlm_auto_status",
            }
            return self._append_locked(event)

    def ingest_instruction_tasks(self, payload):
        payload = payload if isinstance(payload, dict) else {}
        if not payload:
            return
        with self._lock:
            self._latest_tasks = json_safe(payload)

    def ingest_map_meta(self, key, payload, received_at=None):
        """Store compact geometric metadata for one clickable map."""
        if key not in MAP_META_KEYS:
            raise ValueError("unknown map metadata key: %s" % key)
        projection = extract_map_projection(payload, received_at=received_at)
        if projection is None:
            return False
        with self._lock:
            self._map_meta[key] = projection
        return True

    def map_projection(self, key):
        with self._lock:
            projection = self._map_meta.get(key)
            return None if projection is None else deepcopy(projection)

    def world_from_normalized_map(self, key, norm_x, norm_y):
        projection = self.map_projection(key)
        world = normalized_map_to_world(projection, norm_x, norm_y)
        if world is None:
            return None
        world["map"] = key
        world["projection"] = projection
        return world

    def ingest_battery(self, percent, received_at=None):
        percent = _finite_number(percent)
        if percent is None:
            return
        with self._lock:
            self._battery = {
                "percent": max(0.0, min(100.0, percent)),
                "received_at": (
                    time.time()
                    if received_at is None
                    else float(received_at)
                ),
            }

    def ingest_odometry(
        self,
        *,
        x,
        y,
        z=0.0,
        yaw=None,
        linear_speed=0.0,
        yaw_rate=0.0,
        source_stamp=None,
        received_at=None,
    ):
        values = {
            "x": _finite_number(x),
            "y": _finite_number(y),
            "z": _finite_number(z),
            "linear_speed": _finite_number(linear_speed),
            "yaw_rate": _finite_number(yaw_rate),
        }
        if values["x"] is None or values["y"] is None:
            return
        values["z"] = 0.0 if values["z"] is None else values["z"]
        values["linear_speed"] = (
            0.0
            if values["linear_speed"] is None
            else max(0.0, values["linear_speed"])
        )
        values["yaw_rate"] = (
            0.0 if values["yaw_rate"] is None else values["yaw_rate"]
        )
        values["yaw"] = _finite_number(yaw)
        values["source_stamp"] = _finite_number(source_stamp)
        values["received_at"] = (
            time.time()
            if received_at is None
            else float(received_at)
        )
        with self._lock:
            self._odometry = values

    def ingest_navigation_status(self, payload):
        payload = payload if isinstance(payload, dict) else {}
        with self._lock:
            self._planning_status = {
                "payload": json_safe(payload),
                "received_at": time.time(),
            }

    def record_command(
        self,
        action,
        message,
        *,
        accepted=True,
        details=None,
    ):
        action = str(action or "command")
        event = {
            "kind": "command",
            "event_id": "",
            "timestamp": time.time(),
            "phase": "web_command",
            "title": "网页指令：%s" % action,
            "message": str(message or ""),
            "severity": "success" if accepted else "warning",
            "accepted": bool(accepted),
            "status": "sent" if accepted else "rejected",
            "error_code": "",
            "cycle": None,
            "attempt": None,
            "instruction": "",
            "subtask": "",
            "decision": None,
            "reasoning": "",
            "details": {
                "action": action,
                "data": json_safe(details or {}),
            },
            "source": "navigation_dashboard",
        }
        with self._lock:
            return self._append_locked(event)

    def _reset_bev_plan_locked(self):
        self._bev_planning = False
        self._bev_plan_status = {}
        self._bev_plan_path = []
        self._bev_waypoints = []

    def select_bev_target(
        self,
        map_key,
        world_x,
        world_y,
        *,
        source="web_bev",
    ):
        map_key = str(map_key or "geometric")
        world_x = _finite_number(world_x)
        world_y = _finite_number(world_y)
        if map_key not in MAP_META_KEYS or world_x is None or world_y is None:
            return None
        with self._lock:
            self._reset_bev_plan_locked()
            self._bev_pending = {
                "map": map_key,
                "world_x": world_x,
                "world_y": world_y,
                "source": str(source or "web_bev"),
                "selected_at": time.time(),
            }
            self._bev_waypoints = []
            self._bev_navigation.update(
                {
                    "active": False,
                    "completed": False,
                    "goal": None,
                    "route": [],
                    "index": 0,
                    "started_at": None,
                    "completed_at": None,
                    "last_sent_at": None,
                    "within_since": None,
                    "goal_within_since": None,
                }
            )
            return dict(self._bev_pending)

    def clear_bev_target(self):
        with self._lock:
            self._bev_pending = None
            self._reset_bev_plan_locked()
            self._bev_navigation.update(
                {
                    "active": False,
                    "completed": False,
                    "goal": None,
                    "route": [],
                    "index": 0,
                    "started_at": None,
                    "completed_at": None,
                    "last_sent_at": None,
                    "within_since": None,
                    "goal_within_since": None,
                }
            )

    def mark_bev_planning(self):
        with self._lock:
            if self._bev_pending is None:
                return False
            self._bev_planning = True
            self._bev_plan_status = {}
            return True

    def ingest_bev_plan_status(self, payload):
        payload = payload if isinstance(payload, dict) else {}
        if not payload:
            return
        with self._lock:
            if self._bev_pending is None:
                return
            goal_x = _finite_number(payload.get("goal_x"))
            goal_y = _finite_number(payload.get("goal_y"))
            if goal_x is None or goal_y is None:
                return
            if (
                abs(goal_x - self._bev_pending["world_x"]) > 1e-3
                or abs(goal_y - self._bev_pending["world_y"]) > 1e-3
            ):
                return
            self._bev_plan_status = json_safe(payload)
            self._bev_planning = False
            if not payload.get("ok"):
                self._bev_plan_path = []
                self._bev_waypoints = []

    def ingest_bev_path(self, kind, points):
        kind = str(kind or "")
        if kind not in ("path", "waypoints"):
            return
        parsed = []
        for item in list(points or [])[:2000]:
            point = _xy_pair(item)
            if point is not None:
                parsed.append(point)
        with self._lock:
            if kind == "waypoints":
                self._bev_waypoints = parsed
            else:
                self._bev_plan_path = parsed

    def start_bev_navigation(
        self,
        route_points,
        goal_xy,
        *,
        split_waypoints=True,
        now=None,
    ):
        now = time.monotonic() if now is None else float(now)
        goal = _xy_pair(goal_xy)
        route = [
            point
            for point in (
                _xy_pair(item)
                for item in list(route_points or [])
            )
            if point is not None
        ]
        if goal is None or not route:
            return None
        with self._lock:
            self._bev_navigation = {
                "active": True,
                "completed": False,
                "goal": goal,
                "route": route,
                "index": 0,
                "started_at": now,
                "completed_at": None,
                "last_sent_at": now,
                "within_since": None,
                "goal_within_since": None,
                "split_waypoints": bool(split_waypoints),
            }
            return {
                "first_waypoint": list(route[0]),
                "waypoint_count": len(route),
                "goal": list(goal),
                "split_waypoints": bool(split_waypoints),
            }

    def advance_bev_navigation(
        self,
        x,
        y,
        now=None,
        *,
        linear_speed=None,
        yaw_rate=None,
    ):
        now = time.monotonic() if now is None else float(now)
        position = _xy_pair((x, y))
        if position is None:
            return {}
        linear_speed = _finite_number(linear_speed)
        yaw_rate = _finite_number(yaw_rate)
        motion_settled = (
            linear_speed is None
            or abs(linear_speed) <= BEV_EXECUTION_SETTLE_LINEAR_SPEED_MPS
        ) and (
            yaw_rate is None
            or abs(yaw_rate) <= BEV_EXECUTION_SETTLE_YAW_RATE_RADPS
        )
        with self._lock:
            navigation = self._bev_navigation
            if not navigation.get("active"):
                return {}
            goal = _xy_pair(navigation.get("goal"))
            route = list(navigation.get("route") or [])
            result = {}
            if goal is not None:
                goal_distance = math.hypot(
                    position[0] - goal[0],
                    position[1] - goal[1],
                )
                if (
                    goal_distance <= BEV_EXECUTION_GOAL_RADIUS_M
                    and motion_settled
                ):
                    if navigation.get("goal_within_since") is None:
                        navigation["goal_within_since"] = now
                    elif (
                        now - float(navigation["goal_within_since"])
                        >= BEV_EXECUTION_GOAL_HOLD_S
                        and now - float(navigation["started_at"])
                        >= BEV_EXECUTION_MIN_DURATION_S
                    ):
                        navigation["active"] = False
                        navigation["completed"] = True
                        navigation["completed_at"] = now
                        result["completed"] = True
                else:
                    navigation["goal_within_since"] = None
            index = int(navigation.get("index", 0))
            if index < len(route):
                waypoint = route[index]
                spacing = math.hypot(
                    position[0] - waypoint[0],
                    position[1] - waypoint[1],
                )
                if (
                    spacing <= BEV_EXECUTION_WAYPOINT_RADIUS_M
                    and motion_settled
                ):
                    if navigation.get("within_since") is None:
                        navigation["within_since"] = now
                    elif (
                        now - float(navigation["within_since"])
                        >= BEV_EXECUTION_WAYPOINT_HOLD_S
                        and now - float(navigation["last_sent_at"])
                        >= BEV_EXECUTION_MIN_SEND_INTERVAL_S
                    ):
                        navigation["index"] = index + 1
                        navigation["within_since"] = None
                        if navigation["index"] < len(route):
                            navigation["last_sent_at"] = now
                            result["next_xy"] = list(
                                route[navigation["index"]]
                            )
                        else:
                            result["waypoints_completed"] = True
                else:
                    navigation["within_since"] = None
            return result

    def cancel_bev_navigation(self):
        with self._lock:
            self._bev_navigation["active"] = False
            self._bev_navigation["completed"] = False
            self._bev_navigation["within_since"] = None
            self._bev_navigation["goal_within_since"] = None

    def clear_events(self):
        """Clear retained timeline entries without touching current state."""
        with self._lock:
            self._events.clear()
            self._dedup.clear()
            self._last_auto_signature = None

    def navigation_snapshot(self):
        with self._lock:
            auto_status = deepcopy(self._latest_auto_status)
            latest_status = deepcopy(self._latest_status)
            auto_status.pop("candidate_history_filter", None)
            reason = str(
                latest_status.get("error")
                or latest_status.get("message")
                or latest_status.get("reason")
                or ""
            )
            health = (
                "running"
                if auto_status.get("auto_active")
                else (
                    "completed"
                    if auto_status.get("mission_complete")
                    else "idle"
                )
            )
            return {
                "health": health,
                "auto_status": auto_status,
                "latest_result": latest_status,
                "instruction_tasks": deepcopy(self._latest_tasks),
                "instruction": str(
                    auto_status.get("navigation_instruction") or ""
                ),
                "phase": str(auto_status.get("auto_phase") or "idle"),
                "cycle": auto_status.get("auto_cycle"),
                "message": str(
                    auto_status.get("auto_message") or reason
                ),
            }

    def interaction_snapshot(self, now=None):
        now = time.time() if now is None else float(now)
        monotonic_now = time.monotonic()
        with self._lock:
            battery = {}
            if self._battery:
                age = max(0.0, now - self._battery["received_at"])
                battery = {
                    "available": age <= BATTERY_STALE_AFTER_S,
                    "percent": round(self._battery["percent"], 1),
                    "age_s": round(age, 3),
                }
            else:
                battery = {
                    "available": False,
                    "percent": None,
                    "age_s": None,
                }

            odometry = {}
            if self._odometry:
                age = max(0.0, now - self._odometry["received_at"])
                fresh = age <= ROBOT_STALE_AFTER_S
                moving = bool(
                    fresh
                    and (
                        self._odometry["linear_speed"] > 0.08
                        or abs(self._odometry["yaw_rate"]) > 0.12
                    )
                )
                odometry = dict(self._odometry)
                odometry.update(
                    {
                        "available": True,
                        "fresh": fresh,
                        "age_s": round(age, 3),
                        "motion_state": (
                            ("moving" if moving else "stationary")
                            if fresh
                            else "unknown"
                        ),
                    }
                )
            else:
                odometry = {
                    "available": False,
                    "fresh": False,
                    "age_s": None,
                    "motion_state": "unknown",
                    "x": None,
                    "y": None,
                    "yaw": None,
                    "linear_speed": None,
                    "yaw_rate": None,
                }

            map_meta = {}
            for key in MAP_META_KEYS:
                projection = self._map_meta.get(key)
                if projection is None:
                    map_meta[key] = {
                        "available": False,
                        "projection": None,
                    }
                    continue
                map_meta[key] = {
                    "available": True,
                    "projection": deepcopy(projection),
                    "age_s": round(
                        max(0.0, now - projection["received_at"]),
                        3,
                    ),
                }

            latest_status = self._latest_status
            approval_required = bool(
                latest_status.get("approval_required", False)
            )
            approval_action = str(
                latest_status.get("action") or "goal"
            )
            if latest_status.get("backup_approval_required"):
                approval_action = "backup"
            if approval_action == "backup":
                approve_label = "批准并执行后退"
            elif approval_action == "rotate":
                approve_label = "批准并执行旋转"
            else:
                approve_label = "批准并发送到 SCAN"

            pending = deepcopy(self._bev_pending)
            plan_status = deepcopy(self._bev_plan_status)
            navigation = deepcopy(self._bev_navigation)
            if navigation.get("completed_at") is not None:
                completed_elapsed = (
                    monotonic_now - float(navigation["completed_at"])
                )
                if completed_elapsed > 5.0:
                    navigation["completed"] = False
                    navigation["completed_at"] = None
            if navigation.get("active"):
                stage = "executing"
            elif navigation.get("completed"):
                stage = "completed"
            elif pending is None:
                stage = "idle"
            elif self._bev_planning:
                stage = "planning"
            elif plan_status:
                stage = "planned" if plan_status.get("ok") else "failed"
            else:
                stage = "selected"

            planning_status = deepcopy(self._planning_status)
            if planning_status:
                planning_status["age_s"] = round(
                    max(
                        0.0,
                        now - float(planning_status["received_at"]),
                    ),
                    3,
                )
                planning_status.pop("received_at", None)

            return {
                "battery": battery,
                "odometry": odometry,
                "planning_status": planning_status,
                "maps": map_meta,
                "controls": {
                    "auto_active": bool(
                        self._latest_auto_status.get("auto_active", False)
                    ),
                    "can_start": not bool(
                        self._latest_auto_status.get("auto_active", False)
                    ),
                    "can_approve": approval_required,
                    "approve_action": approval_action,
                    "approve_label": approve_label,
                },
                "bev": {
                    "stage": stage,
                    "target": pending,
                    "plan_status": plan_status,
                    "path_world_xy": [
                        list(point) for point in self._bev_plan_path
                    ],
                    "waypoints_world_xy": [
                        list(point) for point in self._bev_waypoints
                    ],
                    "navigation": navigation,
                },
            }

    def update_latest_status(self, payload):
        """Record the latest final result for the status header."""
        payload = payload if isinstance(payload, dict) else {}
        if not payload:
            return
        with self._lock:
            self._latest_status = json_safe(payload)

    def ingest_topology_summary(self, payload, received_at=None):
        """Store the latest read-only semantic topology summary."""
        normalized = normalize_topology_summary(
            payload,
            received_at=received_at,
        )
        if not normalized.get("available"):
            return None
        with self._lock:
            self._topology_summary = json_safe(normalized)
            return deepcopy(self._topology_summary)

    def topology_snapshot(self, now=None):
        now = time.time() if now is None else float(now)
        with self._lock:
            current = deepcopy(self._topology_summary)
        if not current:
            return {
                "available": False,
                "fresh": False,
                "received_at": None,
                "age_s": None,
                "stale_after_s": TOPOLOGY_STALE_AFTER_S,
                "mode": "shadow_observation",
                "control_impact": "none",
                "motion_commands_published": False,
                "source": {},
                "summary": {
                    "current_region_id": None,
                    "counts": {
                        "rooms": 0,
                        "corridors": 0,
                        "portals": 0,
                        "objects": 0,
                    },
                    "rooms": [],
                    "corridors": [],
                    "portals": [],
                    "objects": [],
                },
                "exploration_plan": None,
                "exploration_verification": None,
                "target_label": "",
                "target_plan": None,
                "target_verification": None,
            }
        received_at = _finite_number(current.get("received_at"))
        age = (
            max(0.0, now - received_at)
            if received_at is not None
            else None
        )
        stale_after = _finite_number(current.get("stale_after_s"))
        if stale_after is None:
            stale_after = TOPOLOGY_STALE_AFTER_S
        current["available"] = True
        current["fresh"] = bool(
            age is not None and age <= stale_after
        )
        current["age_s"] = round(age, 3) if age is not None else None
        return current

    def snapshot(self, after_seq=0, limit=DEFAULT_RESPONSE_LIMIT):
        after_seq = max(0, int(after_seq or 0))
        limit = max(1, min(int(limit), self.event_limit))
        with self._lock:
            events = [
                dict(item)
                for item in self._events
                if int(item.get("seq", 0)) > after_seq
            ][-limit:]
            next_seq = (
                int(events[-1]["seq"])
                if events
                else after_seq
            )
            sequence = self._event_sequence
        return {
            "schema_version": SCHEMA_VERSION,
            "server_time": time.time(),
            "started_at": self._started_at,
            "images": self.image_metadata(),
            "navigation": self.navigation_snapshot(),
            "interaction": self.interaction_snapshot(),
            "topology": self.topology_snapshot(),
            "events": events,
            "event_sequence": sequence,
            "next_seq": next_seq,
            "event_limit": self.event_limit,
        }


def image_content_type(data, declared=None):
    """Choose a browser-safe MIME type from the encoded image signature."""
    declared = str(declared or "").split(";", 1)[0].strip().lower()
    raw = bytes(data[:16]) if data else b""
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    if declared in ("image/jpeg", "image/png", "image/webp"):
        return declared
    return "image/jpeg"

