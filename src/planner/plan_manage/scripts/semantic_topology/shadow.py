"""Pure helpers for read-only topology observation of live BEV updates."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .schema import BEVSnapshot


SAFETY_WALKABLE_BGR = (120, 170, 105)
SAFETY_OBSTACLE_BGR = (48, 48, 92)
SAFETY_UNKNOWN_BGR = (24, 24, 26)


def decode_global_safety_image(image: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Recover exact walkable, blocked and unknown masks from safety colours.

    ``bev_map_node.build_global_safety_image`` deliberately excludes robot,
    path and waypoint overlays.  Colour classification therefore uses the
    three exact occupancy colours without touching the human-facing bitmap.
    """
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("global safety image must be BGR")
    pixels = array[:, :, :3].astype(np.int32, copy=False)
    palette = np.asarray(
        (
            SAFETY_WALKABLE_BGR,
            SAFETY_OBSTACLE_BGR,
            SAFETY_UNKNOWN_BGR,
        ),
        dtype=np.int32,
    )
    # A nearest-palette classification also tolerates image transport or
    # synthetic diagnostics that differ by a small compression/colour error.
    difference = pixels[:, :, None, :] - palette[None, None, :, :]
    distance = np.sum(difference * difference, axis=3)
    classes = np.argmin(distance, axis=2)
    walkable = classes == 0
    blocked = classes == 1
    unknown = classes == 2
    return walkable, blocked, unknown


def snapshot_from_safety_image(
    image: np.ndarray,
    meta: Dict[str, Any],
    *,
    processing_size: int = 384,
    revision_override: Optional[int] = None,
    stamp_override: Optional[float] = None,
) -> Tuple[BEVSnapshot, Dict[str, Any]]:
    """Convert a live safety image/meta pair into a topology snapshot."""
    if not isinstance(meta, dict):
        raise ValueError("global BEV meta must be a dictionary")
    try:
        center_x = float(meta["center_x"])
        center_y = float(meta["center_y"])
        view_range_m = float(meta["view_range_m"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            "global BEV meta needs center_x, center_y and view_range_m"
        )
    if view_range_m <= 0.0:
        raise ValueError("view_range_m must be positive")
    walkable, blocked, unknown = decode_global_safety_image(image)
    source_height, source_width = walkable.shape
    if source_height != source_width:
        raise ValueError("geometric global BEV must be square")
    target_size = max(64, min(source_width, int(processing_size)))
    if target_size != source_width:
        target_shape = (target_size, target_size)
        walkable = cv2.resize(
            walkable.astype(np.uint8),
            target_shape,
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        blocked = cv2.resize(
            blocked.astype(np.uint8),
            target_shape,
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        unknown = cv2.resize(
            unknown.astype(np.uint8),
            target_shape,
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    resolution_m = view_range_m / float(target_size)
    robot_xy = None
    if meta.get("robot_x") is not None and meta.get("robot_y") is not None:
        try:
            robot_xy = (
                float(meta["robot_x"]),
                float(meta["robot_y"]),
            )
        except (TypeError, ValueError):
            robot_xy = None
    robot_yaw = None
    if meta.get("robot_yaw") is not None:
        try:
            robot_yaw = float(meta["robot_yaw"])
        except (TypeError, ValueError):
            robot_yaw = None
    epoch = 0
    mapping = meta.get("mapping_correction")
    if isinstance(mapping, dict):
        try:
            epoch = max(
                0,
                int(mapping.get("pose_reset_epoch", 0)),
            )
        except (TypeError, ValueError):
            epoch = 0
    revision = (
        max(0, int(revision_override))
        if revision_override is not None
        else max(0, int(meta.get("revision", 0) or 0))
    )
    stamp = (
        float(stamp_override)
        if stamp_override is not None
        else _finite_stamp(meta.get("stamp", 0.0))
    )
    snapshot = BEVSnapshot.from_centered_masks(
        walkable,
        blocked,
        unknown,
        resolution_m=resolution_m,
        center_x=center_x,
        center_y=center_y,
        revision=revision,
        epoch=epoch,
        stamp=stamp,
        robot_xy=robot_xy,
        robot_yaw=robot_yaw,
    )
    source = {
        "source_size": int(source_width),
        "processing_size": int(target_size),
        "processing_resolution_m": round(float(resolution_m), 6),
        "view_range_m": round(float(view_range_m), 6),
        "center_xy": [round(center_x, 6), round(center_y, 6)],
        "revision": int(revision),
        "map_epoch": int(epoch),
        "walkable_cells": int(np.count_nonzero(walkable)),
        "blocked_cells": int(np.count_nonzero(blocked)),
        "unknown_cells": int(np.count_nonzero(unknown)),
    }
    return snapshot, source


def semantic_object_signature(objects: Any) -> Tuple[Any, ...]:
    """Return a bounded stable signature used only to trigger a shadow update."""
    if not isinstance(objects, list):
        return ()
    values = []
    for item in objects[:16]:
        if not isinstance(item, dict):
            continue
        world = item.get("world_xyz", item.get("target_xyz"))
        if isinstance(world, (list, tuple)) and len(world) >= 2:
            x_value, y_value = world[0], world[1]
        else:
            x_value = item.get("world_x", item.get("x", 0.0))
            y_value = item.get("world_y", item.get("y", 0.0))
        values.append(
            (
                str(item.get("label", item.get("class", ""))),
                round(_finite_number(item.get("confidence", 0.0)), 3),
                round(_finite_number(x_value), 2),
                round(_finite_number(y_value), 2),
            )
        )
    return tuple(sorted(values))


def build_shadow_record(
    *,
    observed_at: float,
    update_duration_ms: float,
    source: Dict[str, Any],
    topology_payload: Dict[str, Any],
    summary: Dict[str, Any],
    exploration_plan: Optional[Dict[str, Any]],
    exploration_verification: Optional[Dict[str, Any]],
    target_plan: Optional[Dict[str, Any]] = None,
    target_verification: Optional[Dict[str, Any]] = None,
    target_label: str = "",
    source_age_s: Optional[float] = None,
    fallback_plan: Optional[Dict[str, Any]] = None,
    runtime_stability: Optional[Dict[str, Any]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create the strict record published and persisted in shadow mode."""
    return {
        "schema_version": 1,
        "mode": "shadow_observation",
        "control_impact": "none",
        "motion_commands_published": False,
        "observed_at": round(float(observed_at), 6),
        "source_age_s": (
            round(float(source_age_s), 6)
            if source_age_s is not None
            else None
        ),
        "update_duration_ms": round(float(update_duration_ms), 3),
        "source": dict(source),
        "target_label": str(target_label),
        "topology": dict(topology_payload),
        "summary": dict(summary),
        "exploration_plan": (
            dict(exploration_plan)
            if exploration_plan is not None
            else None
        ),
        "exploration_verification": (
            dict(exploration_verification)
            if exploration_verification is not None
            else None
        ),
        "target_plan": (
            dict(target_plan) if target_plan is not None else None
        ),
        "target_verification": (
            dict(target_verification)
            if target_verification is not None
            else None
        ),
        "fallback_plan": (
            dict(fallback_plan)
            if fallback_plan is not None
            else None
        ),
        "runtime_stability": dict(runtime_stability or {}),
        "diagnostics": dict(diagnostics or {}),
    }


class ShadowStabilityMetrics:
    """Track bounded topology availability and ID-retention statistics."""

    def __init__(self) -> None:
        self._observations = 0
        self._primary_available = 0
        self._primary_verified = 0
        self._fallback_opportunities = 0
        self._fallback_verified = 0
        self._last_node_ids = None
        self._retention_sum = 0.0
        self._retention_count = 0
        self._retention_min = None
        self._retention_max = None
        self._active_nodes_min = None
        self._active_nodes_max = None
        self._active_edges_min = None
        self._active_edges_max = None

    def update(
        self,
        *,
        active_node_ids: Any,
        active_edge_count: int,
        topology_route_available: bool,
        topology_route_verified: bool,
        fallback_verified: bool,
        fallback_requested: bool = False,
    ) -> Dict[str, Any]:
        node_ids = frozenset(
            str(item)
            for item in (active_node_ids or [])
            if str(item)
        )
        self._observations += 1
        self._primary_available += int(bool(topology_route_available))
        self._primary_verified += int(bool(topology_route_verified))
        self._fallback_opportunities += int(bool(fallback_requested))
        self._fallback_verified += int(bool(fallback_verified))
        if self._last_node_ids is not None:
            union = self._last_node_ids | node_ids
            intersection = self._last_node_ids & node_ids
            retention = (
                1.0
                if not union
                else float(len(intersection)) / float(len(union))
            )
            self._retention_sum += retention
            self._retention_count += 1
            self._retention_min = (
                retention
                if self._retention_min is None
                else min(self._retention_min, retention)
            )
            self._retention_max = (
                retention
                if self._retention_max is None
                else max(self._retention_max, retention)
            )
        self._last_node_ids = node_ids
        node_count = len(node_ids)
        edge_count = max(0, int(active_edge_count))
        self._active_nodes_min = _minimum(
            self._active_nodes_min,
            node_count,
        )
        self._active_nodes_max = _maximum(
            self._active_nodes_max,
            node_count,
        )
        self._active_edges_min = _minimum(
            self._active_edges_min,
            edge_count,
        )
        self._active_edges_max = _maximum(
            self._active_edges_max,
            edge_count,
        )
        return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        observations = max(1, self._observations)
        return {
            "observations": int(self._observations),
            "topology_route_available_ratio": round(
                float(self._primary_available) / observations,
                6,
            ),
            "topology_route_verified_ratio": round(
                float(self._primary_verified) / observations,
                6,
            ),
            "fallback_verified_ratio": round(
                float(self._fallback_verified)
                / max(1, self._fallback_opportunities),
                6,
            ),
            "node_id_retention": (
                {
                    "mean": round(
                        self._retention_sum
                        / max(1, self._retention_count),
                        6,
                    ),
                    "min": round(float(self._retention_min), 6),
                    "max": round(float(self._retention_max), 6),
                    "samples": int(self._retention_count),
                }
                if self._retention_count
                else None
            ),
            "active_nodes": {
                "min": self._active_nodes_min,
                "max": self._active_nodes_max,
            },
            "active_edges": {
                "min": self._active_edges_min,
                "max": self._active_edges_max,
            },
        }


class BoundedJsonlRecorder:
    """Append shadow records without allowing unbounded operator-log growth."""

    def __init__(
        self,
        path: str,
        *,
        latest_path: Optional[str] = None,
        max_bytes: int = 5 * 1024 * 1024,
    ) -> None:
        self.path = Path(path)
        self.latest_path = (
            Path(latest_path) if latest_path is not None else None
        )
        self.max_bytes = max(1024, int(max_bytes))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.latest_path is not None:
            self.latest_path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: Dict[str, Any]) -> None:
        serialized = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        self._rotate_if_needed(len(serialized.encode("utf-8")) + 1)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.write("\n")
        if self.latest_path is not None:
            temporary = self.latest_path.with_name(
                ".%s.%d.tmp" % (self.latest_path.name, os.getpid())
            )
            temporary.write_text(serialized + "\n", encoding="utf-8")
            os.replace(str(temporary), str(self.latest_path))

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        try:
            current_size = self.path.stat().st_size
        except FileNotFoundError:
            return
        if current_size + incoming_bytes <= self.max_bytes:
            return
        rotated = self.path.with_name(self.path.name + ".1")
        os.replace(str(self.path), str(rotated))

    def write_error(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.write(
            {
                "schema_version": 1,
                "mode": "shadow_observation",
                "control_impact": "none",
                "motion_commands_published": False,
                "observed_at": round(float(time.time()), 6),
                "error": str(message),
                "details": dict(details or {}),
            }
        )


def _finite_stamp(value: Any) -> float:
    try:
        stamp = float(value)
    except (TypeError, ValueError):
        return 0.0
    return stamp if np.isfinite(stamp) else 0.0


def _finite_number(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if np.isfinite(number) else float(default)


def _minimum(current: Optional[int], value: int) -> int:
    return int(value) if current is None else min(int(current), int(value))


def _maximum(current: Optional[int], value: int) -> int:
    return int(value) if current is None else max(int(current), int(value))
