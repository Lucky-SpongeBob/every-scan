"""Verified geometric-frontier fallback for an unavailable topology route."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional

from hsgm_bev import build_geometric_frontier_candidates

from .global_bev import centered_bev_window
from .schema import BEVSnapshot
from .verification import (
    VerificationConfig,
    verify_world_target,
)


@dataclass(frozen=True)
class FrontierFallbackConfig:
    window_range_m: float = 12.0
    window_size: int = 160
    min_range_m: float = 0.8
    max_range_m: float = 5.5
    max_candidates: int = 12
    candidate_spacing_m: float = 0.85
    semantic_clearance_m: float = 0.5
    frontier_proximity_m: float = 1.5
    robot_radius_m: float = 0.12
    preferred_clearance_m: float = 0.45

    def validate(self) -> None:
        numeric = (
            self.window_range_m,
            self.min_range_m,
            self.max_range_m,
            self.candidate_spacing_m,
            self.semantic_clearance_m,
            self.frontier_proximity_m,
            self.robot_radius_m,
            self.preferred_clearance_m,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("frontier fallback values must be finite")
        if (
            self.window_range_m <= 0.0
            or self.min_range_m <= 0.0
            or self.max_range_m < self.min_range_m
            or int(self.window_size) < 64
            or int(self.max_candidates) < 1
        ):
            raise ValueError("frontier fallback limits are invalid")


def build_verified_frontier_fallback(
    snapshot: BEVSnapshot,
    semantic_objects: Optional[Iterable[Dict[str, Any]]] = None,
    *,
    config: Optional[FrontierFallbackConfig] = None,
) -> Dict[str, Any]:
    """Build F# candidates and retain only targets accepted by BEV A*.

    All calculations are local and read-only.  The returned plan is a
    diagnostic proposal; it is never published as a navigation goal.
    """
    cfg = config or FrontierFallbackConfig()
    cfg.validate()
    empty = {
        "status": "unavailable",
        "source": "geometric_global_bev_frontiers",
        "control_impact": "none",
        "selected": None,
        "candidates": [],
        "checked_count": 0,
        "verified_count": 0,
        "reason": "",
    }
    if snapshot.robot_xy is None:
        empty["reason"] = "robot_pose_unavailable"
        return empty

    try:
        window = centered_bev_window(
            snapshot,
            snapshot.robot_xy,
            view_range_m=float(cfg.window_range_m),
            size=int(cfg.window_size),
        )
    except (TypeError, ValueError):
        empty["reason"] = "global_bev_window_invalid"
        return empty
    size = int(window.width)
    layout = {
        "canvas_size": size,
        "map_rect": [0, 0, size, size],
        "center_x": float(snapshot.robot_xy[0]),
        "center_y": float(snapshot.robot_xy[1]),
        "view_range_m": float(window.resolution_m * size),
        "robot_x": float(snapshot.robot_xy[0]),
        "robot_y": float(snapshot.robot_xy[1]),
        "robot_yaw": float(snapshot.robot_yaw or 0.0),
        "robot_z": 0.0,
    }
    masks = {
        "walkable": window.walkable.astype("uint8") * 255,
        "obstacle": window.blocked.astype("uint8") * 255,
        "unknown": window.unknown.astype("uint8") * 255,
    }
    objects = [
        dict(item)
        for item in (semantic_objects or [])
        if isinstance(item, dict)
    ]
    try:
        raw_candidates = build_geometric_frontier_candidates(
            masks,
            layout,
            objects,
            min_range_m=float(cfg.min_range_m),
            max_range_m=float(cfg.max_range_m),
            max_candidates=int(cfg.max_candidates),
            semantic_clearance_m=float(cfg.semantic_clearance_m),
            candidate_spacing_m=float(cfg.candidate_spacing_m),
            frontier_proximity_m=float(cfg.frontier_proximity_m),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        empty["reason"] = "frontier_candidate_build_failed"
        return empty
    if not raw_candidates:
        empty["reason"] = "no_geometric_frontier_candidate"
        return empty

    verification_config = VerificationConfig(
        robot_radius_m=float(cfg.robot_radius_m),
        preferred_clearance_m=float(cfg.preferred_clearance_m),
    )
    checked: List[Dict[str, Any]] = []
    verified: List[Dict[str, Any]] = []
    for raw in raw_candidates:
        candidate = dict(raw)
        frontier_id = "F%s" % candidate.get("id", len(checked) + 1)
        target = (
            float(candidate["world_x"]),
            float(candidate["world_y"]),
        )
        verification = verify_world_target(
            window,
            target,
            config=verification_config,
        )
        item = {
            "id": frontier_id,
            "world_x": round(target[0], 4),
            "world_y": round(target[1], 4),
            "clearance_m": round(
                float(candidate.get("clearance_m", 0.0)),
                3,
            ),
            "radius_m": round(
                float(candidate.get("radius_m", 0.0)),
                3,
            ),
            "unknown_frontier_distance_m": round(
                float(
                    candidate.get(
                        "unknown_frontier_distance_m",
                        0.0,
                    )
                ),
                3,
            ),
            "verified": bool(verification.valid),
            "verification_reason": str(verification.reason),
            "path_length_m": round(
                float(verification.total_length_m),
                3,
            ),
            "waypoints_world_xy": list(
                verification.waypoints_world_xy
            ),
        }
        checked.append(item)
        if verification.valid:
            item["score"] = round(
                _candidate_score(item, cfg),
                6,
            )
            verified.append(item)

    if not verified:
        empty.update(
            {
                "status": "no_verified_frontier",
                "candidates": checked,
                "checked_count": len(checked),
                "reason": "all_frontier_candidates_rejected_by_bev_astar",
            }
        )
        return empty
    verified.sort(
        key=lambda item: (
            -float(item.get("score", -1e9)),
            float(item.get("path_length_m", 1e9)),
            str(item.get("id", "")),
        )
    )
    selected = dict(verified[0])
    return {
        "status": "verified_frontier_available",
        "source": "geometric_global_bev_frontiers",
        "control_impact": "none",
        "selected": selected,
        "candidates": verified[:int(cfg.max_candidates)],
        "checked_count": len(checked),
        "verified_count": len(verified),
        "reason": "current_bev_astar_verified_fallback",
    }


def _candidate_score(
    candidate: Dict[str, Any],
    config: FrontierFallbackConfig,
) -> float:
    clearance = max(0.0, float(candidate.get("clearance_m", 0.0)))
    radius = max(0.0, float(candidate.get("radius_m", 0.0)))
    path_length = max(
        0.0,
        float(candidate.get("path_length_m", 0.0)),
    )
    frontier_distance = max(
        0.0,
        float(
            candidate.get(
                "unknown_frontier_distance_m",
                0.0,
            )
        ),
    )
    frontier_bonus = 1.0 - min(
        1.0,
        frontier_distance / max(float(config.frontier_proximity_m), 1e-6),
    )
    return (
        0.55 * clearance
        + 0.35 * frontier_bonus
        - 0.12 * abs(radius - 2.8)
        - 0.08 * path_length
    )
