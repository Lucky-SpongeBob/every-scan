"""Validate symbolic topology plans against the current geometric BEV."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from bev_astar import plan_bev_path

from .planner import TopologyPlan
from .schema import (
    BEVSnapshot,
    NodeKind,
    NodeStatus,
    SemanticTopology,
    TopologyNode,
)


@dataclass
class VerificationConfig:
    robot_radius_m: float = 0.12
    preferred_clearance_m: float = 0.45
    search_margin_m: float = 2.0
    minimum_root_step_m: float = 0.20
    next_leg_max_distance_m: float = 6.0


@dataclass
class RouteVerification:
    valid: bool
    reason: str
    segments: List[Dict[str, Any]] = field(default_factory=list)
    path_world_xy: List[Tuple[float, float]] = field(default_factory=list)
    waypoints_world_xy: List[Tuple[float, float]] = field(default_factory=list)
    total_length_m: float = 0.0
    rejected_node_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "reason": self.reason,
            "segments": list(self.segments),
            "path_world_xy": [
                [round(float(x), 6), round(float(y), 6)]
                for x, y in self.path_world_xy
            ],
            "waypoints_world_xy": [
                [round(float(x), 6), round(float(y), 6)]
                for x, y in self.waypoints_world_xy
            ],
            "total_length_m": round(float(self.total_length_m), 6),
            "rejected_node_id": self.rejected_node_id,
        }


def verify_topology_plan(
    snapshot: BEVSnapshot,
    topology: SemanticTopology,
    plan: TopologyPlan,
    *,
    config: Optional[VerificationConfig] = None,
) -> RouteVerification:
    """Run current-BEV A* between consecutive symbolic route anchors.

    The symbolic graph never grants free-space authority.  This function
    converts the current robot component back to the coordinate convention
    used by the production BEV A* and rejects any route whose anchors cannot
    be connected with collision clearance.
    """
    cfg = config or VerificationConfig()
    if snapshot.robot_xy is None:
        return RouteVerification(
            valid=False,
            reason="robot_pose_unavailable",
        )
    if not plan.route_node_ids:
        return RouteVerification(
            valid=False,
            reason="topology_plan_has_no_route",
        )

    reachable = _reachable_component(snapshot)
    if reachable is None:
        return RouteVerification(
            valid=False,
            reason="robot_not_on_current_walkable_bev",
        )
    grounded = np.flipud(reachable)
    ground = grounded.astype(np.float32)
    obstacle = (~grounded).astype(np.float32)
    unknown = np.flipud(snapshot.unknown).astype(np.float32)

    targets: List[Tuple[str, Tuple[float, float]]] = []
    for index, node_id in enumerate(plan.route_node_ids):
        if index == 0 and node_id == plan.current_region_id:
            # The high-level plan begins in the region containing the robot;
            # sending the robot to its centroid first would create a needless
            # detour and can disagree with the live pose.
            continue
        node = topology.nodes.get(node_id)
        if node is None:
            return RouteVerification(
                valid=False,
                reason="route_node_missing_from_memory",
                rejected_node_id=node_id,
            )
        targets.append((node_id, node.anchor_xy))

    if (
        plan.status == "known_target_route"
        and plan.observation_xy is not None
    ):
        targets.append(("safe_observation_anchor", plan.observation_xy))

    if not targets:
        return RouteVerification(
            valid=True,
            reason="already_at_symbolic_target_without_motion",
            path_world_xy=[tuple(snapshot.robot_xy)],
            waypoints_world_xy=[tuple(snapshot.robot_xy)],
        )

    waypoints = [tuple(snapshot.robot_xy)]
    for _, point in targets:
        if (
            math.hypot(
                point[0] - waypoints[-1][0],
                point[1] - waypoints[-1][1],
            )
            <= cfg.minimum_root_step_m
        ):
            continue
        waypoints.append((float(point[0]), float(point[1])))
    if len(waypoints) == 1:
        return RouteVerification(
            valid=True,
            reason="all_route_anchors_coincide_with_current_pose",
            path_world_xy=[waypoints[0]],
            waypoints_world_xy=[waypoints[0]],
        )

    segments: List[Dict[str, Any]] = []
    merged_path: List[Tuple[float, float]] = []
    merged_waypoints: List[Tuple[float, float]] = []
    total_length = 0.0
    for index, (start, goal) in enumerate(zip(waypoints[:-1], waypoints[1:])):
        path, local_waypoints, message = plan_bev_path(
            ground,
            obstacle,
            0.5,
            0.5,
            snapshot.resolution_m,
            (snapshot.origin_x, snapshot.origin_y),
            start,
            goal,
            robot_radius_m=cfg.robot_radius_m,
            search_margin_m=cfg.search_margin_m,
            unknown=unknown,
            preferred_clearance_m=cfg.preferred_clearance_m,
        )
        target_index = min(index + 1, len(targets) - 1)
        rejected_id = targets[target_index][0]
        if path is None:
            segments.append(
                {
                    "start": [float(start[0]), float(start[1])],
                    "goal": [float(goal[0]), float(goal[1])],
                    "valid": False,
                    "message": str(message),
                    "target_id": rejected_id,
                }
            )
            return RouteVerification(
                valid=False,
                reason=str(message),
                segments=segments,
                path_world_xy=merged_path,
                waypoints_world_xy=merged_waypoints,
                total_length_m=total_length,
                rejected_node_id=rejected_id,
            )
        segment_length = _path_length(path)
        total_length += segment_length
        segments.append(
            {
                "start": [float(start[0]), float(start[1])],
                "goal": [float(goal[0]), float(goal[1])],
                "valid": True,
                "message": str(message),
                "length_m": round(segment_length, 6),
                "target_id": rejected_id,
            }
        )
        if not merged_path:
            merged_path.extend(path)
        else:
            merged_path.extend(path[1:])
        if not merged_waypoints:
            merged_waypoints.extend(local_waypoints)
        else:
            merged_waypoints.extend(local_waypoints[1:])

    return RouteVerification(
        valid=True,
        reason="current_bev_astar_verified",
        segments=segments,
        path_world_xy=merged_path,
        waypoints_world_xy=merged_waypoints,
        total_length_m=total_length,
    )


def verify_next_topology_leg(
    current_snapshot: BEVSnapshot,
    topology: SemanticTopology,
    plan: TopologyPlan,
    *,
    config: Optional[VerificationConfig] = None,
) -> RouteVerification:
    """Verify only the next high-level anchor on the current live BEV.

    Session topology may remember a valid room sequence across a whole
    building, while the current sensor viewport only covers the next few
    metres.  Treating all remembered free space as current would authorize a
    stale route.  This function therefore walks the high-level plan in order,
    keeps the longest prefix whose anchors are present in the current live
    viewport and within one short leg, and asks the production BEV A* to
    verify that prefix.  A stale or out-of-view first anchor is rejected;
    callers should then use the verified current-frame frontier fallback.
    """
    cfg = config or VerificationConfig()
    if not plan.route_node_ids:
        return RouteVerification(
            valid=False,
            reason="topology_plan_has_no_route",
        )
    if current_snapshot.robot_xy is None:
        return RouteVerification(
            valid=False,
            reason="robot_pose_unavailable",
        )

    current_id = plan.current_region_id
    ordered_ids = []
    for node_id in plan.route_node_ids:
        if node_id == current_id:
            continue
        if node_id not in ordered_ids:
            ordered_ids.append(str(node_id))
    if not ordered_ids:
        return verify_topology_plan(
            current_snapshot,
            topology,
            plan,
            config=cfg,
        )

    robot = (
        float(current_snapshot.robot_xy[0]),
        float(current_snapshot.robot_xy[1]),
    )
    prefix: List[str] = []
    rejected_reason = ""
    maximum_distance = max(
        0.25,
        float(cfg.next_leg_max_distance_m),
    )
    for node_id in ordered_ids:
        node = topology.nodes.get(node_id)
        if node is None:
            rejected_reason = "next_topology_node_missing_from_memory"
            break
        distance = math.hypot(
            float(node.anchor_xy[0]) - robot[0],
            float(node.anchor_xy[1]) - robot[1],
        )
        if distance > maximum_distance:
            rejected_reason = "next_topology_anchor_outside_leg_range"
            break
        pixel = current_snapshot.world_to_pixel(*node.anchor_xy)
        if pixel is None:
            rejected_reason = "next_topology_anchor_outside_current_bev"
            break
        x, y = pixel
        if bool(current_snapshot.blocked[y, x]):
            rejected_reason = "next_topology_anchor_blocked_in_current_bev"
            break
        if not bool(current_snapshot.walkable[y, x]):
            rejected_reason = "next_topology_anchor_unknown_in_current_bev"
            break
        prefix.append(node_id)

    if not prefix:
        return RouteVerification(
            valid=False,
            reason=(
                rejected_reason
                or "next_topology_anchor_not_available_in_current_bev"
            ),
        )

    reached_plan_target = (
        len(prefix) == len(ordered_ids)
        and prefix[-1] == plan.goal_region_id
    )
    leg_route_ids = (
        ([str(current_id)] if current_id is not None else [])
        + prefix
    )
    leg_plan = TopologyPlan(
        query_type=plan.query_type,
        status=plan.status,
        target_label=plan.target_label,
        current_region_id=plan.current_region_id,
        target_node_id=plan.target_node_id,
        goal_region_id=prefix[-1],
        observation_xy=(
            plan.observation_xy if reached_plan_target else None
        ),
        route_node_ids=leg_route_ids,
        route=list(plan.route),
        cost=plan.cost,
        score=plan.score,
        reason=plan.reason,
        fallback=plan.fallback,
        details=dict(plan.details),
    )
    result = verify_topology_plan(
        current_snapshot,
        topology,
        leg_plan,
        config=cfg,
    )
    if result.valid and len(prefix) < len(ordered_ids):
        result.reason = "next_current_bev_leg_verified"
    return result


def verify_world_target(
    snapshot: BEVSnapshot,
    target_xy: Tuple[float, float],
    *,
    config: Optional[VerificationConfig] = None,
) -> RouteVerification:
    """Verify one free-space target with the production BEV A* configuration.

    The synthetic two-node topology exists only to reuse the exact safety
    rules of :func:`verify_topology_plan`.  No topology edge or remembered
    route can grant motion authority to the target.
    """
    if snapshot.robot_xy is None:
        return RouteVerification(
            valid=False,
            reason="robot_pose_unavailable",
        )
    try:
        target = (
            float(target_xy[0]),
            float(target_xy[1]),
        )
    except (TypeError, ValueError, IndexError):
        return RouteVerification(
            valid=False,
            reason="fallback_target_invalid",
        )
    if not all(math.isfinite(value) for value in target):
        return RouteVerification(
            valid=False,
            reason="fallback_target_invalid",
        )
    topology = SemanticTopology()
    current_id = "fallback-current"
    target_id = "fallback-target"
    topology.nodes[current_id] = TopologyNode(
        id=current_id,
        kind=NodeKind.JUNCTION,
        status=NodeStatus.ACTIVE,
        anchor_xy=tuple(snapshot.robot_xy),
    )
    topology.nodes[target_id] = TopologyNode(
        id=target_id,
        kind=NodeKind.JUNCTION,
        status=NodeStatus.ACTIVE,
        anchor_xy=target,
    )
    plan = TopologyPlan(
        query_type="safe_frontier_fallback",
        status="exploration_proposal",
        current_region_id=current_id,
        goal_region_id=target_id,
        route_node_ids=[current_id, target_id],
    )
    result = verify_topology_plan(
        snapshot,
        topology,
        plan,
        config=config,
    )
    if result.rejected_node_id == target_id:
        result.rejected_node_id = "safe_frontier_fallback"
    return result


def _reachable_component(snapshot: BEVSnapshot) -> Optional[np.ndarray]:
    free = snapshot.walkable & ~snapshot.blocked
    robot_pixel = snapshot.world_to_pixel(*snapshot.robot_xy)
    if robot_pixel is None or not bool(free[robot_pixel[1], robot_pixel[0]]):
        return None
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
    label = int(labels[robot_pixel[1], robot_pixel[0]])
    if label <= 0:
        return None
    return labels == label


def _path_length(points: Sequence[Sequence[float]]) -> float:
    return sum(
        math.hypot(
            float(second[0]) - float(first[0]),
            float(second[1]) - float(first[1]),
        )
        for first, second in zip(points[:-1], points[1:])
    )
