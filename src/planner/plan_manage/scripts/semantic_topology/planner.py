"""High-level known-target and unknown-target search planning."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Dict, List, Optional, Tuple

from .memory import SemanticTopologyMemory
from .schema import (
    EdgeKind,
    NodeKind,
    TopologyEdge,
    TopologyNode,
)


@dataclass
class TopologyPlan:
    query_type: str
    status: str
    target_label: str = ""
    current_region_id: Optional[str] = None
    target_node_id: Optional[str] = None
    goal_region_id: Optional[str] = None
    observation_xy: Optional[Tuple[float, float]] = None
    route_node_ids: List[str] = field(default_factory=list)
    route: List[Dict[str, Any]] = field(default_factory=list)
    cost: Optional[float] = None
    score: Optional[float] = None
    reason: str = ""
    fallback: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_type": self.query_type,
            "status": self.status,
            "target_label": self.target_label,
            "current_region_id": self.current_region_id,
            "target_node_id": self.target_node_id,
            "goal_region_id": self.goal_region_id,
            "observation_xy": (
                [float(self.observation_xy[0]), float(self.observation_xy[1])]
                if self.observation_xy is not None
                else None
            ),
            "route_node_ids": list(self.route_node_ids),
            "route": list(self.route),
            "cost": self.cost,
            "score": self.score,
            "reason": self.reason,
            "fallback": self.fallback,
            "details": dict(self.details),
        }


@dataclass
class ExplorationConfig:
    information_gain_weight: float = 1.80
    unexplored_weight: float = 1.00
    partial_weight: float = 0.30
    semantic_affinity_weight: float = 0.90
    distance_weight: float = 0.32
    revisit_penalty: float = 0.45
    max_candidates: int = 5


_NAVIGATION_EDGE_KINDS = (
    EdgeKind.CONNECTS,
    EdgeKind.CANDIDATE_TRANSITION,
)


class TopologyPlanner:
    """Plan over the stable symbolic graph without producing ROS goals."""

    def __init__(
        self,
        memory: SemanticTopologyMemory,
        exploration_config: Optional[ExplorationConfig] = None,
    ) -> None:
        self.memory = memory
        self.exploration_config = exploration_config or ExplorationConfig()

    def plan(
        self,
        target_label: str,
        *,
        include_scored_routes: bool = False,
    ) -> TopologyPlan:
        """Use known object memory first, then fall back to exploration."""
        known = self.plan_known_target(target_label)
        if known.status not in ("target_not_in_memory", "target_not_confirmed"):
            if include_scored_routes:
                known.details["exploration_fallback"] = self.plan_unknown_target(
                    target_label
                ).to_dict()
            return known
        return self.plan_unknown_target(target_label)

    def plan_known_target(self, target_label: str) -> TopologyPlan:
        label = str(target_label).strip()
        if not label:
            return TopologyPlan(
                query_type="known_target",
                status="empty_target",
                reason="target label is empty",
            )
        current_id = self.memory.current_region_id
        if current_id is None:
            return TopologyPlan(
                query_type="known_target",
                status="no_current_region",
                target_label=label,
                reason="robot is not inside an active remembered region",
                fallback="safe_frontier",
            )

        matches = [
            node
            for node in self.memory.topology.active_nodes((NodeKind.OBJECT,))
            if _label_matches(label, node)
        ]
        if not matches:
            return TopologyPlan(
                query_type="known_target",
                status="target_not_in_memory",
                target_label=label,
                current_region_id=current_id,
                reason="no confirmed matching object node is remembered",
                fallback="room_and_frontier_exploration",
            )

        candidates: List[TopologyPlan] = []
        for obj in matches:
            room_ids = self._object_room_ids(obj.id)
            if not room_ids:
                candidates.append(
                    TopologyPlan(
                        query_type="known_target",
                        status="target_without_room",
                        target_label=label,
                        current_region_id=current_id,
                        target_node_id=obj.id,
                        observation_xy=_observation_xy(obj),
                        cost=float("inf"),
                        reason=(
                            "object is remembered but has no confirmed room "
                            "association"
                        ),
                        fallback="verify_observation_anchor_with_bev",
                    )
                )
                continue
            for room_id in room_ids:
                route_ids, cost, route = self._shortest_route(
                    current_id,
                    room_id,
                )
                if not route_ids:
                    continue
                recency_bonus = _recency_bonus(obj)
                ranking_cost = (
                    cost
                    + (1.0 - float(obj.confidence)) * 0.40
                    - recency_bonus * 0.20
                )
                status = (
                    "already_in_target_room"
                    if current_id == room_id
                    else "known_target_route"
                )
                candidates.append(
                    TopologyPlan(
                        query_type="known_target",
                        status=status,
                        target_label=label,
                        current_region_id=current_id,
                        target_node_id=obj.id,
                        goal_region_id=room_id,
                        observation_xy=_observation_xy(obj),
                        route_node_ids=route_ids,
                        route=route,
                        cost=round(float(cost), 6),
                        reason=(
                            "current room already contains the confirmed target"
                            if status == "already_in_target_room"
                            else "route to the target room, then use its safe observation anchor"
                        ),
                        details={
                            "matched_object_id": obj.id,
                            "matched_label": obj.label,
                            "object_confidence": round(
                                float(obj.confidence),
                                6,
                            ),
                            "metric_route_cost": round(float(cost), 6),
                            "ranking_score": round(
                                float(ranking_cost),
                                6,
                            ),
                            "room_association_confirmed": True,
                        },
                    )
                )

        if not candidates:
            return TopologyPlan(
                query_type="known_target",
                status="target_room_unreachable",
                target_label=label,
                current_region_id=current_id,
                reason=(
                    "matching object is remembered, but its room has no active "
                    "current-BEV transition path"
                ),
                fallback="safe_frontier",
            )
        candidates.sort(
            key=lambda item: (
                0 if item.status == "already_in_target_room" else 1,
                (
                    float(item.cost)
                    if math.isfinite(float(item.cost or 0.0))
                    else float("inf")
                ),
            )
        )
        best = candidates[0]
        best.details["alternative_count"] = len(candidates) - 1
        return best

    def plan_unknown_target(
        self,
        target_label: str,
        *,
        room_limit: Optional[int] = None,
    ) -> TopologyPlan:
        """Rank unexplored rooms, then corridors when no room is available."""
        label = str(target_label).strip()
        current_id = self.memory.current_region_id
        if current_id is None:
            return TopologyPlan(
                query_type="unknown_target",
                status="no_current_region",
                target_label=label,
                reason="robot is not inside an active remembered region",
                fallback="safe_frontier",
            )

        # Prefer the semantic region level.  A disconnected room must not
        # hide reachable corridor exploration, so corridors are considered
        # whenever the active room set has no reachable non-current target.
        room_candidates = self.memory.topology.active_nodes(
            (NodeKind.ROOM,)
        )
        candidates = [
            node
            for node in room_candidates
            if node.id == current_id
            or self._shortest_route(current_id, node.id)[0]
        ]
        if not any(node.id != current_id for node in candidates):
            candidates = self.memory.topology.active_nodes(
                (NodeKind.CORRIDOR,)
            )
        scored: List[TopologyPlan] = []
        for node in candidates:
            if node.id == current_id:
                continue
            route_ids, distance_cost, route = self._shortest_route(
                current_id,
                node.id,
            )
            if not route_ids:
                continue
            information = min(
                1.0,
                max(
                    0.0,
                    float(
                        node.geometry.get(
                            "unknown_nearby_ratio",
                            0.0,
                        )
                    ),
                ),
            )
            exploration_bonus = {
                "unexplored": self.exploration_config.unexplored_weight,
                "partial": self.exploration_config.partial_weight,
                "explored": 0.0,
            }.get(node.exploration_state.value, 0.0)
            affinity = self.memory.cooccurrence_affinity(
                label,
                node.id,
            )
            revisit = min(
                3.0,
                float(node.visit_count),
            ) * self.exploration_config.revisit_penalty
            score = (
                self.exploration_config.information_gain_weight * information
                + exploration_bonus
                + self.exploration_config.semantic_affinity_weight * affinity
                - self.exploration_config.distance_weight * distance_cost
                - revisit
            )
            reasons = []
            if information > 0.0:
                reasons.append("touches unknown space")
            if node.exploration_state.value != "explored":
                reasons.append("is not fully explored")
            if affinity > 0.0:
                reasons.append("matches remembered object co-occurrence")
            if node.visit_count:
                reasons.append("has a revisit penalty")
            if not reasons:
                reasons.append("has the shortest currently verified topology route")
            scored.append(
                TopologyPlan(
                    query_type="unknown_target",
                    status="exploration_proposal",
                    target_label=label,
                    current_region_id=current_id,
                    goal_region_id=node.id,
                    route_node_ids=route_ids,
                    route=route,
                    cost=round(float(distance_cost), 6),
                    score=round(float(score), 6),
                    reason="; ".join(reasons),
                    fallback="safe_frontier",
                    details={
                        "information_gain": round(information, 6),
                        "exploration_bonus": round(exploration_bonus, 6),
                        "semantic_affinity": round(affinity, 6),
                        "visit_count": int(node.visit_count),
                        "exploration_state": node.exploration_state.value,
                        "goal_region_label": node.label,
                    },
                )
            )

        if not scored:
            return TopologyPlan(
                query_type="unknown_target",
                status="no_reachable_unexplored_region",
                target_label=label,
                current_region_id=current_id,
                reason=(
                    "the active graph has no reachable non-current room or "
                    "corridor"
                ),
                fallback="safe_frontier",
            )
        scored.sort(
            key=lambda item: (
                -float(item.score if item.score is not None else -1e9),
                float(item.cost if item.cost is not None else 1e9),
                item.goal_region_id or "",
            )
        )
        limit = int(
            room_limit or self.exploration_config.max_candidates
        )
        limit = max(1, limit)
        best = scored[0]
        best.details["alternatives"] = [
            plan.to_dict()
            for plan in scored[1:limit]
        ]
        return best

    def _object_room_ids(self, object_id: str) -> List[str]:
        room_ids = []
        for edge in self.memory.topology.active_edges((EdgeKind.CONTAINS,)):
            if object_id == edge.source_id:
                room_ids.append(edge.target_id)
            elif object_id == edge.target_id:
                room_ids.append(edge.source_id)
        return sorted(set(room_ids))

    def _shortest_route(
        self,
        start_id: str,
        goal_id: str,
    ) -> Tuple[List[str], float, List[Dict[str, Any]]]:
        topology = self.memory.topology
        if start_id not in topology.nodes or goal_id not in topology.nodes:
            return [], float("inf"), []
        if start_id == goal_id:
            node = topology.nodes[start_id]
            return (
                [start_id],
                0.0,
                [
                    {
                        "node_id": start_id,
                        "kind": node.kind.value,
                        "label": node.label,
                        "anchor_xy": [
                            round(float(node.anchor_xy[0]), 6),
                            round(float(node.anchor_xy[1]), 6),
                        ],
                    }
                ],
            )
        adjacency: Dict[str, List[Tuple[str, TopologyEdge, float]]] = {}
        for edge in topology.active_edges(_NAVIGATION_EDGE_KINDS):
            multiplier = (
                1.16
                if edge.kind == EdgeKind.CANDIDATE_TRANSITION
                else 1.0
            )
            confidence_penalty = (1.0 - float(edge.confidence)) * 0.25
            cost = max(0.05, _anchor_distance(topology, edge)) * multiplier + confidence_penalty
            adjacency.setdefault(edge.source_id, []).append(
                (edge.target_id, edge, cost)
            )
            adjacency.setdefault(edge.target_id, []).append(
                (edge.source_id, edge, cost)
            )

        queue: List[Tuple[float, str]] = [(0.0, start_id)]
        distances: Dict[str, float] = {start_id: 0.0}
        parents: Dict[str, Tuple[str, TopologyEdge]] = {}
        while queue:
            current_distance, node_id = heapq.heappop(queue)
            if current_distance > distances.get(node_id, float("inf")) + 1e-12:
                continue
            if node_id == goal_id:
                break
            for neighbor, edge, step_cost in adjacency.get(node_id, []):
                candidate = current_distance + step_cost
                if candidate >= distances.get(neighbor, float("inf")) - 1e-12:
                    continue
                distances[neighbor] = candidate
                parents[neighbor] = (node_id, edge)
                heapq.heappush(queue, (candidate, neighbor))
        if goal_id not in distances:
            return [], float("inf"), []
        node_path = [goal_id]
        edge_path: List[TopologyEdge] = []
        while node_path[-1] != start_id:
            parent = parents.get(node_path[-1])
            if parent is None:
                return [], float("inf"), []
            previous, edge = parent
            edge_path.append(edge)
            node_path.append(previous)
        node_path.reverse()
        edge_path.reverse()
        route = []
        for index, node_id in enumerate(node_path):
            node = topology.nodes[node_id]
            incoming = edge_path[index - 1] if index > 0 else None
            route.append(
                {
                    "node_id": node_id,
                    "kind": node.kind.value,
                    "label": node.label,
                    "anchor_xy": [
                        round(float(node.anchor_xy[0]), 6),
                        round(float(node.anchor_xy[1]), 6),
                    ],
                    "status": node.status.value,
                    "exploration_state": node.exploration_state.value,
                    "incoming_edge": (
                        {
                            "id": incoming.id,
                            "kind": incoming.kind.value,
                            "confidence": round(float(incoming.confidence), 6),
                            "requires_revalidation": bool(
                                incoming.requires_revalidation
                            ),
                        }
                        if incoming is not None
                        else None
                    ),
                }
            )
        return node_path, distances[goal_id], route


def _label_matches(query: str, node: TopologyNode) -> bool:
    normalized = query.strip().casefold()
    labels = [node.label] + list(node.aliases)
    for value in labels:
        candidate = str(value).strip().casefold()
        if not candidate:
            continue
        if normalized == candidate:
            return True
        if len(normalized) >= 2 and len(candidate) >= 2:
            if normalized in candidate or candidate in normalized:
                return True
    return False


def _observation_xy(node: TopologyNode) -> Optional[Tuple[float, float]]:
    value = node.geometry.get("observation_xy")
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in (x, y)):
        return None
    return x, y


def _recency_bonus(node: TopologyNode) -> float:
    # The memory does not impose a wall-clock policy.  Normalize the ordinal
    # revision so the newest active object wins ties without making stale
    # wall-clock timestamps misleading.
    revision = max(0, int(node.last_revision))
    return 1.0 / (1.0 + math.exp(-0.10 * float(min(revision, 40))))


def _anchor_distance(
    topology: Any,
    edge: TopologyEdge,
) -> float:
    source = topology.nodes[edge.source_id]
    target = topology.nodes[edge.target_id]
    return math.hypot(
        source.anchor_xy[0] - target.anchor_xy[0],
        source.anchor_xy[1] - target.anchor_xy[1],
    )
