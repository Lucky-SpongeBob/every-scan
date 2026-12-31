"""Stable, incrementally updated semantic topology memory."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .extractor import (
    ObjectObservation,
    TopologyConfig,
    TopologyObservation,
    extract_topology,
)
from .schema import (
    BEVSnapshot,
    EdgeKind,
    EdgeStatus,
    ExplorationState,
    NodeKind,
    NodeStatus,
    SemanticTopology,
    TopologyEdge,
    TopologyNode,
)


@dataclass
class MemoryConfig:
    min_node_confirmations: int = 2
    min_edge_confirmations: int = 2
    stale_after_misses: int = 3
    expire_after_misses: int = 8
    room_match_distance_m: float = 1.25
    corridor_match_distance_m: float = 0.90
    portal_match_distance_m: float = 0.65
    junction_match_distance_m: float = 0.65
    object_min_confidence: float = 0.55
    object_merge_radius_m: float = 0.80
    object_stale_after_misses: int = 10
    object_expire_after_misses: int = 30


@dataclass(frozen=True)
class MapCorrection:
    """Rigid world-frame correction applied after relocalization."""

    dx: float = 0.0
    dy: float = 0.0
    dyaw_rad: float = 0.0
    origin_x: float = 0.0
    origin_y: float = 0.0
    epoch: Optional[int] = None


class SemanticTopologyMemory:
    """Maintain stable node identities from per-revision geometry observations.

    The memory is intentionally in-process only.  Serialization is provided so
    a later persistence layer can save the graph together with a verified
    geometric map snapshot, but this module never writes to disk.
    """

    def __init__(
        self,
        topology_config: Optional[TopologyConfig] = None,
        memory_config: Optional[MemoryConfig] = None,
        cooccurrence_priors: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self.topology_config = topology_config or TopologyConfig()
        self.memory_config = memory_config or MemoryConfig()
        self.topology = SemanticTopology()
        self._counters: Dict[str, int] = {}
        self._last_revision = -1
        self._last_epoch = 0
        self._observation: Optional[TopologyObservation] = None
        self._key_to_node_id: Dict[str, str] = {}
        self._current_region_id: Optional[str] = None
        self.audit: List[Dict[str, Any]] = []
        self._cooccurrence_counts: Dict[Tuple[str, str], int] = {}
        self._cooccurrence_priors: Dict[str, Dict[str, float]] = {
            str(target).strip().casefold(): {
                str(related).strip().casefold(): max(
                    0.0,
                    min(1.0, float(weight)),
                )
                for related, weight in related_values.items()
            }
            for target, related_values in (cooccurrence_priors or {}).items()
            if isinstance(related_values, dict)
        }

    @property
    def current_region_id(self) -> Optional[str]:
        return self._current_region_id

    def update(
        self,
        snapshot: BEVSnapshot,
        semantic_objects: Optional[Iterable[Dict[str, Any]]] = None,
    ) -> SemanticTopology:
        """Apply one map revision and return the current session topology."""
        if (
            self._last_revision >= 0
            and int(snapshot.epoch) != int(self._last_epoch)
        ):
            self._reset_for_new_epoch(snapshot.epoch, snapshot.revision)

        observation = extract_topology(
            snapshot,
            semantic_objects=semantic_objects,
            config=self.topology_config,
        )
        new_revision = int(snapshot.revision) > int(self._last_revision)
        self._key_to_node_id = self._merge_structural_nodes(
            snapshot,
            observation,
            count_confirmation=new_revision,
        )
        self._merge_structural_edges(
            snapshot,
            observation,
            count_confirmation=new_revision,
        )
        self._merge_objects(
            snapshot,
            observation.object_observations,
            count_confirmation=new_revision,
        )
        self._update_object_cooccurrence(snapshot, new_revision)
        self._update_robot_region(observation.robot_region_key, snapshot)

        self.topology.revision = max(
            int(self.topology.revision),
            int(snapshot.revision),
        )
        self.topology.map_epoch = int(snapshot.epoch)
        self.topology.updated_at = float(snapshot.stamp)
        self.topology.diagnostics = dict(observation.diagnostics)
        self.topology.diagnostics.update(
            {
                "memory_nodes": len(self.topology.nodes),
                "memory_edges": len(self.topology.edges),
                "active_nodes": len(self.topology.active_nodes()),
                "active_edges": len(self.topology.active_edges()),
                "current_region_id": self._current_region_id,
                "audit_entries": len(self.audit),
            }
        )
        self._last_revision = max(int(self._last_revision), int(snapshot.revision))
        self._last_epoch = int(snapshot.epoch)
        self._observation = observation
        return self.topology

    def record_map_correction(self, correction: MapCorrection) -> None:
        """Move world anchors, revoke old transitions, and preserve identities."""
        dx = float(correction.dx)
        dy = float(correction.dy)
        dyaw = float(correction.dyaw_rad)
        if not all(math.isfinite(value) for value in (dx, dy, dyaw)):
            raise ValueError("map correction must be finite")
        for node in self.topology.nodes.values():
            node.anchor_xy = _transform_xy(
                node.anchor_xy,
                dx,
                dy,
                dyaw,
                correction.origin_x,
                correction.origin_y,
            )
            _transform_node_geometry(
                node.geometry,
                dx,
                dy,
                dyaw,
                correction.origin_x,
                correction.origin_y,
            )
            if node.kind != NodeKind.OBJECT:
                node.evidence["geometry_revalidate"] = True
                if node.kind != NodeKind.ROOM:
                    node.evidence["pixel_geometry_stale"] = True
            if correction.epoch is not None:
                node.map_epoch = max(0, int(correction.epoch))

        for edge in self.topology.edges.values():
            if correction.epoch is not None:
                edge.map_epoch = max(0, int(correction.epoch))
            if edge.kind != EdgeKind.CONTAINS:
                edge.status = EdgeStatus.STALE
                edge.requires_revalidation = True

        if correction.epoch is not None:
            self._last_epoch = max(0, int(correction.epoch))
            self.topology.map_epoch = self._last_epoch
        self._append_audit(
            "map_correction",
            {
                "dx": dx,
                "dy": dy,
                "dyaw_rad": dyaw,
                "epoch": correction.epoch,
                "transition_edges_revoked": True,
            },
        )

    def mark_portal_state(self, portal_id: str, state: str) -> None:
        normalized = str(state).strip().casefold()
        if normalized not in ("open", "blocked", "unknown"):
            raise ValueError("portal state must be open, blocked, or unknown")
        node = self.topology.nodes.get(portal_id)
        if node is None or node.kind != NodeKind.PORTAL:
            raise KeyError("unknown portal: %s" % portal_id)
        node.geometry["access_state"] = normalized
        node.evidence["state_evidence"] = "external"
        if normalized == "blocked":
            node.status = NodeStatus.BLOCKED
            for edge in self.topology.edges.values():
                if portal_id in (edge.source_id, edge.target_id):
                    edge.status = EdgeStatus.BLOCKED
                    edge.requires_revalidation = True
        elif normalized == "open":
            node.status = NodeStatus.ACTIVE
        self._append_audit(
            "portal_state",
            {"portal_id": portal_id, "state": normalized},
        )

    def query_room_contains(self, room_id: str) -> List[TopologyNode]:
        node = self.topology.nodes.get(room_id)
        if node is None or node.kind != NodeKind.ROOM:
            return []
        room_objects = []
        for edge in self.topology.active_edges((EdgeKind.CONTAINS,)):
            if edge.target_id == room_id and edge.source_id in self.topology.nodes:
                room_objects.append(self.topology.nodes[edge.source_id])
            elif edge.source_id == room_id and edge.target_id in self.topology.nodes:
                room_objects.append(self.topology.nodes[edge.target_id])
        return sorted(
            (
                item
                for item in room_objects
                if item.kind == NodeKind.OBJECT
            ),
            key=lambda item: item.id,
        )

    def to_dict(self) -> Dict[str, Any]:
        return self.topology.to_dict()

    def cooccurrence_affinity(
        self,
        target_label: str,
        room_id: str,
    ) -> float:
        """Return a bounded [0, 1] target-to-room semantic affinity.

        Empirical pair counts come from objects repeatedly observed in the
        same room.  Optional priors can encode broad common-sense associations
        without assigning a hard room label.
        """
        target = str(target_label).strip().casefold()
        if not target or room_id not in self.topology.nodes:
            return 0.0
        room = self.topology.nodes[room_id]
        related_labels = set()
        if room.label and room.label != "unknown":
            related_labels.add(room.label.strip().casefold())
        for obj in self.query_room_contains(room_id):
            if obj.label:
                related_labels.add(obj.label.strip().casefold())
            related_labels.update(
                alias.strip().casefold()
                for alias in obj.aliases
                if alias.strip()
            )
        prior = self._cooccurrence_priors.get(target, {})
        scores = [prior.get(label, 0.0) for label in related_labels]
        for label in related_labels:
            pair = tuple(sorted((target, label)))
            count = self._cooccurrence_counts.get(pair, 0)
            if count > 0:
                scores.append(min(1.0, 0.20 + float(count) * 0.12))
        if not scores:
            return 0.0
        return max(0.0, min(1.0, max(scores)))

    def _merge_structural_nodes(
        self,
        snapshot: BEVSnapshot,
        observation: TopologyObservation,
        count_confirmation: bool,
    ) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        used_existing = set()
        for observed in observation.nodes:
            match = self._best_node_match(
                observed,
                used_existing,
            )
            if match is None:
                stable_id = self._next_id(observed.kind.value)
                node = TopologyNode(
                    id=stable_id,
                    kind=observed.kind,
                    status=NodeStatus.CANDIDATE,
                    exploration_state=ExplorationState.UNEXPLORED,
                    label=observed.label,
                    aliases=list(observed.aliases),
                    description=observed.description,
                    confidence=observed.confidence,
                    observation_count=1,
                    missed_updates=0,
                    first_seen=snapshot.stamp,
                    last_seen=snapshot.stamp,
                    last_revision=snapshot.revision,
                    map_epoch=snapshot.epoch,
                    anchor_xy=observed.anchor_xy,
                    evidence=dict(observed.evidence),
                    geometry=dict(observed.geometry),
                )
                self.topology.nodes[stable_id] = node
            else:
                stable_id = match.id
                used_existing.add(stable_id)
                previous_label = match.label
                previous_aliases = list(match.aliases)
                previous_visit_count = match.visit_count
                previous_exploration = match.exploration_state
                previous_created = match.first_seen
                match.status = _confirmed_status(
                    observed,
                    match,
                    snapshot,
                    count_confirmation,
                    self.memory_config.min_node_confirmations,
                )
                match.label = _prefer_label(previous_label, observed.label)
                match.aliases = sorted(
                    set(previous_aliases).union(observed.aliases)
                )
                match.description = (
                    observed.description or match.description
                )
                match.confidence = max(match.confidence, observed.confidence)
                match.missed_updates = 0
                match.first_seen = previous_created
                match.last_seen = snapshot.stamp
                match.last_revision = snapshot.revision
                match.map_epoch = snapshot.epoch
                match.anchor_xy = observed.anchor_xy
                match.evidence.update(observed.evidence)
                match.evidence.pop("geometry_revalidate", None)
                match.geometry = dict(observed.geometry)
                match.visit_count = previous_visit_count
                match.exploration_state = previous_exploration
            mapping[observed.id] = stable_id

        observed_ids = set(mapping.values())
        for node_id, node in list(self.topology.nodes.items()):
            if node.kind == NodeKind.OBJECT or node_id in observed_ids:
                continue
            if count_confirmation and node.last_revision < snapshot.revision:
                node.missed_updates += 1
                if node.missed_updates >= self.memory_config.expire_after_misses:
                    del self.topology.nodes[node_id]
                    continue
                if (
                    node.status == NodeStatus.ACTIVE
                    and node.missed_updates >= self.memory_config.stale_after_misses
                ):
                    node.status = NodeStatus.STALE
        return mapping

    def _merge_structural_edges(
        self,
        snapshot: BEVSnapshot,
        observation: TopologyObservation,
        count_confirmation: bool,
    ) -> None:
        observed_pairs = set()
        for observed in observation.edges:
            source_id = self._key_to_node_id.get(observed.source_id)
            target_id = self._key_to_node_id.get(observed.target_id)
            if not source_id or not target_id or source_id == target_id:
                continue
            pair = _edge_pair(source_id, target_id, observed.kind)
            observed_pairs.add(pair)
            existing = self._find_edge(*pair)
            if existing is None:
                edge_id = self._next_id("edge")
                edge = TopologyEdge(
                    id=edge_id,
                    kind=observed.kind,
                    source_id=source_id,
                    target_id=target_id,
                    status=EdgeStatus.CANDIDATE,
                    confidence=observed.confidence,
                    observation_count=1,
                    missed_updates=0,
                    first_seen=snapshot.stamp,
                    last_seen=snapshot.stamp,
                    last_revision=snapshot.revision,
                    map_epoch=snapshot.epoch,
                    requires_revalidation=False,
                    evidence=dict(observed.evidence),
                )
                self.topology.edges[edge_id] = edge
            else:
                if count_confirmation and existing.last_revision < snapshot.revision:
                    existing.observation_count += 1
                existing.status = (
                    EdgeStatus.ACTIVE
                    if existing.observation_count
                    >= self.memory_config.min_edge_confirmations
                    else EdgeStatus.CANDIDATE
                )
                existing.confidence = max(
                    existing.confidence,
                    observed.confidence,
                )
                existing.missed_updates = 0
                existing.last_seen = snapshot.stamp
                existing.last_revision = snapshot.revision
                existing.map_epoch = snapshot.epoch
                existing.requires_revalidation = False
                existing.evidence.update(observed.evidence)

        if count_confirmation:
            for edge in list(self.topology.edges.values()):
                if edge.kind == EdgeKind.CONTAINS:
                    continue
                pair = _edge_pair(edge.source_id, edge.target_id, edge.kind)
                if pair in observed_pairs or edge.last_revision >= snapshot.revision:
                    continue
                # A remembered transition is never trusted in a revision that
                # did not re-observe it.  Keep its identity for diagnostics,
                # but remove it from executable queries immediately.
                edge.requires_revalidation = True
                edge.missed_updates += 1
                if edge.missed_updates >= self.memory_config.expire_after_misses:
                    del self.topology.edges[edge.id]
                elif edge.missed_updates >= self.memory_config.stale_after_misses:
                    edge.status = EdgeStatus.STALE

    def _merge_objects(
        self,
        snapshot: BEVSnapshot,
        observations: Sequence[ObjectObservation],
        count_confirmation: bool,
    ) -> None:
        used_existing = set()
        observed_object_ids = set()
        for observed in observations:
            if observed.confidence < self.memory_config.object_min_confidence:
                continue
            room_id = self._key_to_node_id.get(
                observed.room_observation_key or ""
            )
            match = self._best_object_match(
                observed,
                room_id,
                used_existing,
            )
            if match is None:
                stable_id = self._next_id(NodeKind.OBJECT.value)
                initial_active = bool(observed.confirmed)
                node = TopologyNode(
                    id=stable_id,
                    kind=NodeKind.OBJECT,
                    status=(
                        NodeStatus.ACTIVE
                        if initial_active
                        else NodeStatus.CANDIDATE
                    ),
                    exploration_state=ExplorationState.EXPLORED,
                    label=observed.label,
                    aliases=list(observed.aliases),
                    description="",
                    confidence=observed.confidence,
                    observation_count=(
                        self.memory_config.min_node_confirmations
                        if initial_active
                        else 1
                    ),
                    missed_updates=0,
                    first_seen=snapshot.stamp,
                    last_seen=snapshot.stamp,
                    last_revision=snapshot.revision,
                    map_epoch=snapshot.epoch,
                    anchor_xy=observed.world_xy,
                    evidence=_object_evidence(observed, room_id),
                    geometry={
                        "room_id": room_id,
                        "observation_xy": (
                            list(observed.observation_xy)
                            if observed.observation_xy is not None
                            else None
                        ),
                    },
                )
                self.topology.nodes[stable_id] = node
            else:
                stable_id = match.id
                used_existing.add(stable_id)
                if (
                    count_confirmation
                    and match.last_revision < snapshot.revision
                ):
                    match.observation_count += 1
                if observed.confirmed:
                    match.observation_count = max(
                        match.observation_count,
                        self.memory_config.min_node_confirmations,
                    )
                match.status = (
                    NodeStatus.ACTIVE
                    if match.observation_count
                    >= self.memory_config.min_node_confirmations
                    else NodeStatus.CANDIDATE
                )
                match.confidence = max(match.confidence, observed.confidence)
                match.aliases = sorted(
                    set(match.aliases).union(observed.aliases)
                )
                match.anchor_xy = observed.world_xy
                match.last_seen = snapshot.stamp
                match.last_revision = snapshot.revision
                match.map_epoch = snapshot.epoch
                match.missed_updates = 0
                previous_room_id = match.geometry.get("room_id")
                effective_room_id = room_id or previous_room_id
                match.geometry.update(
                    {
                        "room_id": effective_room_id,
                        "observation_xy": (
                            list(observed.observation_xy)
                            if observed.observation_xy is not None
                            else match.geometry.get("observation_xy")
                        ),
                    }
                )
                match.evidence.update(_object_evidence(observed, room_id))
            observed_object_ids.add(stable_id)
            if room_id and room_id in self.topology.nodes:
                self._upsert_contains_edge(
                    stable_id,
                    room_id,
                    snapshot,
                    observed.confidence,
                )

        if count_confirmation:
            for node in list(self.topology.nodes.values()):
                if node.kind != NodeKind.OBJECT or node.id in observed_object_ids:
                    continue
                if node.last_revision >= snapshot.revision:
                    continue
                node.missed_updates += 1
                if node.missed_updates >= self.memory_config.object_expire_after_misses:
                    self._delete_node(node.id)
                elif node.missed_updates >= self.memory_config.object_stale_after_misses:
                    node.status = NodeStatus.STALE

    def _update_object_cooccurrence(
        self,
        snapshot: BEVSnapshot,
        count_confirmation: bool,
    ) -> None:
        if not count_confirmation:
            return
        labels_by_room: Dict[str, set] = {}
        for node in self.topology.nodes.values():
            if (
                node.kind != NodeKind.OBJECT
                or node.status != NodeStatus.ACTIVE
                or node.last_revision != snapshot.revision
            ):
                continue
            room_id = node.geometry.get("room_id")
            if not room_id:
                continue
            labels = {
                node.label.strip().casefold(),
                *(
                    alias.strip().casefold()
                    for alias in node.aliases
                    if alias.strip()
                ),
            }
            labels.discard("")
            labels_by_room.setdefault(str(room_id), set()).update(labels)
        for labels in labels_by_room.values():
            ordered = sorted(labels)
            for index, left in enumerate(ordered):
                for right in ordered[index + 1:]:
                    pair = tuple(sorted((left, right)))
                    self._cooccurrence_counts[pair] = (
                        self._cooccurrence_counts.get(pair, 0) + 1
                    )

    def _upsert_contains_edge(
        self,
        object_id: str,
        room_id: str,
        snapshot: BEVSnapshot,
        confidence: float,
    ) -> None:
        # The room contains the object regardless of which endpoint is listed
        # first.  Storing object -> room makes room object lists unambiguous.
        pair = _edge_pair(object_id, room_id, EdgeKind.CONTAINS)
        edge = self._find_edge(*pair)
        if edge is None:
            edge_id = self._next_id("edge")
            edge = TopologyEdge(
                id=edge_id,
                kind=EdgeKind.CONTAINS,
                source_id=object_id,
                target_id=room_id,
                status=EdgeStatus.ACTIVE,
                confidence=confidence,
                observation_count=max(
                    self.memory_config.min_edge_confirmations,
                    1,
                ),
                missed_updates=0,
                first_seen=snapshot.stamp,
                last_seen=snapshot.stamp,
                last_revision=snapshot.revision,
                map_epoch=snapshot.epoch,
                evidence={"source": "object_room_association"},
            )
            self.topology.edges[edge_id] = edge
            return
        edge.status = EdgeStatus.ACTIVE
        edge.requires_revalidation = False
        edge.last_seen = snapshot.stamp
        edge.last_revision = snapshot.revision
        edge.missed_updates = 0

    def _best_node_match(
        self,
        observed: TopologyNode,
        used_existing: set,
    ) -> Optional[TopologyNode]:
        best: Optional[Tuple[float, TopologyNode]] = None
        for node in self.topology.nodes.values():
            if node.id in used_existing or node.kind != observed.kind:
                continue
            if node.kind == NodeKind.OBJECT:
                continue
            score = _node_match_distance(observed, node)
            limit = {
                NodeKind.ROOM: self.memory_config.room_match_distance_m,
                NodeKind.CORRIDOR: self.memory_config.corridor_match_distance_m,
                NodeKind.PORTAL: self.memory_config.portal_match_distance_m,
                NodeKind.JUNCTION: self.memory_config.junction_match_distance_m,
            }[observed.kind]
            if score > limit:
                continue
            if best is None or score < best[0]:
                best = (score, node)
        return best[1] if best is not None else None

    def _best_object_match(
        self,
        observed: ObjectObservation,
        room_id: Optional[str],
        used_existing: set,
    ) -> Optional[TopologyNode]:
        best: Optional[Tuple[float, TopologyNode]] = None
        for node in self.topology.nodes.values():
            if (
                node.kind != NodeKind.OBJECT
                or node.id in used_existing
                or node.label.casefold() != observed.label.casefold()
            ):
                continue
            existing_room = node.geometry.get("room_id")
            if existing_room and room_id and existing_room != room_id:
                continue
            distance = math.hypot(
                node.anchor_xy[0] - observed.world_xy[0],
                node.anchor_xy[1] - observed.world_xy[1],
            )
            if distance > self.memory_config.object_merge_radius_m:
                continue
            if best is None or distance < best[0]:
                best = (distance, node)
        return best[1] if best is not None else None

    def _update_robot_region(
        self,
        observation_key: Optional[str],
        snapshot: BEVSnapshot,
    ) -> None:
        region_id = self._key_to_node_id.get(observation_key or "")
        if region_id is None or region_id not in self.topology.nodes:
            self._current_region_id = None
            return
        node = self.topology.nodes[region_id]
        region_changed = region_id != self._current_region_id
        self._current_region_id = region_id
        if node.status == NodeStatus.CANDIDATE:
            # Robot presence is independent evidence that the region exists.
            node.observation_count = max(
                node.observation_count,
                self.memory_config.min_node_confirmations,
            )
            node.status = NodeStatus.ACTIVE
        if region_changed and node.last_revision <= snapshot.revision:
            node.visit_count += 1
        unknown_ratio = float(
            node.geometry.get("unknown_nearby_ratio", 0.0)
        )
        if unknown_ratio <= 0.02:
            node.exploration_state = ExplorationState.EXPLORED
        else:
            node.exploration_state = ExplorationState.PARTIAL

    def _reset_for_new_epoch(self, epoch: int, revision: int) -> None:
        old_epoch = self._last_epoch
        self.topology = SemanticTopology(
            revision=revision,
            map_epoch=epoch,
        )
        self._counters.clear()
        self._key_to_node_id.clear()
        self._current_region_id = None
        self._cooccurrence_counts.clear()
        self._append_audit(
            "map_epoch_reset",
            {
                "old_epoch": old_epoch,
                "new_epoch": epoch,
                "reason": "epoch_changed_without_explicit_correction",
            },
        )

    def _next_id(self, prefix: str) -> str:
        value = int(self._counters.get(prefix, 0)) + 1
        self._counters[prefix] = value
        return "%s-%d" % (prefix, value)

    def _find_edge(
        self,
        source_id: str,
        target_id: str,
        kind: EdgeKind,
    ) -> Optional[TopologyEdge]:
        for edge in self.topology.edges.values():
            if (
                edge.kind == kind
                and {edge.source_id, edge.target_id}
                == {source_id, target_id}
            ):
                return edge
        return None

    def _delete_node(self, node_id: str) -> None:
        self.topology.nodes.pop(node_id, None)
        for edge_id, edge in list(self.topology.edges.items()):
            if node_id in (edge.source_id, edge.target_id):
                del self.topology.edges[edge_id]

    def _append_audit(self, kind: str, details: Dict[str, Any]) -> None:
        self.audit.append(
            {
                "kind": kind,
                "details": dict(details),
            }
        )
        if len(self.audit) > 128:
            self.audit = self.audit[-128:]


def _confirmed_status(
    observed: TopologyNode,
    existing: TopologyNode,
    snapshot: BEVSnapshot,
    count_confirmation: bool,
    minimum_confirmations: int,
) -> NodeStatus:
    if count_confirmation and existing.last_revision < snapshot.revision:
        existing.observation_count += 1
    if existing.observation_count >= minimum_confirmations:
        return NodeStatus.ACTIVE
    return NodeStatus.CANDIDATE


def _prefer_label(previous: str, observed: str) -> str:
    if previous and previous != "unknown":
        return previous
    return observed or previous


def _node_match_distance(
    observed: TopologyNode,
    existing: TopologyNode,
) -> float:
    center_distance = math.hypot(
        observed.anchor_xy[0] - existing.anchor_xy[0],
        observed.anchor_xy[1] - existing.anchor_xy[1],
    )
    if observed.kind == NodeKind.CORRIDOR:
        observed_points = observed.geometry.get("points_world") or []
        existing_points = existing.geometry.get("points_world") or []
        if observed_points and existing_points:
            start = observed_points[0]
            end = observed_points[-1]
            old_start = existing_points[0]
            old_end = existing_points[-1]
            direct = (
                math.hypot(start[0] - old_start[0], start[1] - old_start[1])
                + math.hypot(end[0] - old_end[0], end[1] - old_end[1])
            ) / 2.0
            reverse = (
                math.hypot(start[0] - old_end[0], start[1] - old_end[1])
                + math.hypot(end[0] - old_start[0], end[1] - old_start[1])
            ) / 2.0
            endpoint_distance = min(direct, reverse)
            return min(center_distance, endpoint_distance)
        return center_distance
    if observed.kind == NodeKind.ROOM:
        bbox_score = _world_bbox_iou(
            observed.geometry.get("bbox_world"),
            existing.geometry.get("bbox_world"),
        )
        if bbox_score >= 0.25:
            return center_distance * (1.0 - 0.45 * bbox_score)
    return center_distance


def _world_bbox_iou(left: Any, right: Any) -> float:
    if not isinstance(left, list) or not isinstance(right, list):
        return 0.0
    if len(left) != 4 or len(right) != 4:
        return 0.0
    try:
        lx0, ly0, lx1, ly1 = [float(value) for value in left]
        rx0, ry0, rx1, ry1 = [float(value) for value in right]
    except (TypeError, ValueError):
        return 0.0
    lx0, lx1 = sorted((lx0, lx1))
    ly0, ly1 = sorted((ly0, ly1))
    rx0, rx1 = sorted((rx0, rx1))
    ry0, ry1 = sorted((ry0, ry1))
    ix0, iy0 = max(lx0, rx0), max(ly0, ry0)
    ix1, iy1 = min(lx1, rx1), min(ly1, ry1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    left_area = max(0.0, lx1 - lx0) * max(0.0, ly1 - ly0)
    right_area = max(0.0, rx1 - rx0) * max(0.0, ry1 - ry0)
    union = left_area + right_area - intersection
    return intersection / union if union > 1e-12 else 0.0


def _edge_pair(
    source_id: str,
    target_id: str,
    kind: EdgeKind,
) -> Tuple[str, str, EdgeKind]:
    first, second = sorted((source_id, target_id))
    return first, second, kind


def _object_evidence(
    observed: ObjectObservation,
    room_id: Optional[str],
) -> Dict[str, Any]:
    evidence = dict(observed.evidence)
    evidence.update(
        {
            "source": observed.source,
            "confirmed": bool(observed.confirmed),
            "confidence": round(float(observed.confidence), 6),
            "room_id": room_id,
        }
    )
    return evidence


def _transform_xy(
    point: Sequence[float],
    dx: float,
    dy: float,
    dyaw: float,
    origin_x: float,
    origin_y: float,
) -> Tuple[float, float]:
    x = float(point[0]) - float(origin_x)
    y = float(point[1]) - float(origin_y)
    cosine = math.cos(dyaw)
    sine = math.sin(dyaw)
    return (
        float(origin_x) + cosine * x - sine * y + dx,
        float(origin_y) + sine * x + cosine * y + dy,
    )


def _transform_node_geometry(
    geometry: Dict[str, Any],
    dx: float,
    dy: float,
    dyaw: float,
    origin_x: float,
    origin_y: float,
) -> None:
    bbox = geometry.get("bbox_world")
    if isinstance(bbox, list) and len(bbox) == 4:
        corners = [
            _transform_xy(
                (bbox[0], bbox[1]),
                dx,
                dy,
                dyaw,
                origin_x,
                origin_y,
            ),
            _transform_xy(
                (bbox[0], bbox[3]),
                dx,
                dy,
                dyaw,
                origin_x,
                origin_y,
            ),
            _transform_xy(
                (bbox[2], bbox[1]),
                dx,
                dy,
                dyaw,
                origin_x,
                origin_y,
            ),
            _transform_xy(
                (bbox[2], bbox[3]),
                dx,
                dy,
                dyaw,
                origin_x,
                origin_y,
            ),
        ]
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        geometry["bbox_world"] = [
            round(min(xs), 6),
            round(min(ys), 6),
            round(max(xs), 6),
            round(max(ys), 6),
        ]
    for key in ("polygon_world", "points_world"):
        value = geometry.get(key)
        if not isinstance(value, list):
            continue
        transformed = []
        for point in value:
            if not isinstance(point, list) or len(point) < 2:
                continue
            changed = _transform_xy(
                point,
                dx,
                dy,
                dyaw,
                origin_x,
                origin_y,
            )
            transformed.append([round(changed[0], 6), round(changed[1], 6)])
        geometry[key] = transformed
    observation = geometry.get("observation_xy")
    if isinstance(observation, list) and len(observation) == 2:
        changed = _transform_xy(
            observation,
            dx,
            dy,
            dyaw,
            origin_x,
            origin_y,
        )
        geometry["observation_xy"] = [
            round(changed[0], 6),
            round(changed[1], 6),
        ]
