"""Data contracts and coordinate helpers for semantic topology memory."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


class NodeKind(str, Enum):
    ROOM = "room"
    CORRIDOR = "corridor"
    JUNCTION = "junction"
    PORTAL = "portal"
    OBJECT = "object"


class EdgeKind(str, Enum):
    CONTAINS = "contains"
    CONNECTS = "connects"
    CANDIDATE_TRANSITION = "candidate_transition"
    VISIBLE_FROM = "visible_from"


class NodeStatus(str, Enum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    STALE = "stale"
    BLOCKED = "blocked"


class EdgeStatus(str, Enum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    STALE = "stale"
    BLOCKED = "blocked"


class ExplorationState(str, Enum):
    UNEXPLORED = "unexplored"
    PARTIAL = "partial"
    EXPLORED = "explored"


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be numeric" % name)
    if not math.isfinite(result):
        raise ValueError("%s must be finite" % name)
    return result


def _bool_mask(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError("%s must be a two-dimensional mask" % name)
    return array.astype(bool, copy=True)


@dataclass
class BEVSnapshot:
    """Immutable-by-convention input to the topology extractor.

    ``origin_x`` and ``origin_y`` locate the world coordinate at the
    lower-left corner of the raster.  Row zero is the top of the map, so a
    5 cm raster maps pixel centres to:

        world_x = origin_x + (column + 0.5) * resolution_m
        world_y = origin_y + (height - row - 0.5) * resolution_m
    """

    walkable: np.ndarray
    blocked: np.ndarray
    unknown: np.ndarray
    resolution_m: float
    origin_x: float
    origin_y: float
    revision: int = 0
    epoch: int = 0
    stamp: float = 0.0
    robot_xy: Optional[Tuple[float, float]] = None
    robot_yaw: Optional[float] = None

    def __post_init__(self) -> None:
        self.walkable = _bool_mask(self.walkable, "walkable")
        self.blocked = _bool_mask(self.blocked, "blocked")
        self.unknown = _bool_mask(self.unknown, "unknown")
        if (
            self.walkable.shape != self.blocked.shape
            or self.walkable.shape != self.unknown.shape
        ):
            raise ValueError("walkable, blocked and unknown masks must match")
        self.resolution_m = _finite_float(self.resolution_m, "resolution_m")
        if self.resolution_m <= 0.0:
            raise ValueError("resolution_m must be positive")
        self.origin_x = _finite_float(self.origin_x, "origin_x")
        self.origin_y = _finite_float(self.origin_y, "origin_y")
        self.revision = max(0, int(self.revision))
        self.epoch = max(0, int(self.epoch))
        self.stamp = _finite_float(self.stamp, "stamp")
        if self.robot_xy is not None:
            if len(self.robot_xy) != 2:
                raise ValueError("robot_xy must contain x and y")
            self.robot_xy = (
                _finite_float(self.robot_xy[0], "robot_xy.x"),
                _finite_float(self.robot_xy[1], "robot_xy.y"),
            )
        if self.robot_yaw is not None:
            self.robot_yaw = _finite_float(self.robot_yaw, "robot_yaw")

    @property
    def height(self) -> int:
        return int(self.walkable.shape[0])

    @property
    def width(self) -> int:
        return int(self.walkable.shape[1])

    @classmethod
    def from_centered_masks(
        cls,
        walkable: Any,
        blocked: Any,
        unknown: Any,
        *,
        resolution_m: float,
        center_x: float,
        center_y: float,
        revision: int = 0,
        epoch: int = 0,
        stamp: float = 0.0,
        robot_xy: Optional[Tuple[float, float]] = None,
        robot_yaw: Optional[float] = None,
    ) -> "BEVSnapshot":
        array = _bool_mask(walkable, "walkable")
        origin_x = float(center_x) - array.shape[1] * float(resolution_m) / 2.0
        origin_y = float(center_y) - array.shape[0] * float(resolution_m) / 2.0
        return cls(
            walkable=walkable,
            blocked=blocked,
            unknown=unknown,
            resolution_m=resolution_m,
            origin_x=origin_x,
            origin_y=origin_y,
            revision=revision,
            epoch=epoch,
            stamp=stamp,
            robot_xy=robot_xy,
            robot_yaw=robot_yaw,
        )

    @classmethod
    def from_hsgm_masks(
        cls,
        walkable: Any,
        blocked: Any,
        unknown: Any,
        *,
        center_x: float,
        center_y: float,
        view_range_m: float,
        revision: int = 0,
        epoch: int = 0,
        stamp: float = 0.0,
        robot_xy: Optional[Tuple[float, float]] = None,
        robot_yaw: Optional[float] = None,
    ) -> "BEVSnapshot":
        array = _bool_mask(walkable, "walkable")
        if array.shape[0] != array.shape[1]:
            raise ValueError("HSGM masks must be square")
        resolution_m = float(view_range_m) / float(array.shape[1])
        return cls.from_centered_masks(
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

    def pixel_to_world(self, pixel_x: float, pixel_y: float) -> Tuple[float, float]:
        world_x = self.origin_x + (float(pixel_x) + 0.5) * self.resolution_m
        world_y = (
            self.origin_y
            + (float(self.height) - float(pixel_y) - 0.5) * self.resolution_m
        )
        return world_x, world_y

    def world_to_pixel(
        self,
        world_x: float,
        world_y: float,
    ) -> Optional[Tuple[int, int]]:
        x = int(math.floor((float(world_x) - self.origin_x) / self.resolution_m))
        y = int(
            math.floor(
                (float(world_y) - self.origin_y) / self.resolution_m
            )
        )
        y = self.height - 1 - y
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return None
        return x, y

    def bounds(self) -> Tuple[float, float, float, float]:
        return (
            self.origin_x,
            self.origin_y,
            self.origin_x + self.width * self.resolution_m,
            self.origin_y + self.height * self.resolution_m,
        )

    def copy(self) -> "BEVSnapshot":
        return copy.deepcopy(self)


@dataclass
class TopologyNode:
    id: str
    kind: NodeKind
    status: NodeStatus = NodeStatus.CANDIDATE
    exploration_state: ExplorationState = ExplorationState.UNEXPLORED
    label: str = ""
    aliases: List[str] = field(default_factory=list)
    description: str = ""
    confidence: float = 0.0
    observation_count: int = 0
    missed_updates: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    last_revision: int = 0
    map_epoch: int = 0
    anchor_xy: Tuple[float, float] = (0.0, 0.0)
    evidence: Dict[str, Any] = field(default_factory=dict)
    geometry: Dict[str, Any] = field(default_factory=dict)
    visit_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, NodeKind):
            self.kind = NodeKind(str(self.kind))
        if not isinstance(self.status, NodeStatus):
            self.status = NodeStatus(str(self.status))
        if not isinstance(self.exploration_state, ExplorationState):
            self.exploration_state = ExplorationState(
                str(self.exploration_state)
            )
        self.anchor_xy = (
            _finite_float(self.anchor_xy[0], "anchor_xy.x"),
            _finite_float(self.anchor_xy[1], "anchor_xy.y"),
        )
        self.confidence = min(1.0, max(0.0, _finite_float(self.confidence, "confidence")))
        self.observation_count = max(0, int(self.observation_count))
        self.missed_updates = max(0, int(self.missed_updates))
        self.last_revision = max(0, int(self.last_revision))
        self.map_epoch = max(0, int(self.map_epoch))
        self.visit_count = max(0, int(self.visit_count))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "kind": self.kind.value,
            "status": self.status.value,
            "exploration_state": self.exploration_state.value,
            "label": str(self.label),
            "aliases": list(self.aliases),
            "description": str(self.description),
            "confidence": round(float(self.confidence), 6),
            "observation_count": int(self.observation_count),
            "missed_updates": int(self.missed_updates),
            "first_seen": round(float(self.first_seen), 6),
            "last_seen": round(float(self.last_seen), 6),
            "last_revision": int(self.last_revision),
            "map_epoch": int(self.map_epoch),
            "anchor_xy": [
                round(float(self.anchor_xy[0]), 6),
                round(float(self.anchor_xy[1]), 6),
            ],
            "evidence": _json_safe(self.evidence),
            "geometry": _json_safe(self.geometry),
            "visit_count": int(self.visit_count),
        }


@dataclass
class TopologyEdge:
    id: str
    kind: EdgeKind
    source_id: str
    target_id: str
    status: EdgeStatus = EdgeStatus.CANDIDATE
    confidence: float = 0.0
    observation_count: int = 0
    missed_updates: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    last_revision: int = 0
    map_epoch: int = 0
    requires_revalidation: bool = False
    evidence: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EdgeKind):
            self.kind = EdgeKind(str(self.kind))
        if not isinstance(self.status, EdgeStatus):
            self.status = EdgeStatus(str(self.status))
        self.source_id = str(self.source_id)
        self.target_id = str(self.target_id)
        self.confidence = min(1.0, max(0.0, _finite_float(self.confidence, "confidence")))
        self.observation_count = max(0, int(self.observation_count))
        self.missed_updates = max(0, int(self.missed_updates))
        self.last_revision = max(0, int(self.last_revision))
        self.map_epoch = max(0, int(self.map_epoch))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "kind": self.kind.value,
            "source_id": str(self.source_id),
            "target_id": str(self.target_id),
            "status": self.status.value,
            "confidence": round(float(self.confidence), 6),
            "observation_count": int(self.observation_count),
            "missed_updates": int(self.missed_updates),
            "first_seen": round(float(self.first_seen), 6),
            "last_seen": round(float(self.last_seen), 6),
            "last_revision": int(self.last_revision),
            "map_epoch": int(self.map_epoch),
            "requires_revalidation": bool(self.requires_revalidation),
            "evidence": _json_safe(self.evidence),
        }


@dataclass
class SemanticTopology:
    nodes: Dict[str, TopologyNode] = field(default_factory=dict)
    edges: Dict[str, TopologyEdge] = field(default_factory=dict)
    revision: int = 0
    map_epoch: int = 0
    updated_at: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def active_nodes(self, kinds: Optional[Iterable[NodeKind]] = None) -> List[TopologyNode]:
        allowed = set(kinds) if kinds is not None else None
        result = []
        for node in self.nodes.values():
            if node.status != NodeStatus.ACTIVE:
                continue
            if allowed is not None and node.kind not in allowed:
                continue
            result.append(node)
        return sorted(result, key=lambda item: item.id)

    def active_edges(self, kinds: Optional[Iterable[EdgeKind]] = None) -> List[TopologyEdge]:
        allowed = set(kinds) if kinds is not None else None
        result = []
        for edge in self.edges.values():
            if edge.status != EdgeStatus.ACTIVE or edge.requires_revalidation:
                continue
            if edge.source_id not in self.nodes or edge.target_id not in self.nodes:
                continue
            source = self.nodes[edge.source_id]
            target = self.nodes[edge.target_id]
            if source.status != NodeStatus.ACTIVE or target.status != NodeStatus.ACTIVE:
                continue
            if allowed is not None and edge.kind not in allowed:
                continue
            result.append(edge)
        return sorted(result, key=lambda item: item.id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "revision": int(self.revision),
            "map_epoch": int(self.map_epoch),
            "updated_at": round(float(self.updated_at), 6),
            "diagnostics": _json_safe(self.diagnostics),
            "nodes": [
                self.nodes[node_id].to_dict()
                for node_id in sorted(self.nodes)
            ],
            "edges": [
                self.edges[edge_id].to_dict()
                for edge_id in sorted(self.edges)
            ],
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )


def _json_safe(value: Any, depth: int = 0) -> Any:
    """Convert numpy containers and non-finite values to strict JSON data."""
    if depth > 12:
        return "<max-depth>"
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item, depth + 1) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), depth + 1)
    return str(value)
