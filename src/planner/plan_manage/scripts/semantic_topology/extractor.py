"""Extract a room/corridor/portal graph from a geometric BEV snapshot."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .schema import (
    BEVSnapshot,
    EdgeKind,
    EdgeStatus,
    NodeKind,
    NodeStatus,
    TopologyEdge,
    TopologyNode,
)


Pixel = Tuple[int, int]


class TopologyExtractionError(ValueError):
    """Raised when the geometric input cannot safely produce a topology."""


@dataclass
class TopologyConfig:
    """Tunable geometry thresholds for the first semantic-topology MVP."""

    restrict_to_robot_component: bool = True
    room_min_clearance_m: float = 0.55
    room_min_peak_clearance_m: float = 0.80
    room_seed_opening_m: float = 0.50
    room_region_clearance_m: float = 0.32
    room_region_expand_m: float = 0.65
    room_min_area_m2: float = 0.80
    room_min_solidity: float = 0.45
    room_max_aspect_ratio: float = 3.2
    room_min_cross_dimension_m: float = 1.20
    corridor_min_length_m: float = 0.25
    corridor_contract_length_m: float = 0.80
    junction_merge_radius_m: float = 0.32
    junction_min_branches: int = 3
    portal_min_width_m: float = 0.55
    portal_max_width_m: float = 1.65
    portal_min_attached_neighbors: int = 2
    portal_lookahead_m: float = 1.00
    portal_min_depth_m: float = 0.12
    portal_merge_radius_m: float = 0.35
    portal_attachment_max_m: float = 1.00
    attachment_max_gap_m: float = 0.70
    object_merge_radius_m: float = 0.80
    unknown_information_band_m: float = 1.00
    polygon_epsilon_m: float = 0.08
    polyline_step_m: float = 0.25
    skeleton_max_iterations: int = 256
    excluded_object_labels: Tuple[str, ...] = ("person",)


@dataclass
class ObjectObservation:
    label: str
    world_xy: Tuple[float, float]
    confidence: float
    source: str
    room_observation_key: Optional[str] = None
    observation_xy: Optional[Tuple[float, float]] = None
    aliases: List[str] = field(default_factory=list)
    confirmed: bool = False
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TopologyObservation:
    nodes: List[TopologyNode]
    edges: List[TopologyEdge]
    object_observations: List[ObjectObservation]
    masks_by_node_key: Dict[str, np.ndarray]
    robot_region_key: Optional[str]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _GeometryRecord:
    key: str
    kind: NodeKind
    mask: np.ndarray
    anchor_px: Pixel
    geometry: Dict[str, Any]
    confidence: float
    evidence: Dict[str, Any]
    endpoints_px: List[Pixel] = field(default_factory=list)


def extract_topology(
    snapshot: BEVSnapshot,
    semantic_objects: Optional[Iterable[Dict[str, Any]]] = None,
    config: Optional[TopologyConfig] = None,
) -> TopologyObservation:
    """Build one geometry observation without retaining historical state."""
    cfg = config or TopologyConfig()
    _validate_config(cfg)
    resolution = snapshot.resolution_m
    free = snapshot.walkable & ~snapshot.blocked
    diagnostics: Dict[str, Any] = {
        "input_free_cells": int(np.count_nonzero(free)),
        "resolution_m": resolution,
    }

    if cfg.restrict_to_robot_component and snapshot.robot_xy is not None:
        free, component_info = _robot_component_free_space(snapshot, free)
        diagnostics.update(component_info)
    elif cfg.restrict_to_robot_component:
        diagnostics["robot_component_restriction"] = "skipped_without_robot_pose"

    if not np.any(free):
        raise TopologyExtractionError("no_robot_reachable_free_space")

    clearance_px = cv2.distanceTransform(
        free.astype(np.uint8),
        cv2.DIST_L2,
        5,
    )
    skeleton = _thin_mask(
        free,
        max_iterations=int(cfg.skeleton_max_iterations),
    )
    if not np.any(skeleton):
        skeleton = free.copy()
        diagnostics["skeleton_fallback"] = "free_space"

    unknown_band = _near_mask(
        snapshot.unknown,
        cfg.unknown_information_band_m / resolution,
    )
    records: List[_GeometryRecord] = []
    room_records = _extract_rooms(
        snapshot,
        free,
        clearance_px,
        unknown_band,
        cfg,
    )
    records.extend(room_records)
    room_union = np.zeros_like(free, dtype=bool)
    for record in room_records:
        room_union |= record.mask

    junction_records = _extract_junctions(
        snapshot,
        skeleton,
        clearance_px,
        room_union,
        cfg,
    )
    records.extend(junction_records)

    portal_records = _extract_portals(
        snapshot,
        free,
        skeleton,
        clearance_px,
        room_union,
        junction_records,
        cfg,
    )
    records.extend(portal_records)

    critical_mask = room_union.copy()
    cut_radius_px = max(1, int(round(cfg.portal_merge_radius_m / resolution)))
    for record in junction_records + portal_records:
        critical_mask |= _disk_around(
            record.mask.shape,
            record.anchor_px,
            cut_radius_px,
        )
    corridor_records = _extract_corridors(
        snapshot,
        skeleton & ~critical_mask,
        clearance_px,
        room_union,
        unknown_band,
        cfg,
    )
    records.extend(corridor_records)

    edges = _build_edges(snapshot, records, cfg)
    records, edges, simplification = _simplify_topology_graph(
        snapshot,
        records,
        edges,
        cfg,
    )
    masks = {record.key: record.mask for record in records}
    nodes = [
        TopologyNode(
            id=record.key,
            kind=record.kind,
            status=NodeStatus.CANDIDATE,
            label=_default_label(record.kind),
            confidence=record.confidence,
            observation_count=1,
            first_seen=snapshot.stamp,
            last_seen=snapshot.stamp,
            last_revision=snapshot.revision,
            map_epoch=snapshot.epoch,
            anchor_xy=snapshot.pixel_to_world(*record.anchor_px),
            evidence=dict(record.evidence),
            geometry=dict(record.geometry),
        )
        for record in records
    ]
    simplified_rooms = [
        record for record in records if record.kind == NodeKind.ROOM
    ]
    simplified_corridors = [
        record for record in records if record.kind == NodeKind.CORRIDOR
    ]
    simplified_junctions = [
        record for record in records if record.kind == NodeKind.JUNCTION
    ]
    simplified_portals = [
        record for record in records if record.kind == NodeKind.PORTAL
    ]
    robot_region_key = _robot_region_key(
        snapshot,
        simplified_rooms,
        simplified_corridors,
    )
    objects = _extract_objects(
        snapshot,
        semantic_objects or [],
        free,
        room_records,
        cfg,
    )

    diagnostics.update(
        {
            "reachable_free_cells": int(np.count_nonzero(free)),
            "unknown_cells": int(np.count_nonzero(snapshot.unknown)),
            "rooms": len(simplified_rooms),
            "corridors": len(simplified_corridors),
            "junctions": len(simplified_junctions),
            "portals": len(simplified_portals),
            "objects": len(objects),
            "skeleton_cells": int(np.count_nonzero(skeleton)),
            "graph_simplification": simplification,
        }
    )
    return TopologyObservation(
        nodes=nodes,
        edges=edges,
        object_observations=objects,
        masks_by_node_key=masks,
        robot_region_key=robot_region_key,
        diagnostics=diagnostics,
    )


def _validate_config(config: TopologyConfig) -> None:
    numeric_positive = (
        "room_min_clearance_m",
        "room_min_peak_clearance_m",
        "room_seed_opening_m",
        "room_region_clearance_m",
        "room_region_expand_m",
        "room_min_area_m2",
        "room_min_solidity",
        "room_max_aspect_ratio",
        "room_min_cross_dimension_m",
        "corridor_min_length_m",
        "corridor_contract_length_m",
        "junction_merge_radius_m",
        "portal_min_width_m",
        "portal_max_width_m",
        "portal_lookahead_m",
        "portal_merge_radius_m",
        "portal_attachment_max_m",
        "attachment_max_gap_m",
        "object_merge_radius_m",
        "unknown_information_band_m",
        "polygon_epsilon_m",
        "polyline_step_m",
    )
    for name in numeric_positive:
        value = float(getattr(config, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("%s must be finite and positive" % name)
    if config.portal_min_width_m > config.portal_max_width_m:
        raise ValueError("portal_min_width_m must not exceed portal_max_width_m")
    if config.corridor_contract_length_m < config.corridor_min_length_m:
        raise ValueError(
            "corridor_contract_length_m must not be below corridor_min_length_m"
        )
    if int(config.junction_min_branches) < 3:
        raise ValueError("junction_min_branches must be at least 3")
    if int(config.portal_min_attached_neighbors) < 2:
        raise ValueError(
            "portal_min_attached_neighbors must be at least 2"
        )
    if config.room_region_clearance_m >= config.room_min_clearance_m:
        raise ValueError(
            "room_region_clearance_m must be below room_min_clearance_m"
        )
    if config.room_min_peak_clearance_m < config.room_min_clearance_m:
        raise ValueError(
            "room_min_peak_clearance_m must not be below room_min_clearance_m"
        )


def _robot_component_free_space(
    snapshot: BEVSnapshot,
    free: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    pixel = snapshot.world_to_pixel(*snapshot.robot_xy)
    if pixel is None or not bool(free[pixel[1], pixel[0]]):
        raise TopologyExtractionError("robot_not_in_reachable_free_space")
    count, labels = cv2.connectedComponents(
        free.astype(np.uint8),
        connectivity=8,
    )
    label = int(labels[pixel[1], pixel[0]])
    if label <= 0:
        raise TopologyExtractionError("robot_not_in_reachable_free_space")
    reachable = labels == label
    return reachable, {
        "robot_pixel": [int(pixel[0]), int(pixel[1])],
        "free_components": max(0, int(count) - 1),
        "robot_component_label": label,
        "dropped_unreachable_cells": int(
            np.count_nonzero(free & ~reachable)
        ),
    }


def _extract_rooms(
    snapshot: BEVSnapshot,
    free: np.ndarray,
    clearance_px: np.ndarray,
    unknown_band: np.ndarray,
    config: TopologyConfig,
) -> List[_GeometryRecord]:
    resolution = snapshot.resolution_m
    min_clearance_px = config.room_min_clearance_m / resolution
    seed_mask = free & (clearance_px >= min_clearance_px)
    opening_px = max(
        1,
        int(round(config.room_seed_opening_m / resolution)),
    )
    opened_seed = cv2.morphologyEx(
        seed_mask.astype(np.uint8),
        cv2.MORPH_OPEN,
        _elliptical_kernel(opening_px),
    ).astype(bool)
    if np.any(opened_seed):
        seed_mask = opened_seed
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        seed_mask.astype(np.uint8),
        connectivity=8,
    )
    min_seed_area = max(
        1,
        int(round((config.room_min_area_m2 * 0.35) / (resolution ** 2))),
    )
    records: List[_GeometryRecord] = []
    next_index = 1
    for label in range(1, count):
        x, y, width, height, area = [int(value) for value in stats[label]]
        if area < min_seed_area:
            continue
        component = labels == label
        expanded = _expand_room_seed(
            component,
            free,
            clearance_px,
            config.room_region_clearance_m / resolution,
            config.room_region_expand_m / resolution,
        )
        if not np.any(expanded):
            continue
        region = _component_containing(expanded, component)
        if region is None:
            continue
        region_area_m2 = (
            float(np.count_nonzero(region)) * resolution * resolution
        )
        if region_area_m2 < config.room_min_area_m2:
            continue
        if _mask_solidity(region) < config.room_min_solidity:
            # Crossroads and T junctions can temporarily look "wide" in a
            # clearance transform, but their area fills only a small part of
            # the convex hull.  They remain corridor/junction geometry.
            continue
        peak_pixel = _peak_clearance_pixel(region, clearance_px)
        peak_clearance_m = (
            float(clearance_px[peak_pixel[1], peak_pixel[0]]) * resolution
        )
        if peak_clearance_m < config.room_min_peak_clearance_m:
            continue
        coords = np.column_stack(np.nonzero(region))
        aspect = _point_cloud_aspect(coords)
        bbox = _mask_bbox(region)
        cross_dimension_m = (
            min(bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1)
            * resolution
        )
        if (
            aspect > config.room_max_aspect_ratio
            and cross_dimension_m < config.room_min_cross_dimension_m
        ):
            continue
        unknown_ratio = _mask_fraction(
            region & unknown_band,
            region,
        )
        key = "obs:room:%d" % next_index
        next_index += 1
        geometry = _region_geometry(
            snapshot,
            region,
            config.polygon_epsilon_m,
        )
        geometry.update(
            {
                "area_m2": round(region_area_m2, 6),
                "peak_clearance_m": round(peak_clearance_m, 6),
                "estimated_width_m": round(2.0 * peak_clearance_m, 6),
                "aspect_ratio": round(aspect, 6),
                "unknown_nearby_ratio": round(unknown_ratio, 6),
            }
        )
        records.append(
            _GeometryRecord(
                key=key,
                kind=NodeKind.ROOM,
                mask=region,
                anchor_px=peak_pixel,
                geometry=geometry,
                confidence=min(
                    0.98,
                    0.72
                    + min(0.16, region_area_m2 * 0.015)
                    + min(0.10, peak_clearance_m * 0.04),
                ),
                evidence={
                    "source": "geometric_bev_clearance_basin",
                    "seed_cells": area,
                    "geometry_verified": True,
                },
            )
        )
    return records


def _expand_room_seed(
    seed: np.ndarray,
    free: np.ndarray,
    clearance_px: np.ndarray,
    minimum_clearance_px: float,
    expand_px: float,
) -> np.ndarray:
    distance_from_seed = cv2.distanceTransform(
        (~seed).astype(np.uint8),
        cv2.DIST_L2,
        5,
    )
    return (
        free
        & (clearance_px >= minimum_clearance_px)
        & (distance_from_seed <= expand_px)
    )


def _component_containing(
    mask: np.ndarray,
    seed: np.ndarray,
) -> Optional[np.ndarray]:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    values = labels[seed & mask]
    values = values[values > 0]
    if values.size == 0:
        return None
    selected = int(np.bincount(values).argmax())
    if selected <= 0:
        return None
    return labels == selected


def _extract_junctions(
    snapshot: BEVSnapshot,
    skeleton: np.ndarray,
    clearance_px: np.ndarray,
    room_union: np.ndarray,
    config: TopologyConfig,
) -> List[_GeometryRecord]:
    degrees = _skeleton_neighbor_count(skeleton)
    junction_mask = skeleton & (degrees >= 3) & ~room_union
    if not np.any(junction_mask):
        return []
    resolution = snapshot.resolution_m
    clustered = _cluster_mask(
        junction_mask,
        config.junction_merge_radius_m / resolution,
    )
    count, labels = cv2.connectedComponents(clustered.astype(np.uint8), connectivity=8)
    records: List[_GeometryRecord] = []
    next_index = 1
    search_px = max(
        2,
        int(round(config.attachment_max_gap_m / resolution)),
    )
    for label in range(1, count):
        cluster = labels == label
        original = cluster & junction_mask
        if not np.any(original):
            continue
        coords = np.column_stack(np.nonzero(original))
        scores = clearance_px[original]
        anchor_row_col = coords[int(np.argmax(scores))]
        anchor = (int(anchor_row_col[1]), int(anchor_row_col[0]))
        branches = _branch_count_around(
            skeleton,
            anchor,
            search_px,
        )
        if branches < 3:
            continue
        key = "obs:junction:%d" % next_index
        next_index += 1
        geometry = _mask_bbox_geometry(snapshot, cluster)
        geometry.update(
            {
                "branch_count": branches,
                "center_clearance_m": round(
                    float(clearance_px[anchor[1], anchor[0]]) * resolution,
                    6,
                ),
            }
        )
        records.append(
            _GeometryRecord(
                key=key,
                kind=NodeKind.JUNCTION,
                mask=cluster,
                anchor_px=anchor,
                geometry=geometry,
                confidence=0.88,
                evidence={
                    "source": "bev_skeleton_branch",
                    "geometry_verified": True,
                },
            )
        )
    return records


def _branch_count_around(
    skeleton: np.ndarray,
    anchor: Pixel,
    radius_px: int,
) -> int:
    # Connected components include the large global background, so a globally
    # connected skeleton is not enough.  Count local boundary crossings instead.
    x0 = max(0, anchor[0] - radius_px - 2)
    x1 = min(skeleton.shape[1], anchor[0] + radius_px + 3)
    y0 = max(0, anchor[1] - radius_px - 2)
    y1 = min(skeleton.shape[0], anchor[1] + radius_px + 3)
    crop = skeleton[y0:y1, x0:x1]
    disk = _disk_around(
        crop.shape,
        (anchor[0] - x0, anchor[1] - y0),
        radius_px,
    )
    ring = _dilate_bool(disk, 1) & ~disk
    touching = crop & ring
    if not np.any(touching):
        return 0
    # Junctions in an 8-connected skeleton can touch adjacent ring pixels.
    # A small cluster collapses those adjacent contacts before counting.
    touching = _dilate_bool(touching, 1)
    branch_count, _ = cv2.connectedComponents(
        touching.astype(np.uint8),
        connectivity=8,
    )
    return max(0, int(branch_count) - 1)


def _extract_portals(
    snapshot: BEVSnapshot,
    free: np.ndarray,
    skeleton: np.ndarray,
    clearance_px: np.ndarray,
    room_union: np.ndarray,
    junction_records: Sequence[_GeometryRecord],
    config: TopologyConfig,
) -> List[_GeometryRecord]:
    if not np.any(room_union):
        # In the geometric-only MVP, a portal is a boundary between a
        # remembered broad region and the road network.  A clearance
        # constriction at a bare T junction without any adjacent room is a
        # junction feature, not a semantic door.
        return []
    resolution = snapshot.resolution_m
    clearance_m = clearance_px * resolution
    lookahead_px = max(1, int(round(config.portal_lookahead_m / resolution)))
    local_max = cv2.dilate(
        clearance_px.astype(np.float32),
        _elliptical_kernel(lookahead_px),
    )
    in_width = (
        (clearance_m >= config.portal_min_width_m / 2.0)
        & (clearance_m <= config.portal_max_width_m / 2.0)
    )
    bottleneck = (
        skeleton
        & in_width
        & (
            local_max
            >= clearance_px + config.portal_min_depth_m / resolution
        )
    )
    room_interface_radius = max(1, lookahead_px + 1)
    room_interface = (
        skeleton
        & ~room_union
        & in_width
        & _near_mask(room_union, room_interface_radius)
    )
    candidates = (bottleneck | room_interface) & _near_mask(
        room_union,
        max(1, lookahead_px + int(round(config.portal_merge_radius_m / resolution))),
    )
    for junction in junction_records:
        candidates &= ~_disk_around(
            candidates.shape,
            junction.anchor_px,
            max(1, int(round(config.junction_merge_radius_m / resolution))),
        )
    if not np.any(candidates):
        return []

    clustered = _cluster_mask(
        candidates,
        config.portal_merge_radius_m / resolution,
    )
    room_distance_px = cv2.distanceTransform(
        (~room_union).astype(np.uint8),
        cv2.DIST_L2,
        5,
    )
    count, labels = cv2.connectedComponents(clustered.astype(np.uint8), connectivity=8)
    selected: List[Pixel] = []
    next_index = 1
    records: List[_GeometryRecord] = []
    for label in range(1, count):
        region = labels == label
        points = region & candidates
        if not np.any(points):
            points = region & skeleton
        if not np.any(points):
            continue
        coords = np.column_stack(np.nonzero(points))
        values = clearance_px[points]
        minimum = float(np.min(values))
        tolerance = max(1.0, minimum * 0.05)
        near_minimum = values <= minimum + tolerance
        candidate_coords = coords[near_minimum]
        candidate_rows = candidate_coords[:, 0]
        candidate_cols = candidate_coords[:, 1]
        room_distances = room_distance_px[
            candidate_rows,
            candidate_cols,
        ]
        selected_index = int(np.argmin(room_distances))
        row_col = candidate_coords[selected_index]
        anchor = (int(row_col[1]), int(row_col[0]))
        if any(
            math.hypot(anchor[0] - prior[0], anchor[1] - prior[1])
            <= config.portal_merge_radius_m / resolution
            for prior in selected
        ):
            continue
        selected.append(anchor)
        passage_width_m = (
            2.0 * float(clearance_px[anchor[1], anchor[0]]) * resolution
        )
        if passage_width_m < config.portal_min_width_m:
            continue
        orientation = _skeleton_tangent_world(
            snapshot,
            skeleton,
            anchor,
            lookahead_px,
        )
        key = "obs:portal:%d" % next_index
        next_index += 1
        portal_mask = _disk_around(
            candidates.shape,
            anchor,
            max(1, int(round(config.portal_merge_radius_m / resolution))),
        )
        geometry = _mask_bbox_geometry(snapshot, portal_mask)
        geometry.update(
            {
                "width_m": round(passage_width_m, 6),
                "orientation_rad": round(orientation, 6),
                "access_state": "open",
            }
        )
        records.append(
            _GeometryRecord(
                key=key,
                kind=NodeKind.PORTAL,
                mask=portal_mask,
                anchor_px=anchor,
                geometry=geometry,
                confidence=min(0.96, 0.70 + passage_width_m * 0.14),
                evidence={
                    "source": "bev_clearance_bottleneck_or_room_interface",
                    "free_space_verified": True,
                    "geometry_verified": True,
                },
            )
        )
    return records


def _extract_corridors(
    snapshot: BEVSnapshot,
    corridor_skeleton: np.ndarray,
    clearance_px: np.ndarray,
    room_union: np.ndarray,
    unknown_band: np.ndarray,
    config: TopologyConfig,
) -> List[_GeometryRecord]:
    del room_union  # Kept in the signature to make the extraction boundary explicit.
    count, labels = cv2.connectedComponents(
        corridor_skeleton.astype(np.uint8),
        connectivity=8,
    )
    resolution = snapshot.resolution_m
    records: List[_GeometryRecord] = []
    next_index = 1
    for label in range(1, count):
        component = labels == label
        if np.count_nonzero(component) < 2:
            continue
        path = _longest_simple_path(component)
        if len(path) < 2:
            continue
        length_m = _polyline_length_m(path, resolution)
        if length_m < config.corridor_min_length_m:
            continue
        sampled = _sample_polyline(
            path,
            max(1, int(round(config.polyline_step_m / resolution))),
        )
        points_world = [snapshot.pixel_to_world(*pixel) for pixel in sampled]
        middle = sampled[len(sampled) // 2]
        clearance_values = [
            float(clearance_px[pixel[1], pixel[0]]) * resolution
            for pixel in sampled
        ]
        near = _near_mask(component, 1)
        unknown_ratio = _mask_fraction(component & unknown_band, component)
        key = "obs:corridor:%d" % next_index
        next_index += 1
        geometry = _mask_bbox_geometry(snapshot, component)
        geometry.update(
            {
                "length_m": round(length_m, 6),
                "points_px": [[int(x), int(y)] for x, y in sampled],
                "points_world": [
                    [round(float(x), 6), round(float(y), 6)]
                    for x, y in points_world
                ],
                "min_clearance_m": round(min(clearance_values), 6),
                "mean_clearance_m": round(
                    sum(clearance_values) / len(clearance_values),
                    6,
                ),
                "unknown_nearby_ratio": round(unknown_ratio, 6),
            }
        )
        records.append(
            _GeometryRecord(
                key=key,
                kind=NodeKind.CORRIDOR,
                mask=component,
                anchor_px=middle,
                geometry=geometry,
                confidence=min(
                    0.94,
                    0.66 + min(0.18, length_m * 0.015) + min(0.10, float(np.count_nonzero(near)) / 100000.0),
                ),
                evidence={
                    "source": "sparse_bev_skeleton_segment",
                    "geometry_verified": True,
                },
                endpoints_px=[sampled[0], sampled[-1]],
            )
        )
    return records


def _build_edges(
    snapshot: BEVSnapshot,
    records: Sequence[_GeometryRecord],
    config: TopologyConfig,
) -> List[TopologyEdge]:
    edge_specs: Dict[Tuple[str, str, EdgeKind], Dict[str, Any]] = {}
    attach_px = config.attachment_max_gap_m / snapshot.resolution_m
    portal_search_px = config.portal_attachment_max_m / snapshot.resolution_m

    def add_edge(
        source: _GeometryRecord,
        target: _GeometryRecord,
        kind: EdgeKind,
        distance_px: float,
        confidence: float,
    ) -> None:
        if source.key == target.key:
            return
        left, right = sorted((source.key, target.key))
        edge_key = (left, right, kind)
        current = edge_specs.get(edge_key)
        distance_m = float(distance_px) * snapshot.resolution_m
        if current is None or distance_m < current["distance_m"]:
            edge_specs[edge_key] = {
                "source": source.key,
                "target": target.key,
                "kind": kind,
                "distance_m": distance_m,
                "confidence": confidence,
            }

    corridors = [record for record in records if record.kind == NodeKind.CORRIDOR]
    portals = [record for record in records if record.kind == NodeKind.PORTAL]
    junctions = [record for record in records if record.kind == NodeKind.JUNCTION]
    rooms = [record for record in records if record.kind == NodeKind.ROOM]

    for corridor in corridors:
        for endpoint in corridor.endpoints_px:
            # Prefer the explicit critical nodes that cut the skeleton.  A room
            # is attached directly only when no portal/junction explains the
            # boundary, preventing a route from bypassing a known doorway.
            critical_candidates: List[Tuple[float, _GeometryRecord]] = []
            for node in portals + junctions:
                distance = _distance_to_record(endpoint, node)
                if distance <= attach_px:
                    critical_candidates.append((distance, node))
            if critical_candidates:
                distance, node = min(critical_candidates, key=lambda item: item[0])
                add_edge(
                    corridor,
                    node,
                    EdgeKind.CONNECTS,
                    distance,
                    0.90 if node.kind == NodeKind.PORTAL else 0.84,
                )
                continue
            room_candidates = [
                (_distance_to_record(endpoint, room), room)
                for room in rooms
                if _distance_to_record(endpoint, room) <= attach_px
            ]
            if room_candidates:
                distance, room = min(room_candidates, key=lambda item: item[0])
                add_edge(
                    corridor,
                    room,
                    EdgeKind.CANDIDATE_TRANSITION,
                    distance,
                    0.62,
                )

    structural_nodes = [
        record
        for record in records
        if record.kind in (NodeKind.ROOM, NodeKind.CORRIDOR, NodeKind.JUNCTION)
    ]
    for portal in portals:
        candidates: List[Tuple[float, float, _GeometryRecord]] = []
        for node in structural_nodes:
            distance, closest = _closest_record_point(portal.anchor_px, node)
            if distance > portal_search_px:
                continue
            vx = float(closest[0] - portal.anchor_px[0])
            vy = -(float(closest[1] - portal.anchor_px[1]))
            length = math.hypot(vx, vy)
            if length <= 1e-9:
                continue
            candidates.append((distance, length, node))
        candidates.sort(key=lambda item: item[0])
        chosen: List[Tuple[float, float, _GeometryRecord]] = []
        for candidate in candidates:
            if not chosen:
                chosen.append(candidate)
                continue
            if len(chosen) >= 2:
                break
            _, first_length, first = candidate
            del first_length
            chosen_distance, chosen_length, chosen_node = chosen[0]
            del chosen_distance, chosen_length
            first_vector = _closest_record_point(
                portal.anchor_px,
                chosen_node,
            )[1]
            current_vector = _closest_record_point(
                portal.anchor_px,
                candidate[2],
            )[1]
            dot = (
                (first_vector[0] - portal.anchor_px[0])
                * (current_vector[0] - portal.anchor_px[0])
                + (first_vector[1] - portal.anchor_px[1])
                * (current_vector[1] - portal.anchor_px[1])
            )
            first_norm = math.hypot(
                first_vector[0] - portal.anchor_px[0],
                first_vector[1] - portal.anchor_px[1],
            )
            current_norm = math.hypot(
                current_vector[0] - portal.anchor_px[0],
                current_vector[1] - portal.anchor_px[1],
            )
            cosine = dot / max(1e-9, first_norm * current_norm)
            if cosine <= 0.25:
                chosen.append(candidate)
        if not chosen and candidates:
            chosen = candidates[:2]
        for distance, _, node in chosen:
            add_edge(
                portal,
                node,
                EdgeKind.CONNECTS,
                distance,
                0.94,
            )

    # A portal with no local corridor can connect rooms on opposite sides.
    if len(rooms) >= 2:
        for portal in portals:
            nearby_rooms = sorted(
                (
                    _distance_to_record(portal.anchor_px, room),
                    room,
                )
                for room in rooms
                if _distance_to_record(portal.anchor_px, room)
                <= portal_search_px
            )
            for distance, room in nearby_rooms[:2]:
                add_edge(
                    portal,
                    room,
                    EdgeKind.CONNECTS,
                    distance,
                    0.90,
                )

    edges: List[TopologyEdge] = []
    for index, spec in enumerate(edge_specs.values(), start=1):
        edges.append(
            TopologyEdge(
                id="obs:edge:%d" % index,
                kind=spec["kind"],
                source_id=spec["source"],
                target_id=spec["target"],
                status=EdgeStatus.CANDIDATE,
                confidence=spec["confidence"],
                observation_count=1,
                first_seen=snapshot.stamp,
                last_seen=snapshot.stamp,
                last_revision=snapshot.revision,
                map_epoch=snapshot.epoch,
                evidence={
                    "distance_m": round(float(spec["distance_m"]), 6),
                    "geometry_verified": True,
                    "source": "current_bev",
                },
            )
        )
    return edges


def _simplify_topology_graph(
    snapshot: BEVSnapshot,
    records: Sequence[_GeometryRecord],
    edges: Sequence[TopologyEdge],
    config: TopologyConfig,
) -> Tuple[
    List[_GeometryRecord],
    List[TopologyEdge],
    Dict[str, Any],
]:
    """Contract tiny corridor fragments and discard invalid critical nodes.

    The skeleton is intentionally cut around rooms, portals and junctions.
    That makes room boundaries explicit, but it also leaves short pieces of
    the original corridor as separate nodes in noisy maps.  A physical
    corridor should not become a chain of tiny independent nodes, so short
    corridors are contracted into direct transition edges.  Portals must
    connect two surviving regions and junctions must retain at least their
    configured branch count.
    """
    by_key = {record.key: record for record in records}
    active = set(by_key)
    working_edges = list(edges)
    contracted: List[str] = []
    contracted_junctions: List[str] = []
    unattached_portals: List[str] = []
    low_degree_junctions: List[str] = []

    def incident_edges(key: str) -> List[TopologyEdge]:
        return [
            edge
            for edge in working_edges
            if key in (edge.source_id, edge.target_id)
        ]

    def neighbors_of(key: str) -> List[str]:
        result = []
        for edge in incident_edges(key):
            neighbor = (
                edge.target_id
                if edge.source_id == key
                else edge.source_id
            )
            if neighbor in active and neighbor != key:
                result.append(neighbor)
        return sorted(set(result))

    def add_contracted_edge(
        left_key: str,
        right_key: str,
        middle_key: str,
        left_edge: TopologyEdge,
        right_edge: TopologyEdge,
        *,
        middle_length_m: float,
        source: str,
    ) -> None:
        nonlocal working_edges
        kind = (
            EdgeKind.CANDIDATE_TRANSITION
            if EdgeKind.CANDIDATE_TRANSITION
            in (left_edge.kind, right_edge.kind)
            else EdgeKind.CONNECTS
        )
        edge = TopologyEdge(
            id="obs:edge:contracted",
            kind=kind,
            source_id=left_key,
            target_id=right_key,
            status=EdgeStatus.CANDIDATE,
            confidence=min(
                float(left_edge.confidence),
                float(right_edge.confidence),
            ),
            observation_count=1,
            missed_updates=0,
            first_seen=min(
                float(left_edge.first_seen),
                float(right_edge.first_seen),
            ),
            last_seen=max(
                float(left_edge.last_seen),
                float(right_edge.last_seen),
            ),
            last_revision=max(
                int(left_edge.last_revision),
                int(right_edge.last_revision),
            ),
            map_epoch=int(snapshot.epoch),
            evidence={
                "distance_m": round(
                    float(
                        left_edge.evidence.get("distance_m", 0.0)
                    )
                    + float(
                        right_edge.evidence.get("distance_m", 0.0)
                    )
                    + float(middle_length_m),
                    6,
                ),
                "geometry_verified": True,
                "source": source,
                "contracted_node_ids": [middle_key],
                "contracted_corridor_ids": (
                    [middle_key]
                    if source == "contracted_short_corridor"
                    else []
                ),
                "original_edge_ids": [
                    str(left_edge.id),
                    str(right_edge.id),
                ],
            },
        )
        pair = frozenset((left_key, right_key))
        existing = next(
            (
                item
                for item in working_edges
                if item.kind == edge.kind
                and frozenset((item.source_id, item.target_id)) == pair
            ),
            None,
        )
        if existing is None:
            working_edges.append(edge)
            return
        existing.confidence = min(
            float(existing.confidence),
            float(edge.confidence),
        )
        existing.evidence = dict(existing.evidence)
        existing.evidence.update(
            {
                "source": source,
                "geometry_verified": True,
                "contracted_node_ids": sorted(
                    set(
                        existing.evidence.get(
                            "contracted_node_ids",
                            [],
                        )
                    ).union([middle_key])
                ),
                "contracted_corridor_ids": sorted(
                    set(
                        existing.evidence.get(
                            "contracted_corridor_ids",
                            [],
                        )
                    ).union(
                        [middle_key]
                        if source == "contracted_short_corridor"
                        else []
                    )
                ),
            }
        )

    # Contract short degree-2 fragments first.  Keeping one-neighbor short
    # fragments until the end lets a chain of two short fragments collapse
    # into one direct transition instead of disappearing at the first step.
    changed = True
    while changed:
        changed = False
        for key in sorted(active):
            record = by_key[key]
            if record.kind != NodeKind.CORRIDOR:
                continue
            length_m = float(record.geometry.get("length_m", 0.0))
            if length_m >= float(config.corridor_contract_length_m):
                continue
            incident = incident_edges(key)
            neighbors = neighbors_of(key)
            if len(neighbors) < 2:
                continue
            for index, left_key in enumerate(neighbors):
                left_edges = [
                    edge
                    for edge in incident
                    if left_key in (edge.source_id, edge.target_id)
                ]
                if not left_edges:
                    continue
                for right_key in neighbors[index + 1:]:
                    right_edges = [
                        edge
                        for edge in incident
                        if right_key in (edge.source_id, edge.target_id)
                    ]
                    if not right_edges:
                        continue
                    add_contracted_edge(
                        left_key,
                        right_key,
                        key,
                        left_edges[0],
                        right_edges[0],
                        middle_length_m=length_m,
                        source="contracted_short_corridor",
                    )
            working_edges = [
                edge
                for edge in working_edges
                if key not in (edge.source_id, edge.target_id)
            ]
            active.remove(key)
            contracted.append(key)
            changed = True

    # A short fragment with fewer than two attachments is a dead spur.  It
    # cannot support a route and would otherwise reappear as a separate
    # corridor whenever the skeleton changes by one pixel.
    for key in sorted(active):
        record = by_key[key]
        if record.kind != NodeKind.CORRIDOR:
            continue
        length_m = float(record.geometry.get("length_m", 0.0))
        if (
            length_m < float(config.corridor_contract_length_m)
            and len(neighbors_of(key)) < 2
        ):
            working_edges = [
                edge
                for edge in working_edges
                if key not in (edge.source_id, edge.target_id)
            ]
            active.remove(key)
            contracted.append(key)

    # Portals must connect two surviving regions and junctions must retain
    # their configured branches.  Removing one kind of critical node can
    # lower the degree of the other, so prune to a fixed point.
    changed = True
    while changed:
        changed = False
        for key in sorted(active):
            record = by_key[key]
            if (
                record.kind == NodeKind.PORTAL
                and len(neighbors_of(key))
                < int(config.portal_min_attached_neighbors)
            ):
                working_edges = [
                    edge
                    for edge in working_edges
                    if key not in (edge.source_id, edge.target_id)
                ]
                active.remove(key)
                unattached_portals.append(key)
                changed = True
        for key in sorted(active):
            record = by_key[key]
            if (
                record.kind == NodeKind.JUNCTION
            ):
                incident = incident_edges(key)
                neighbors = neighbors_of(key)
                if len(neighbors) == 2:
                    left_key, right_key = neighbors
                    left_edges = [
                        edge
                        for edge in incident
                        if left_key in (edge.source_id, edge.target_id)
                    ]
                    right_edges = [
                        edge
                        for edge in incident
                        if right_key in (edge.source_id, edge.target_id)
                    ]
                    if left_edges and right_edges:
                        add_contracted_edge(
                            left_key,
                            right_key,
                            key,
                            left_edges[0],
                            right_edges[0],
                            middle_length_m=0.0,
                            source="contracted_degree_two_junction",
                        )
                    working_edges = [
                        edge
                        for edge in working_edges
                        if key not in (edge.source_id, edge.target_id)
                    ]
                    active.remove(key)
                    contracted_junctions.append(key)
                    changed = True
                elif len(neighbors) < int(
                    config.junction_min_branches
                ):
                    working_edges = [
                        edge
                        for edge in working_edges
                        if key not in (edge.source_id, edge.target_id)
                    ]
                    active.remove(key)
                    low_degree_junctions.append(key)
                    changed = True

    surviving_records = [
        record for record in records if record.key in active
    ]
    deduplicated: Dict[
        Tuple[str, str, EdgeKind],
        TopologyEdge,
    ] = {}
    for edge in working_edges:
        if (
            edge.source_id not in active
            or edge.target_id not in active
            or edge.source_id == edge.target_id
        ):
            continue
        key = (
            *sorted((edge.source_id, edge.target_id)),
            edge.kind,
        )
        current = deduplicated.get(key)
        if current is None or edge.confidence > current.confidence:
            deduplicated[key] = edge
    surviving_edges = []
    for index, key in enumerate(sorted(deduplicated), start=1):
        edge = deduplicated[key]
        edge.id = "obs:edge:%d" % index
        surviving_edges.append(edge)
    diagnostics = {
        "corridor_contract_length_m": round(
            float(config.corridor_contract_length_m),
            6,
        ),
        "contracted_corridors": len(contracted),
        "contracted_corridor_ids": sorted(contracted)[:32],
        "contracted_degree_two_junctions": len(
            contracted_junctions
        ),
        "contracted_junction_ids": sorted(
            contracted_junctions
        )[:32],
        "discarded_unattached_portals": len(unattached_portals),
        "discarded_portal_ids": sorted(unattached_portals)[:32],
        "discarded_low_degree_junctions": len(low_degree_junctions),
        "discarded_junction_ids": sorted(
            low_degree_junctions
        )[:32],
        "remaining_nodes": len(surviving_records),
        "remaining_edges": len(surviving_edges),
    }
    return surviving_records, surviving_edges, diagnostics


def _extract_objects(
    snapshot: BEVSnapshot,
    semantic_objects: Iterable[Dict[str, Any]],
    free: np.ndarray,
    room_records: Sequence[_GeometryRecord],
    config: TopologyConfig,
) -> List[ObjectObservation]:
    excluded = {item.casefold() for item in config.excluded_object_labels}
    parsed: List[ObjectObservation] = []
    for item in semantic_objects:
        observation = _parse_semantic_object(item, snapshot)
        if observation is None:
            continue
        if observation.label.casefold() in excluded:
            continue
        pixel = snapshot.world_to_pixel(*observation.world_xy)
        if pixel is None or not bool(free[pixel[1], pixel[0]]):
            # Objects are usually just outside the robot's walkable mask.
            # Retain a small band around confirmed free space so an object
            # beside a road can still belong to the observed room.
            if pixel is None or not bool(_near_mask(free, 2)[pixel[1], pixel[0]]):
                continue
        containing = _containing_room(pixel, room_records)
        if containing is None:
            containing = _nearest_room(pixel, room_records, config.attachment_max_gap_m / snapshot.resolution_m)
        observation.room_observation_key = (
            containing.key if containing is not None else None
        )
        parsed.append(observation)

    # Cluster duplicate detections from one snapshot before temporal memory is
    # applied.  This prevents two YOLO boxes on the same chair from becoming
    # two candidates on the next map revision.
    deduplicated: List[ObjectObservation] = []
    for observation in sorted(parsed, key=lambda item: item.confidence, reverse=True):
        existing = next(
            (
                item
                for item in deduplicated
                if item.label.casefold() == observation.label.casefold()
                and math.hypot(
                    item.world_xy[0] - observation.world_xy[0],
                    item.world_xy[1] - observation.world_xy[1],
                )
                <= config.object_merge_radius_m
                and (
                    item.room_observation_key is None
                    or observation.room_observation_key is None
                    or item.room_observation_key == observation.room_observation_key
                )
            ),
            None,
        )
        if existing is None:
            deduplicated.append(observation)
            continue
        existing.confidence = max(existing.confidence, observation.confidence)
        existing.confirmed = existing.confirmed or observation.confirmed
        existing.evidence.setdefault("merged_detections", 1)
        existing.evidence["merged_detections"] += 1
        existing.aliases = sorted(set(existing.aliases).union(observation.aliases))
        if observation.confidence >= existing.confidence:
            existing.observation_xy = observation.observation_xy or existing.observation_xy
    return deduplicated


def _parse_semantic_object(
    item: Any,
    snapshot: BEVSnapshot,
) -> Optional[ObjectObservation]:
    if not isinstance(item, dict):
        return None
    label = item.get("label", item.get("class", item.get("category", item.get("name", ""))))
    label = str(label).strip()
    if not label:
        return None
    try:
        confidence = float(item.get("confidence", item.get("score", 0.0)))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence) or confidence <= 0.0:
        return None
    world = item.get("world_xyz", item.get("target_xyz", item.get("position")))
    if world is None and "world_x" in item and "world_y" in item:
        world = [item["world_x"], item["world_y"]]
    if world is None or len(world) < 2:
        return None
    try:
        world_xy = (float(world[0]), float(world[1]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in world_xy):
        return None
    observation_xy = None
    for x_key, y_key in (
        ("observation_x", "observation_y"),
        ("safe_observation_x", "safe_observation_y"),
        ("anchor_x", "anchor_y"),
    ):
        if x_key in item and y_key in item:
            try:
                candidate = (float(item[x_key]), float(item[y_key]))
            except (TypeError, ValueError):
                continue
            if all(math.isfinite(value) for value in candidate):
                observation_xy = candidate
                break
    source = str(item.get("source", item.get("evidence_source", "semantic_detection")))
    evidence = {
        key: item[key]
        for key in (
            "bbox",
            "pixel_x",
            "pixel_y",
            "frame_width",
            "frame_height",
            "source",
            "timestamp",
        )
        if key in item
    }
    aliases_value = item.get("aliases")
    aliases = [
        str(value).strip()
        for value in (aliases_value or [])
        if str(value).strip()
    ]
    confirmed_value = item.get(
        "confirmed",
        source.casefold() in ("panorama_vlm", "vlm", "vlm_panorama"),
    )
    return ObjectObservation(
        label=label,
        world_xy=world_xy,
        confidence=min(1.0, confidence),
        source=source,
        observation_xy=observation_xy,
        aliases=aliases,
        confirmed=bool(confirmed_value),
        evidence=evidence,
    )


def _containing_room(
    pixel: Optional[Pixel],
    rooms: Sequence[_GeometryRecord],
) -> Optional[_GeometryRecord]:
    if pixel is None:
        return None
    x, y = pixel
    for room in rooms:
        if 0 <= y < room.mask.shape[0] and 0 <= x < room.mask.shape[1]:
            if bool(room.mask[y, x]):
                return room
    return None


def _nearest_room(
    pixel: Optional[Pixel],
    rooms: Sequence[_GeometryRecord],
    max_distance_px: float,
) -> Optional[_GeometryRecord]:
    if pixel is None or not rooms:
        return None
    distances = [
        (_distance_to_record(pixel, room), room)
        for room in rooms
    ]
    distance, room = min(distances, key=lambda item: item[0])
    return room if distance <= max_distance_px else None


def _robot_region_key(
    snapshot: BEVSnapshot,
    rooms: Sequence[_GeometryRecord],
    corridors: Sequence[_GeometryRecord],
) -> Optional[str]:
    if snapshot.robot_xy is None:
        return None
    pixel = snapshot.world_to_pixel(*snapshot.robot_xy)
    if pixel is None:
        return None
    x, y = pixel
    for record in list(rooms) + list(corridors):
        if 0 <= y < record.mask.shape[0] and 0 <= x < record.mask.shape[1]:
            if bool(record.mask[y, x]):
                return record.key
    candidates = [
        (_distance_to_record(pixel, record), record)
        for record in list(rooms) + list(corridors)
    ]
    if not candidates:
        return None
    distance, record = min(candidates, key=lambda item: item[0])
    return record.key if distance <= 2.0 else None


def _default_label(kind: NodeKind) -> str:
    return {
        NodeKind.ROOM: "unknown",
        NodeKind.CORRIDOR: "corridor",
        NodeKind.JUNCTION: "junction",
        NodeKind.PORTAL: "portal",
        NodeKind.OBJECT: "",
    }[kind]


def _region_geometry(
    snapshot: BEVSnapshot,
    mask: np.ndarray,
    epsilon_m: float,
) -> Dict[str, Any]:
    geometry = _mask_bbox_geometry(snapshot, mask)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    polygon_px: List[List[int]] = []
    polygon_world: List[List[float]] = []
    if contours:
        contour = max(contours, key=cv2.contourArea)
        epsilon = max(0.1, float(epsilon_m) / snapshot.resolution_m)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        for point in approx.reshape((-1, 2)).tolist():
            x, y = int(point[0]), int(point[1])
            polygon_px.append([x, y])
            world = snapshot.pixel_to_world(x, y)
            polygon_world.append([round(world[0], 6), round(world[1], 6)])
    geometry["polygon_px"] = polygon_px
    geometry["polygon_world"] = polygon_world
    return geometry


def _mask_bbox_geometry(snapshot: BEVSnapshot, mask: np.ndarray) -> Dict[str, Any]:
    bbox = _mask_bbox(mask)
    return {
        "bbox_px": [int(value) for value in bbox],
        "bbox_world": [
            round(float(snapshot.pixel_to_world(bbox[0], bbox[3])[0]), 6),
            round(float(snapshot.pixel_to_world(bbox[0], bbox[3])[1]), 6),
            round(float(snapshot.pixel_to_world(bbox[2], bbox[1])[0]), 6),
            round(float(snapshot.pixel_to_world(bbox[2], bbox[1])[1]), 6),
        ],
    }


def _mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0 or ys.size == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _peak_clearance_pixel(
    mask: np.ndarray,
    clearance_px: np.ndarray,
) -> Pixel:
    ys, xs = np.nonzero(mask)
    values = clearance_px[ys, xs]
    index = int(np.argmax(values))
    return int(xs[index]), int(ys[index])


def _point_cloud_aspect(coords: np.ndarray) -> float:
    if coords.shape[0] < 3:
        return 99.0
    centered = coords.astype(np.float64) - coords.mean(axis=0, keepdims=True)
    covariance = np.dot(centered.T, centered) / float(coords.shape[0])
    eigenvalues = np.linalg.eigvalsh(covariance)
    small = max(1e-9, float(eigenvalues[0]))
    large = max(small, float(eigenvalues[-1]))
    return math.sqrt(large / small)


def _mask_fraction(subset: np.ndarray, full: np.ndarray) -> float:
    count = float(np.count_nonzero(full))
    if count <= 0.0:
        return 0.0
    return float(np.count_nonzero(subset & full)) / count


def _mask_solidity(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    if hull_area <= 1e-9:
        return 0.0
    return max(0.0, min(1.0, area / hull_area))


def _thin_mask(mask: np.ndarray, max_iterations: int) -> np.ndarray:
    image = mask.astype(np.uint8, copy=True)
    if image.shape[0] < 3 or image.shape[1] < 3:
        return image.astype(bool)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        try:
            thinned = cv2.ximgproc.thinning(
                image * 255,
                thinningType=cv2.ximgproc.THINNING_ZHANGSUEN,
            )
            return thinned > 0
        except cv2.error:
            # Keep the pure NumPy fallback for OpenCV builds without the
            # contrib module or when an optimized implementation rejects input.
            pass
    for _ in range(max_iterations):
        removed_any = False
        for step in (0, 1):
            center = image[1:-1, 1:-1].astype(bool)
            p2 = image[:-2, 1:-1].astype(bool)
            p3 = image[:-2, 2:].astype(bool)
            p4 = image[1:-1, 2:].astype(bool)
            p5 = image[2:, 2:].astype(bool)
            p6 = image[2:, 1:-1].astype(bool)
            p7 = image[2:, :-2].astype(bool)
            p8 = image[1:-1, :-2].astype(bool)
            p9 = image[:-2, :-2].astype(bool)
            sequence = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            transitions = np.zeros(center.shape, dtype=np.uint8)
            for first, second in zip(sequence[:-1], sequence[1:]):
                transitions += ((~first) & second).astype(np.uint8)
            neighbors = (
                p2.astype(np.uint8)
                + p3.astype(np.uint8)
                + p4.astype(np.uint8)
                + p5.astype(np.uint8)
                + p6.astype(np.uint8)
                + p7.astype(np.uint8)
                + p8.astype(np.uint8)
                + p9.astype(np.uint8)
            )
            if step == 0:
                remove = (
                    center
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ~(p2 & p4 & p6)
                    & ~(p4 & p6 & p8)
                )
            else:
                remove = (
                    center
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ~(p2 & p4 & p8)
                    & ~(p2 & p6 & p8)
                )
            if np.any(remove):
                image[1:-1, 1:-1][remove] = 0
                removed_any = True
        if not removed_any:
            break
    image[0, :] = 0
    image[-1, :] = 0
    image[:, 0] = 0
    image[:, -1] = 0
    return image.astype(bool)


def _skeleton_neighbor_count(skeleton: np.ndarray) -> np.ndarray:
    result = np.zeros(skeleton.shape, dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros(skeleton.shape, dtype=np.uint8)
            source_y = slice(max(0, -dy), min(skeleton.shape[0], skeleton.shape[0] - dy))
            target_y = slice(max(0, dy), min(skeleton.shape[0], skeleton.shape[0] + dy))
            source_x = slice(max(0, -dx), min(skeleton.shape[1], skeleton.shape[1] - dx))
            target_x = slice(max(0, dx), min(skeleton.shape[1], skeleton.shape[1] + dx))
            shifted[target_y, target_x] = skeleton[source_y, source_x]
            result += shifted.astype(np.uint8)
    return result


def _cluster_mask(mask: np.ndarray, radius_px: float) -> np.ndarray:
    radius = max(1, int(round(radius_px)))
    kernel = _elliptical_kernel(radius)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _near_mask(mask: np.ndarray, radius_px: float) -> np.ndarray:
    return _cluster_mask(mask, max(1.0, radius_px))


def _dilate_bool(mask: np.ndarray, iterations: int) -> np.ndarray:
    kernel = np.ones((3, 3), dtype=np.uint8)
    return cv2.dilate(
        mask.astype(np.uint8),
        kernel,
        iterations=max(1, int(iterations)),
    ).astype(bool)


def _elliptical_kernel(radius_px: int) -> np.ndarray:
    diameter = max(3, int(radius_px) * 2 + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))


def _disk_around(shape: Tuple[int, int], center: Pixel, radius_px: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(mask, center, max(1, int(radius_px)), 1, thickness=-1)
    return mask.astype(bool)


def _longest_simple_path(component: np.ndarray) -> List[Pixel]:
    ys, xs = np.nonzero(component)
    points = set((int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist()))
    if not points:
        return []
    start = next(iter(points))

    def farthest(source: Pixel) -> Tuple[Pixel, Dict[Pixel, Pixel]]:
        distances: Dict[Pixel, float] = {source: 0.0}
        parents: Dict[Pixel, Pixel] = {source: source}
        queue = deque([source])
        best = source
        while queue:
            x, y = queue.popleft()
            current_distance = distances[(x, y)]
            if current_distance > distances[best]:
                best = (x, y)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = (x + dx, y + dy)
                    if neighbor not in points or neighbor in distances:
                        continue
                    distances[neighbor] = current_distance + math.hypot(dx, dy)
                    parents[neighbor] = (x, y)
                    queue.append(neighbor)
        return best, parents

    end, _ = farthest(start)
    other, parents = farthest(end)
    path = [other]
    while path[-1] != end:
        parent = parents.get(path[-1])
        if parent is None or parent == path[-1]:
            break
        path.append(parent)
    path.reverse()
    return path


def _polyline_length_m(path: Sequence[Pixel], resolution_m: float) -> float:
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(path[:-1], path[1:])
    ) * resolution_m


def _sample_polyline(path: Sequence[Pixel], step_px: int) -> List[Pixel]:
    if not path:
        return []
    if step_px <= 1:
        return list(path)
    sampled = [path[0]]
    since_last = 0.0
    for previous, current in zip(path[:-1], path[1:]):
        since_last += math.hypot(
            current[0] - previous[0],
            current[1] - previous[1],
        )
        if since_last >= step_px:
            sampled.append(current)
            since_last = 0.0
    if sampled[-1] != path[-1]:
        sampled.append(path[-1])
    return sampled


def _skeleton_tangent_world(
    snapshot: BEVSnapshot,
    skeleton: np.ndarray,
    anchor: Pixel,
    radius_px: int,
) -> float:
    local = skeleton & _disk_around(skeleton.shape, anchor, radius_px)
    ys, xs = np.nonzero(local)
    if xs.size < 2:
        return 0.0
    coords = np.column_stack((xs, -ys)).astype(np.float64)
    centered = coords - coords.mean(axis=0, keepdims=True)
    covariance = np.dot(centered.T, centered) / float(coords.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    return math.atan2(float(direction[1]), float(direction[0]))


def _distance_to_record(pixel: Pixel, record: _GeometryRecord) -> float:
    return _closest_record_point(pixel, record)[0]


def _closest_record_point(
    pixel: Pixel,
    record: _GeometryRecord,
) -> Tuple[float, Pixel]:
    ys, xs = np.nonzero(record.mask)
    if xs.size == 0:
        return float("inf"), record.anchor_px
    dx = xs.astype(np.float64) - float(pixel[0])
    dy = ys.astype(np.float64) - float(pixel[1])
    squared = dx * dx + dy * dy
    index = int(np.argmin(squared))
    closest = (int(xs[index]), int(ys[index]))
    return math.sqrt(float(squared[index])), closest


def configure_for_meters(
    config: Optional[TopologyConfig] = None,
    **overrides: Any
) -> TopologyConfig:
    """Return a config copy with explicit caller overrides."""
    values = dict(vars(config or TopologyConfig()))
    values.update(overrides)
    return TopologyConfig(**values)
