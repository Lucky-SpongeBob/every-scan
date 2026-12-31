"""Diagnostic rendering and compact summaries for semantic topology memory."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .schema import (
    BEVSnapshot,
    EdgeKind,
    NodeKind,
    NodeStatus,
    SemanticTopology,
    TopologyNode,
)


_BACKGROUND_UNKNOWN = (248, 248, 245)
_BACKGROUND_WALKABLE = (224, 230, 234)
_BACKGROUND_BLOCKED = (48, 53, 60)
_ROOM_COLORS = (
    (64, 194, 242),
    (110, 194, 110),
    (64, 174, 238),
    (118, 206, 196),
    (162, 222, 72),
)
_CORRIDOR_COLOR = (220, 170, 20)
_JUNCTION_COLOR = (54, 126, 230)
_PORTAL_COLOR = (188, 74, 185)
_OBJECT_COLOR = (94, 174, 48)
_EDGE_COLOR = (88, 104, 116)
_CANDIDATE_COLOR = (126, 132, 138)
_FALLBACK_COLOR = (0, 132, 255)
_CURRENT_COLOR = (218, 163, 0)
_TEXT_COLOR = (244, 246, 248)
_TEXT_BACKGROUND = (31, 35, 40)
_MARKER_OUTLINE = (25, 29, 34)


def render_topology_overlay(
    snapshot: BEVSnapshot,
    topology: SemanticTopology,
    *,
    minimum_width: int = 768,
    fallback_plan: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Render a readable geometry-plus-topology diagnostic image.

    Geometry is enlarged first and every marker, edge and label is then
    rasterized directly at the output resolution.  Scaling a finished
    low-resolution diagnostic made labels huge and visually blurry, so the
    small topology canvas is no longer upscaled after drawing.
    """
    source_height, source_width = snapshot.height, snapshot.width
    output_width = max(
        int(source_width),
        int(minimum_width) if minimum_width else int(source_width),
    )
    scale = float(output_width) / float(max(1, source_width))
    output_height = max(1, int(round(float(source_height) * scale)))
    scale_y = float(output_height) / float(max(1, source_height))

    source = np.empty((source_height, source_width, 3), dtype=np.uint8)
    source[:, :] = _BACKGROUND_UNKNOWN
    source[snapshot.walkable] = _BACKGROUND_WALKABLE
    source[snapshot.blocked] = _BACKGROUND_BLOCKED
    canvas = cv2.resize(
        source,
        (output_width, output_height),
        interpolation=cv2.INTER_NEAREST,
    )

    def project(pixel: Tuple[int, int]) -> Tuple[int, int]:
        return (
            int(round((float(pixel[0]) + 0.5) * scale - 0.5)),
            int(round((float(pixel[1]) + 0.5) * scale_y - 0.5)),
        )

    def node_pixel(
        node: TopologyNode,
    ) -> Optional[Tuple[int, int]]:
        pixel = snapshot.world_to_pixel(*node.anchor_xy)
        return project(pixel) if pixel is not None else None

    groups = _group_nodes_by_id(topology)
    current_id = str(
        topology.diagnostics.get("current_region_id") or ""
    )

    # Room regions use a quiet fill and a crisp border.  Stale/candidate
    # regions remain visible but recede so active topology stays readable.
    for node in sorted(topology.nodes.values(), key=lambda item: item.id):
        if node.kind != NodeKind.ROOM:
            continue
        polygon = _node_geometry_pixels(snapshot, node, "polygon")
        if len(polygon) < 3:
            continue
        room_index = groups.get(node.id, 1) - 1
        color = _ROOM_COLORS[room_index % len(_ROOM_COLORS)]
        points = np.asarray(
            [project(point) for point in polygon],
            dtype=np.int32,
        )
        active = node.status == NodeStatus.ACTIVE
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [points], color)
        alpha = 0.22 if active else 0.09
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0)
        cv2.polylines(
            canvas,
            [points],
            True,
            color,
            2 if active else 1,
            cv2.LINE_AA,
        )

    # Draw active memory transitions at their final resolution.  Candidate
    # transitions are dashed so inferred links do not look stronger than
    # directly observed PORTAL/corridor connections.
    for edge in topology.active_edges():
        if edge.kind == EdgeKind.CONTAINS:
            continue
        source = topology.nodes.get(edge.source_id)
        target = topology.nodes.get(edge.target_id)
        if source is None or target is None:
            continue
        source_pixel = node_pixel(source)
        target_pixel = node_pixel(target)
        if source_pixel is None or target_pixel is None:
            continue
        if edge.kind == EdgeKind.CANDIDATE_TRANSITION:
            _draw_dashed_line(
                canvas,
                source_pixel,
                target_pixel,
                _CANDIDATE_COLOR,
                2,
                dash=10,
                gap=7,
            )
        else:
            cv2.line(
                canvas,
                source_pixel,
                target_pixel,
                _MARKER_OUTLINE,
                5,
                cv2.LINE_AA,
            )
            cv2.line(
                canvas,
                source_pixel,
                target_pixel,
                _EDGE_COLOR,
                2,
                cv2.LINE_AA,
            )

    # Corridors form the dominant geometric structure.  Non-active nodes get
    # only a faint outline and never steal space from active labels.
    for node in sorted(topology.nodes.values(), key=lambda item: item.id):
        if node.kind == NodeKind.CORRIDOR:
            _draw_corridor(
                canvas,
                snapshot,
                node,
                project,
                active=node.status == NodeStatus.ACTIVE,
            )

    active_nodes = []
    inactive_nodes = []
    for node in topology.nodes.values():
        if node.kind == NodeKind.CORRIDOR:
            continue
        if node.status == NodeStatus.ACTIVE:
            active_nodes.append(node)
        else:
            inactive_nodes.append(node)

    for node in sorted(inactive_nodes, key=lambda item: item.id):
        pixel = node_pixel(node)
        if pixel is None:
            continue
        cv2.circle(
            canvas,
            pixel,
            3,
            _CANDIDATE_COLOR,
            1,
            cv2.LINE_AA,
        )

    labels: List[Dict[str, Any]] = []
    marker_points: List[Tuple[int, int, int]] = []
    corridor_labels = _top_active_corridors(topology, limit=6)
    for node in sorted(
        active_nodes,
        key=lambda item: (
            0 if item.id == current_id else 1,
            item.kind.value,
            item.id,
        ),
    ):
        pixel = node_pixel(node)
        if pixel is None:
            continue
        room_index = groups.get(node.id, 1)
        color = _node_color(node, room_index)
        is_current = node.id == current_id
        radius = _draw_node_marker(
            canvas,
            node,
            pixel,
            color,
            is_current=is_current,
        )
        marker_points.append((pixel[0], pixel[1], radius + 3))
        labels.append(
            {
                "pixel": pixel,
                "text": _node_label(node),
                "color": color,
                "priority": _label_priority(node, is_current),
            }
        )

    # Corridor labels are sparse: only the current corridor and a few
    # highest-priority active corridors receive IDs.  Markers remain visible
    # for every corridor, so labels cannot bury the road geometry.
    for node in corridor_labels:
        pixel = node_pixel(node)
        if pixel is None:
            continue
        is_current = node.id == current_id
        cv2.circle(
            canvas,
            pixel,
            5,
            _CORRIDOR_COLOR,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            pixel,
            6,
            _MARKER_OUTLINE,
            1,
            cv2.LINE_AA,
        )
        if is_current:
            cv2.circle(
                canvas,
                pixel,
                12,
                _CURRENT_COLOR,
                3,
                cv2.LINE_AA,
            )
        marker_points.append((pixel[0], pixel[1], 8))
        labels.append(
            {
                "pixel": pixel,
                "text": _node_label(node),
                "color": _CORRIDOR_COLOR,
                "priority": 8 if is_current else 2,
            }
        )

    # Draw every active corridor marker even when its label is intentionally
    # suppressed.  Their anchor dots show the simplified graph without text.
    labeled_corridor_ids = {node.id for node in corridor_labels}
    for node in sorted(topology.nodes.values(), key=lambda item: item.id):
        if (
            node.kind != NodeKind.CORRIDOR
            or node.status != NodeStatus.ACTIVE
            or node.id in labeled_corridor_ids
        ):
            continue
        pixel = node_pixel(node)
        if pixel is None:
            continue
        cv2.circle(
            canvas,
            pixel,
            3,
            _CORRIDOR_COLOR,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            pixel,
            4,
            _MARKER_OUTLINE,
            1,
            cv2.LINE_AA,
        )
        marker_points.append((pixel[0], pixel[1], 6))

    if isinstance(fallback_plan, dict):
        selected = fallback_plan.get("selected")
        selected_id = (
            str(selected.get("id", ""))
            if isinstance(selected, dict)
            else ""
        )
        for candidate in fallback_plan.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            try:
                pixel = snapshot.world_to_pixel(
                    float(candidate["world_x"]),
                    float(candidate["world_y"]),
                )
            except (KeyError, TypeError, ValueError):
                pixel = None
            if pixel is None:
                continue
            pixel = project(pixel)
            candidate_id = str(candidate.get("id", "F"))
            is_selected = candidate_id == selected_id
            radius = 8 if is_selected else 4
            if is_selected:
                cv2.circle(
                    canvas,
                    pixel,
                    radius + 5,
                    _MARKER_OUTLINE,
                    4,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    canvas,
                    pixel,
                    radius + 3,
                    (250, 244, 235),
                    2,
                    cv2.LINE_AA,
                )
            cv2.circle(
                canvas,
                pixel,
                radius,
                _FALLBACK_COLOR,
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(
                canvas,
                pixel,
                radius + 1,
                _MARKER_OUTLINE,
                1,
                cv2.LINE_AA,
            )
            marker_points.append(
                (pixel[0], pixel[1], radius + 3)
            )
            labels.append(
                {
                    "pixel": pixel,
                    "text": candidate_id,
                    "color": _FALLBACK_COLOR,
                    "priority": 9 if is_selected else 3,
                }
            )

    _draw_labels_without_overlap(
        canvas,
        labels,
        marker_points,
    )
    return canvas


def summarize_topology(
    topology: SemanticTopology,
    *,
    compact: bool = True,
) -> Dict[str, Any]:
    """Return a bounded, VLM-friendly text summary of active topology."""
    nodes = topology.active_nodes()
    edges = topology.active_edges()
    by_room: Dict[str, List[str]] = {}
    for edge in edges:
        if (
            edge.kind != EdgeKind.CONTAINS
            or edge.target_id not in topology.nodes
            or edge.source_id not in topology.nodes
        ):
            continue
        room = topology.nodes[edge.target_id]
        obj = topology.nodes[edge.source_id]
        if room.kind == NodeKind.ROOM and obj.kind == NodeKind.OBJECT:
            by_room.setdefault(room.id, []).append(obj.label)
    rooms = []
    for node in nodes:
        if node.kind != NodeKind.ROOM:
            continue
        room: Dict[str, Any] = {
            "id": node.id,
            "label": node.label,
            "state": node.exploration_state.value,
            "anchor_xy": [
                round(float(node.anchor_xy[0]), 3),
                round(float(node.anchor_xy[1]), 3),
            ],
            "objects": sorted(set(by_room.get(node.id, []))),
        }
        if not compact:
            room["unknown_nearby_ratio"] = round(
                float(node.geometry.get("unknown_nearby_ratio", 0.0)),
                3,
            )
            room["visit_count"] = int(node.visit_count)
        rooms.append(room)
    corridors = [
        {
            "id": node.id,
            "length_m": round(float(node.geometry.get("length_m", 0.0)), 3),
            "anchor_xy": [
                round(float(node.anchor_xy[0]), 3),
                round(float(node.anchor_xy[1]), 3),
            ],
        }
        for node in nodes
        if node.kind == NodeKind.CORRIDOR
    ]
    portals = [
        {
            "id": node.id,
            "state": node.geometry.get("access_state", "unknown"),
            "width_m": round(float(node.geometry.get("width_m", 0.0)), 3),
            "anchor_xy": [
                round(float(node.anchor_xy[0]), 3),
                round(float(node.anchor_xy[1]), 3),
            ],
        }
        for node in nodes
        if node.kind == NodeKind.PORTAL
    ]
    objects = [
        {
            "id": node.id,
            "label": node.label,
            "confidence": round(float(node.confidence), 3),
            "room_id": node.geometry.get("room_id"),
        }
        for node in nodes
        if node.kind == NodeKind.OBJECT
    ]
    return {
        "revision": int(topology.revision),
        "map_epoch": int(topology.map_epoch),
        "current_region_id": topology.diagnostics.get("current_region_id"),
        "rooms": rooms,
        "corridors": corridors,
        "portals": portals,
        "objects": objects,
    }


def _group_nodes_by_id(
    topology: SemanticTopology,
) -> Dict[str, int]:
    groups: Dict[str, int] = {}
    counters: Dict[str, int] = {}
    for node in sorted(topology.nodes.values(), key=lambda item: item.id):
        kind = node.kind.value
        counters[kind] = int(counters.get(kind, 0)) + 1
        groups[node.id] = int(counters[kind])
    return groups


def _node_color(
    node: TopologyNode,
    room_index: int,
) -> Tuple[int, int, int]:
    if node.kind == NodeKind.ROOM:
        return _ROOM_COLORS[
            max(0, int(room_index) - 1) % len(_ROOM_COLORS)
        ]
    if node.kind == NodeKind.CORRIDOR:
        return _CORRIDOR_COLOR
    if node.kind == NodeKind.JUNCTION:
        return _JUNCTION_COLOR
    if node.kind == NodeKind.PORTAL:
        access = str(node.geometry.get("access_state", "unknown"))
        if access == "blocked":
            return (54, 63, 204)
        if access == "unknown":
            return (146, 151, 157)
        return _PORTAL_COLOR
    if node.kind == NodeKind.OBJECT:
        return _OBJECT_COLOR
    return _CANDIDATE_COLOR


def _node_label(node: TopologyNode) -> str:
    prefix = {
        NodeKind.ROOM: "R",
        NodeKind.CORRIDOR: "C",
        NodeKind.JUNCTION: "J",
        NodeKind.PORTAL: "D",
        NodeKind.OBJECT: "O",
    }.get(node.kind, "N")
    return "%s%s" % (prefix, node.id.rsplit("-", 1)[-1])


def _label_priority(
    node: TopologyNode,
    is_current: bool,
) -> int:
    if is_current:
        return 10
    return {
        NodeKind.ROOM: 7,
        NodeKind.OBJECT: 6,
        NodeKind.PORTAL: 5,
        NodeKind.JUNCTION: 4,
        NodeKind.CORRIDOR: 2,
    }.get(node.kind, 1)


def _top_active_corridors(
    topology: SemanticTopology,
    *,
    limit: int,
) -> List[TopologyNode]:
    active = [
        node
        for node in topology.nodes.values()
        if (
            node.kind == NodeKind.CORRIDOR
            and node.status == NodeStatus.ACTIVE
        )
    ]
    current_id = str(
        topology.diagnostics.get("current_region_id") or ""
    )
    active.sort(
        key=lambda node: (
            0 if node.id == current_id else 1,
            -float(node.geometry.get("length_m", 0.0)),
            node.id,
        )
    )
    return active[:max(0, int(limit))]


def _draw_node_marker(
    canvas: np.ndarray,
    node: TopologyNode,
    pixel: Tuple[int, int],
    color: Tuple[int, int, int],
    *,
    is_current: bool,
) -> int:
    if node.kind == NodeKind.JUNCTION:
        radius = 8
        points = np.asarray(
            [
                (pixel[0], pixel[1] - radius),
                (pixel[0] + radius, pixel[1]),
                (pixel[0], pixel[1] + radius),
                (pixel[0] - radius, pixel[1]),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(
            canvas,
            [points],
            color,
            cv2.LINE_AA,
        )
        cv2.polylines(
            canvas,
            [points],
            True,
            _MARKER_OUTLINE,
            2,
            cv2.LINE_AA,
        )
        marker_radius = radius
    elif node.kind == NodeKind.PORTAL:
        orientation = float(
            node.geometry.get("orientation_rad", 0.0)
        )
        dx = int(round(11.0 * np.cos(orientation)))
        dy = int(round(-11.0 * np.sin(orientation)))
        start = (pixel[0] - dx, pixel[1] - dy)
        end = (pixel[0] + dx, pixel[1] + dy)
        cv2.line(
            canvas,
            start,
            end,
            _MARKER_OUTLINE,
            6,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            start,
            end,
            color,
            3,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            pixel,
            4,
            color,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            pixel,
            5,
            _MARKER_OUTLINE,
            1,
            cv2.LINE_AA,
        )
        marker_radius = 11
    elif node.kind == NodeKind.OBJECT:
        radius = 8
        cv2.rectangle(
            canvas,
            (pixel[0] - radius, pixel[1] - radius),
            (pixel[0] + radius, pixel[1] + radius),
            color,
            -1,
        )
        cv2.rectangle(
            canvas,
            (pixel[0] - radius, pixel[1] - radius),
            (pixel[0] + radius, pixel[1] + radius),
            _MARKER_OUTLINE,
            2,
        )
        marker_radius = radius
    else:
        radius = 9 if node.kind == NodeKind.ROOM else 6
        cv2.circle(
            canvas,
            pixel,
            radius,
            color,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            pixel,
            radius + 1,
            _MARKER_OUTLINE,
            2,
            cv2.LINE_AA,
        )
        marker_radius = radius

    if is_current:
        cv2.circle(
            canvas,
            pixel,
            marker_radius + 6,
            _MARKER_OUTLINE,
            5,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            pixel,
            marker_radius + 4,
            _CURRENT_COLOR,
            3,
            cv2.LINE_AA,
        )
    return marker_radius


def _draw_corridor(
    canvas: np.ndarray,
    snapshot: BEVSnapshot,
    node: TopologyNode,
    project,
    *,
    active: bool,
) -> None:
    points = _node_geometry_pixels(snapshot, node, "points")
    if len(points) < 2:
        pixel = snapshot.world_to_pixel(*node.anchor_xy)
        if pixel is not None:
            points = [pixel, pixel]
    if len(points) < 2:
        return
    projected = [project(point) for point in points]
    polyline = np.asarray(projected, dtype=np.int32)
    if len(polyline) >= 3:
        polyline = cv2.approxPolyDP(
            polyline,
            epsilon=2.0,
            closed=False,
        )
    if active:
        cv2.polylines(
            canvas,
            [polyline],
            False,
            _MARKER_OUTLINE,
            7,
            cv2.LINE_AA,
        )
        cv2.polylines(
            canvas,
            [polyline],
            False,
            _CORRIDOR_COLOR,
            3,
            cv2.LINE_AA,
        )
    else:
        cv2.polylines(
            canvas,
            [polyline],
            False,
            _CANDIDATE_COLOR,
            1,
            cv2.LINE_AA,
        )


def _draw_dashed_line(
    canvas: np.ndarray,
    start: Tuple[int, int],
    end: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int,
    *,
    dash: int,
    gap: int,
) -> None:
    x0, y0 = float(start[0]), float(start[1])
    x1, y1 = float(end[0]), float(end[1])
    distance = float(np.hypot(x1 - x0, y1 - y0))
    if distance <= 1e-6:
        return
    ux = (x1 - x0) / distance
    uy = (y1 - y0) / distance
    position = 0.0
    step = max(2.0, float(dash + gap))
    while position < distance:
        segment_end = min(distance, position + float(dash))
        first = (
            int(round(x0 + ux * position)),
            int(round(y0 + uy * position)),
        )
        second = (
            int(round(x0 + ux * segment_end)),
            int(round(y0 + uy * segment_end)),
        )
        cv2.line(
            canvas,
            first,
            second,
            color,
            thickness,
            cv2.LINE_AA,
        )
        position += step


def _draw_labels_without_overlap(
    canvas: np.ndarray,
    labels: List[Dict[str, Any]],
    marker_points: List[Tuple[int, int, int]],
) -> List[Tuple[int, int, int, int]]:
    if not labels:
        return []
    height, width = canvas.shape[:2]
    occupied: List[Tuple[int, int, int, int]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.43
    thickness = 1
    padding_x = 5
    padding_y = 3
    for item in sorted(
        labels,
        key=lambda value: (
            -int(value.get("priority", 0)),
            int(value["pixel"][1]),
            int(value["pixel"][0]),
        ),
    ):
        text = str(item.get("text", ""))
        if not text:
            continue
        pixel = (
            int(item["pixel"][0]),
            int(item["pixel"][1]),
        )
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness,
        )
        box_width = text_width + padding_x * 2
        box_height = text_height + baseline + padding_y * 2
        offsets = (
            (12, -box_height - 8),
            (12, 8),
            (-box_width - 12, -box_height - 8),
            (-box_width - 12, 8),
            (-box_width // 2, -box_height - 13),
            (-box_width // 2, 13),
        )
        selected = None
        for offset_x, offset_y in offsets:
            x0 = max(
                2,
                min(width - box_width - 2, pixel[0] + offset_x),
            )
            y0 = max(
                2,
                min(height - box_height - 2, pixel[1] + offset_y),
            )
            rectangle = (
                x0,
                y0,
                x0 + box_width,
                y0 + box_height,
            )
            if any(
                _rectangles_intersect(rectangle, existing)
                for existing in occupied
            ):
                continue
            if _label_hits_other_marker(
                rectangle,
                pixel,
                marker_points,
            ):
                continue
            selected = rectangle
            break
        if selected is None:
            continue
        x0, y0, x1, y1 = selected
        occupied.append(selected)
        cv2.rectangle(
            canvas,
            (x0, y0),
            (x1, y1),
            _TEXT_BACKGROUND,
            -1,
        )
        cv2.rectangle(
            canvas,
            (x0, y0),
            (x1, y1),
            tuple(int(value) for value in item.get("color", _TEXT_COLOR)),
            1,
        )
        cv2.putText(
            canvas,
            text,
            (x0 + padding_x, y0 + padding_y + text_height),
            font,
            font_scale,
            _TEXT_COLOR,
            thickness,
            cv2.LINE_AA,
        )
    return occupied


def _rectangles_intersect(
    left: Tuple[int, int, int, int],
    right: Tuple[int, int, int, int],
) -> bool:
    return not (
        left[2] <= right[0]
        or right[2] <= left[0]
        or left[3] <= right[1]
        or right[3] <= left[1]
    )


def _label_hits_other_marker(
    rectangle: Tuple[int, int, int, int],
    own_pixel: Tuple[int, int],
    marker_points: List[Tuple[int, int, int]],
) -> bool:
    x0, y0, x1, y1 = rectangle
    for marker_x, marker_y, radius in marker_points:
        if (marker_x, marker_y) == own_pixel:
            continue
        nearest_x = min(max(marker_x, x0), x1)
        nearest_y = min(max(marker_y, y0), y1)
        if (
            (nearest_x - marker_x) ** 2
            + (nearest_y - marker_y) ** 2
            <= (radius + 2) ** 2
        ):
            return True
    return False


def _node_geometry_pixels(
    snapshot: BEVSnapshot,
    node: TopologyNode,
    key: str,
) -> List[Tuple[int, int]]:
    raw = node.geometry.get("%s_world" % key)
    if isinstance(raw, list) and raw:
        result = []
        for point in raw:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                pixel = snapshot.world_to_pixel(point[0], point[1])
            except (TypeError, ValueError):
                pixel = None
            if pixel is not None:
                result.append(pixel)
        if result:
            return result
    raw = node.geometry.get("%s_px" % key)
    if not isinstance(raw, list):
        return []
    result = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x, y = int(point[0]), int(point[1])
        except (TypeError, ValueError):
            continue
        if 0 <= x < snapshot.width and 0 <= y < snapshot.height:
            result.append((x, y))
    return result
