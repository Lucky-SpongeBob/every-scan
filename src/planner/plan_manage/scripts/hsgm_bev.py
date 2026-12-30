"""Geometric global BEV and exploration-frontier rendering for the VLM."""

from collections import deque
import math
import os

import cv2
import numpy as np


HSGM_BACKGROUND_BGR = (247, 247, 245)
HSGM_UNKNOWN_BGR = (236, 236, 232)
HSGM_WALKABLE_BGR = (194, 198, 202)
HSGM_OBSTACLE_BGR = (26, 26, 30)
HSGM_GRID_BGR = (208, 208, 204)
HSGM_CANDIDATE_BGR = (255, 225, 30)
HSGM_ROBOT_BGR = (255, 120, 0)
HSGM_TARGET_BGR = (0, 220, 255)
HSGM_DETECTED_TARGET_BGR = (45, 65, 235)
HSGM_OBSERVATION_BGR = (55, 220, 65)
HSGM_HISTORY_OLD_BGR = (184, 130, 214)
HSGM_HISTORY_NEW_BGR = (186, 54, 230)
HSGM_PANORAMA_ROAD_BGR = (70, 215, 95)
HSGM_PANORAMA_ROAD_BORDER_BGR = (35, 145, 55)
HSGM_CANDIDATE_RADIUS = 6
HSGM_CANDIDATE_OUTLINE_RADIUS = 7
HSGM_CANDIDATE_OUTLINE_THICKNESS = 2
HSGM_CANDIDATE_LABEL_SCALE = 0.28
GEOMETRIC_FRONTIER_BGR = (0, 135, 255)
GEOMETRIC_FRONTIER_OUTLINE_BGR = (22, 24, 30)
GEOMETRIC_FRONTIER_RADIUS = 7
GEOMETRIC_FRONTIER_OUTLINE_THICKNESS = 2
HSGM_EXCLUDED_SEMANTIC_LABELS = frozenset({"person"})
HSGM_CJK_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
)


def hsgm_layout(output_size):
    output_size = max(512, int(output_size))
    side_margin = int(round(output_size * 0.11))
    top_margin = int(round(output_size * 0.052))
    map_size = output_size - 2 * side_margin
    map_left = side_margin
    map_top = top_margin
    legend_top = map_top + map_size + int(round(output_size * 0.014))
    return {
        "canvas_size": output_size,
        "map_rect": [map_left, map_top, map_size, map_size],
        "legend_top": legend_top,
    }


def extract_global_bev_masks(global_image):
    """Extract walkable, blocked and unknown masks from a raw global BEV."""
    if global_image.ndim == 2:
        image = cv2.cvtColor(global_image, cv2.COLOR_GRAY2BGR)
    else:
        image = global_image[:, :, :3]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    bgr = image.astype(np.int16)

    walkable = (
        (hue >= 52)
        & (hue <= 84)
        & (saturation >= 35)
        & (value >= 70)
        & (bgr[:, :, 1] > bgr[:, :, 0] + 8)
        & (bgr[:, :, 1] > bgr[:, :, 2] + 8)
    )
    obstacle = (
        ((hue <= 8) | (hue >= 172))
        & (saturation >= 70)
        & (value >= 32)
    ) | (
        (bgr[:, :, 2] > bgr[:, :, 1] + 22)
        & (bgr[:, :, 2] > bgr[:, :, 0] + 22)
    )
    boundary = (
        (hue >= 15)
        & (hue <= 40)
        & (saturation >= 105)
        & (value >= 125)
    )
    blocked = obstacle | boundary
    walkable &= ~blocked
    unknown = ~(walkable | blocked)
    return walkable, blocked, unknown


def world_to_hsgm_pixel(world_x, world_y, layout):
    map_left, map_top, map_size, _ = layout["map_rect"]
    center_x = float(layout["center_x"])
    center_y = float(layout["center_y"])
    view_range = float(layout["view_range_m"])
    if view_range <= 1e-6:
        return None
    norm_x = 0.5 + (float(world_x) - center_x) / view_range
    norm_y = 0.5 - (float(world_y) - center_y) / view_range
    u = map_left + norm_x * (map_size - 1)
    v = map_top + norm_y * (map_size - 1)
    return u, v


def hsgm_pixel_to_world(pixel_u, pixel_v, layout):
    map_left, map_top, map_size, _ = layout["map_rect"]
    norm_x = (float(pixel_u) - map_left) / max(1.0, map_size - 1)
    norm_y = (float(pixel_v) - map_top) / max(1.0, map_size - 1)
    if not (0.0 <= norm_x <= 1.0 and 0.0 <= norm_y <= 1.0):
        return None
    view_range = float(layout["view_range_m"])
    world_x = float(layout["center_x"]) + (norm_x - 0.5) * view_range
    world_y = float(layout["center_y"]) + (0.5 - norm_y) * view_range
    return world_x, world_y


def render_hsgm_base(
    global_image,
    global_meta,
    output_size=768,
    title_text="GEOMETRIC GLOBAL BEV",
):
    if global_image is None or global_meta is None:
        return None, None, None
    layout = hsgm_layout(output_size)
    layout.update(
        {
            "center_x": float(global_meta["center_x"]),
            "center_y": float(global_meta["center_y"]),
            "view_range_m": float(global_meta["view_range_m"]),
            "robot_x": float(global_meta.get("robot_x", 0.0)),
            "robot_y": float(global_meta.get("robot_y", 0.0)),
            "robot_yaw": float(global_meta.get("robot_yaw", 0.0)),
            "robot_z": float(global_meta.get("robot_z", 0.0)),
            "source_size": int(global_meta.get("size", global_image.shape[0])),
        }
    )
    canvas_size = layout["canvas_size"]
    map_left, map_top, map_size, _ = layout["map_rect"]
    walkable_src, blocked_src, unknown_src = extract_global_bev_masks(
        global_image
    )
    interpolation = cv2.INTER_NEAREST
    walkable = cv2.resize(
        walkable_src.astype(np.uint8) * 255,
        (map_size, map_size),
        interpolation=interpolation,
    )
    walkable = cv2.morphologyEx(
        walkable,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8),
    )
    blocked = cv2.resize(
        blocked_src.astype(np.uint8) * 255,
        (map_size, map_size),
        interpolation=interpolation,
    )
    unknown = cv2.resize(
        unknown_src.astype(np.uint8) * 255,
        (map_size, map_size),
        interpolation=interpolation,
    )
    walkable[blocked > 0] = 0
    unknown[walkable > 0] = 0
    unknown[blocked > 0] = 0

    canvas = np.full(
        (canvas_size, canvas_size, 3),
        HSGM_BACKGROUND_BGR,
        dtype=np.uint8,
    )
    roi = canvas[map_top:map_top + map_size, map_left:map_left + map_size]
    roi[:] = HSGM_UNKNOWN_BGR
    hatch = roi.copy()
    for offset in range(-map_size, map_size * 2, 22):
        cv2.line(
            hatch,
            (offset, map_size - 1),
            (offset + map_size - 1, 0),
            (224, 224, 220),
            1,
            cv2.LINE_AA,
        )
    unknown_mask = unknown > 0
    roi[unknown_mask] = hatch[unknown_mask]
    roi[walkable > 0] = HSGM_WALKABLE_BGR
    roi[blocked > 0] = HSGM_OBSTACLE_BGR

    grid = roi.copy()
    for fraction in (0.25, 0.5, 0.75):
        position = int(round(fraction * (map_size - 1)))
        cv2.line(
            grid,
            (position, 0),
            (position, map_size - 1),
            HSGM_GRID_BGR,
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            grid,
            (0, position),
            (map_size - 1, position),
            HSGM_GRID_BGR,
            1,
            cv2.LINE_AA,
        )
    roi = cv2.addWeighted(roi, 0.88, grid, 0.12, 0.0)
    canvas[map_top:map_top + map_size, map_left:map_left + map_size] = roi
    cv2.rectangle(
        canvas,
        (map_left, map_top),
        (map_left + map_size - 1, map_top + map_size - 1),
        (45, 45, 48),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        title_text,
        (map_left, max(24, map_top - 14)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (25, 25, 28),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "LIGHT GRAY: WALKABLE   BLACK: OBSTACLE   WHITE HATCH: UNKNOWN",
        (map_left, max(42, map_top - 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (65, 65, 68),
        1,
        cv2.LINE_AA,
    )
    masks = {
        "walkable": walkable,
        "obstacle": blocked,
        "unknown": unknown,
    }
    return canvas, layout, masks


def _semantic_world_xyz(item):
    value = item.get("world_xyz")
    if value is None:
        value = item.get("target_xyz")
    if value is None or len(value) < 2:
        return None
    z = float(value[2]) if len(value) > 2 else 0.0
    return float(value[0]), float(value[1]), z


def filter_hsgm_semantic_objects(semantic_objects):
    """Filter objects used only as internal geometric-safety clearance hints."""
    filtered = []
    for item in semantic_objects or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip().casefold()
        if label in HSGM_EXCLUDED_SEMANTIC_LABELS:
            continue
        filtered.append(item)
    return filtered


def _relative_position(world_xyz, layout):
    dx = float(world_xyz[0]) - float(layout["robot_x"])
    dy = float(world_xyz[1]) - float(layout["robot_y"])
    yaw = float(layout["robot_yaw"])
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    forward = dx * cosine + dy * sine
    left = -dx * sine + dy * cosine
    return forward, left, math.hypot(forward, left)


def build_hsgm_candidates(
    masks,
    layout,
    semantic_objects=None,
    min_range_m=1.2,
    max_range_m=4.5,
    max_candidates=12,
    semantic_clearance_m=0.5,
    candidate_spacing_m=0.85,
    *,
    unknown_frontier_only=False,
    frontier_proximity_m=1.5,
    candidate_source="geometric_global_bev",
):
    if masks is None or layout is None:
        return []
    semantic_objects = filter_hsgm_semantic_objects(semantic_objects)
    map_left, map_top, map_size, _ = layout["map_rect"]
    raw_walkable = masks["walkable"] > 0
    if not np.any(raw_walkable):
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_walkable.astype(np.uint8),
        8,
    )
    if count <= 1:
        return []
    robot_u, robot_v = world_to_hsgm_pixel(
        layout["robot_x"],
        layout["robot_y"],
        layout,
    )
    robot_x = int(round(robot_u - map_left))
    robot_y = int(round(robot_v - map_top))
    robot_x = max(0, min(map_size - 1, robot_x))
    robot_y = max(0, min(map_size - 1, robot_y))
    robot_label = int(labels[robot_y, robot_x])
    if robot_label <= 0:
        nearby = labels[
            max(0, robot_y - 8):min(map_size, robot_y + 9),
            max(0, robot_x - 8):min(map_size, robot_x + 9),
        ]
        nearby_values = nearby[nearby > 0]
        if nearby_values.size:
            robot_label = int(np.bincount(nearby_values).argmax())
        else:
            robot_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    reachable = (labels == robot_label).astype(np.uint8) * 255
    clearance = cv2.distanceTransform(reachable, cv2.DIST_L2, 5)
    pixels_per_m = float(map_size - 1) / max(
        float(layout["view_range_m"]),
        1e-6,
    )
    min_clearance_px = max(2.0, 0.28 * pixels_per_m)
    frontier_distance = None
    frontier_limit_m = max(0.0, float(frontier_proximity_m))
    if unknown_frontier_only:
        unknown = masks.get("unknown")
        if (
            not isinstance(unknown, np.ndarray)
            or unknown.shape != raw_walkable.shape
        ):
            return []
        unknown_mask = unknown > 0
        if not np.any(unknown_mask):
            return []
        # A ray casting/map-update frontier is the boundary between confirmed
        # robot-reachable free space and never-observed (unknown) cells.  The
        # distance transform keeps candidates on known, safe road cells while
        # preferring the inward frontier of an unexplored opening.
        frontier_contact = (
            (reachable > 0)
            & (
                cv2.dilate(
                    unknown_mask.astype(np.uint8),
                    np.ones((3, 3), np.uint8),
                )
                > 0
            )
        )
        if not np.any(frontier_contact):
            return []
        frontier_distance = cv2.distanceTransform(
            (~frontier_contact).astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
    ys, xs = np.nonzero(
        (reachable > 0) & (clearance >= min_clearance_px)
    )
    if ys.size == 0:
        return []

    object_positions = []
    for item in semantic_objects or []:
        world_xyz = _semantic_world_xyz(item)
        if world_xyz is not None:
            object_positions.append(world_xyz)

    sector_best = {}
    for x, y in zip(xs.tolist(), ys.tolist()):
        world_x = float(layout["center_x"]) + (
            float(x) / max(1.0, map_size - 1) - 0.5
        ) * float(layout["view_range_m"])
        world_y = float(layout["center_y"]) + (
            0.5 - float(y) / max(1.0, map_size - 1)
        ) * float(layout["view_range_m"])
        forward, left, radius_m = _relative_position(
            (world_x, world_y, 0.0),
            layout,
        )
        if radius_m < min_range_m or radius_m > max_range_m:
            continue
        if object_positions:
            semantic_distance = min(
                math.hypot(world_x - item[0], world_y - item[1])
                for item in object_positions
            )
            if semantic_distance < semantic_clearance_m:
                continue
        clearance_m = float(clearance[y, x]) / pixels_per_m
        frontier_distance_m = None
        frontier_bonus = 0.0
        if frontier_distance is not None:
            frontier_distance_m = (
                float(frontier_distance[y, x]) / pixels_per_m
            )
            if frontier_distance_m > frontier_limit_m:
                continue
            frontier_bonus = 0.50 * (
                1.0
                - min(
                    1.0,
                    frontier_distance_m / max(frontier_limit_m, 1e-6),
                )
            )
        angle = math.atan2(left, forward)
        sector = int(
            math.floor((angle + math.pi) / (2.0 * math.pi) * 12)
        ) % 12
        score = (
            clearance_m
            - 0.12 * abs(radius_m - 2.8)
            + 0.03 * max(0.0, radius_m - 2.0)
            + frontier_bonus
        )
        current = sector_best.get(sector)
        if current is None or score > current["score"]:
            candidate = {
                "score": score,
                "canvas_u": int(map_left + x),
                "canvas_v": int(map_top + y),
                "bev_x": round(float(x) / max(1.0, map_size - 1), 6),
                "bev_y": round(float(y) / max(1.0, map_size - 1), 6),
                "world_x": round(world_x, 4),
                "world_y": round(world_y, 4),
                "world_z": round(float(layout.get("robot_z", 0.0)), 4),
                "forward_m": round(forward, 3),
                "left_m": round(left, 3),
                "radius_m": round(radius_m, 3),
                "clearance_m": round(clearance_m, 3),
                "candidate_source": str(candidate_source),
                "sector": sector,
            }
            if frontier_distance_m is not None:
                candidate["frontier"] = True
                candidate["unknown_frontier_distance_m"] = round(
                    frontier_distance_m,
                    3,
                )
            sector_best[sector] = candidate
    selected = []
    for item in sorted(
        sector_best.values(),
        key=lambda candidate: candidate["score"],
        reverse=True,
    ):
        if any(
            math.hypot(
                item["world_x"] - existing["world_x"],
                item["world_y"] - existing["world_y"],
            )
            < candidate_spacing_m
            for existing in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= max_candidates:
            break
    ordered = sorted(selected, key=lambda item: item["sector"])
    candidates = []
    for index, item in enumerate(ordered, start=1):
        item = dict(item)
        item["id"] = index
        item.pop("score", None)
        item.pop("sector", None)
        candidates.append(item)
    return candidates


def build_geometric_frontier_candidates(
    masks,
    layout,
    semantic_objects=None,
    *,
    min_range_m=1.2,
    max_range_m=5.5,
    max_candidates=12,
    semantic_clearance_m=0.5,
    candidate_spacing_m=0.85,
    frontier_proximity_m=1.5,
):
    """Build F# exploration points from the geometric global BEV.

    This is the candidate construction migrated from the former
    semantic-geometric map: one point per real directional branch, with
    clearance and object-clearance checks.  Geometric frontier candidates
    additionally prefer confirmed walkable cells on the inward edge of an
    unknown region so an unsuccessful target search has a safe next area to
    explore.
    """
    try:
        candidates = build_hsgm_candidates(
            masks,
            layout,
            semantic_objects,
            min_range_m=min_range_m,
            max_range_m=max_range_m,
            max_candidates=max_candidates,
            semantic_clearance_m=semantic_clearance_m,
            candidate_spacing_m=candidate_spacing_m,
            unknown_frontier_only=True,
            frontier_proximity_m=frontier_proximity_m,
            candidate_source="geometric_frontier",
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return []
    result = []
    for candidate in candidates:
        item = dict(candidate)
        item["frontier"] = True
        item["candidate_source"] = "geometric_frontier"
        result.append(item)
    return result


def validate_hsgm_free_point(
    masks,
    layout,
    bev_x,
    bev_y,
    *,
    semantic_objects=None,
    min_range_m=0.35,
    max_range_m=5.5,
    clearance_m=0.28,
    semantic_clearance_m=0.5,
    robot_link_radius_m=0.5,
    snap_max_distance_m=0.0,
):
    """Validate one free-form point normalized inside the BEV map rectangle.

    The point does not need to belong to the sparse ``build_hsgm_candidates``
    set.  It does, however, have to be confirmed walkable, connected to the
    robot's global free-space component, clear of mapped obstacles, and within
    the accepted navigation horizon.  When ``snap_max_distance_m`` is positive,
    an otherwise valid click that is merely too close to the road edge may
    move along the same connected component to the nearest point satisfying
    the clearance requirement.  It never jumps to a disconnected component or
    crosses an obstacle/unknown gap.  Returning a candidate-shaped dictionary
    keeps the later world-coordinate path identical to discrete candidates.
    """
    if masks is None or not isinstance(layout, dict):
        return None, "geometric_global_bev_unavailable"
    try:
        norm_x = float(bev_x)
        norm_y = float(bev_y)
    except (TypeError, ValueError):
        return None, "invalid_geometric_coordinates"
    if not (
        math.isfinite(norm_x)
        and math.isfinite(norm_y)
        and 0.0 <= norm_x <= 1.0
        and 0.0 <= norm_y <= 1.0
    ):
        return None, "geometric_coordinates_out_of_map"

    walkable = masks.get("walkable")
    obstacle = masks.get("obstacle")
    if (
        not isinstance(walkable, np.ndarray)
        or walkable.ndim != 2
        or walkable.size == 0
    ):
        return None, "geometric_walkable_mask_unavailable"
    height, width = walkable.shape[:2]
    map_left, map_top, map_size, _ = layout["map_rect"]
    if int(map_size) <= 1 or width != int(map_size) or height != int(map_size):
        return None, "geometric_map_dimensions_invalid"

    click_x = max(
        0,
        min(
            width - 1,
            int(round(norm_x * float(width - 1))),
        ),
    )
    click_y = max(
        0,
        min(
            height - 1,
            int(round(norm_y * float(height - 1))),
        ),
    )
    if not bool(walkable[click_y, click_x] > 0):
        if (
            isinstance(obstacle, np.ndarray)
            and obstacle.shape[:2] == walkable.shape
            and bool(obstacle[click_y, click_x] > 0)
        ):
            return None, "clicked_geometric_obstacle"
        return None, "clicked_geometric_unknown"

    count, labels, _, _ = cv2.connectedComponentsWithStats(
        (walkable > 0).astype(np.uint8),
        8,
    )
    if count <= 1:
        return None, "no_robot_connected_walkable_region"
    robot_pixel = world_to_hsgm_pixel(
        float(layout["robot_x"]),
        float(layout["robot_y"]),
        layout,
    )
    if robot_pixel is None:
        return None, "robot_pose_unavailable_in_geometric_bev"
    robot_x = int(round(float(robot_pixel[0]) - map_left))
    robot_y = int(round(float(robot_pixel[1]) - map_top))
    robot_x = max(0, min(width - 1, robot_x))
    robot_y = max(0, min(height - 1, robot_y))
    robot_label = int(labels[robot_y, robot_x])
    if robot_label <= 0:
        pixels_per_m = float(map_size - 1) / max(
            float(layout["view_range_m"]),
            1e-6,
        )
        radius_px = max(
            2,
            int(math.ceil(float(robot_link_radius_m) * pixels_per_m)),
        )
        y0 = max(0, robot_y - radius_px)
        y1 = min(height, robot_y + radius_px + 1)
        x0 = max(0, robot_x - radius_px)
        x1 = min(width, robot_x + radius_px + 1)
        local_labels = labels[y0:y1, x0:x1]
        nearest_label = 0
        nearest_distance = float("inf")
        local_y, local_x = np.nonzero(local_labels > 0)
        for local_ly, local_lx in zip(local_y.tolist(), local_x.tolist()):
            distance_px = math.hypot(
                (x0 + local_lx) - robot_x,
                (y0 + local_ly) - robot_y,
            )
            if distance_px < nearest_distance:
                nearest_distance = distance_px
                nearest_label = int(local_labels[local_ly, local_lx])
        if nearest_label <= 0 or nearest_distance > float(radius_px):
            return None, "robot_not_connected_to_geometric_walkable_map"
        robot_label = nearest_label
    click_label = int(labels[click_y, click_x])
    if click_label != robot_label:
        return None, "clicked_point_disconnected_from_robot"

    reachable = (labels == robot_label).astype(np.uint8) * 255
    # Pad with a non-walkable border so the map rectangle boundary also
    # counts as a clearance limit when a connected road fills the whole map.
    padded_reachable = np.pad(
        reachable,
        1,
        mode="constant",
        constant_values=0,
    )
    distance = cv2.distanceTransform(
        padded_reachable,
        cv2.DIST_L2,
        5,
    )[1:-1, 1:-1]
    pixels_per_m = float(map_size - 1) / max(
        float(layout["view_range_m"]),
        1e-6,
    )
    point_clearance_m = float(distance[click_y, click_x]) / pixels_per_m
    snap_distance_m = 0.0
    if point_clearance_m < float(clearance_m):
        max_snap_distance = max(0.0, float(snap_max_distance_m))
        max_snap_pixels = int(
            math.ceil(max_snap_distance * pixels_per_m)
        )
        snapped = None
        if max_snap_pixels > 0:
            required_clearance_px = (
                float(clearance_m) * pixels_per_m
            )
            visited = np.zeros((height, width), dtype=np.uint8)
            visited[click_y, click_x] = 1
            queue = deque([(click_x, click_y, 0)])
            while queue:
                current_x, current_y, steps = queue.popleft()
                if (
                    float(distance[current_y, current_x])
                    >= required_clearance_px
                ):
                    snapped = (
                        current_x,
                        current_y,
                        steps,
                    )
                    break
                if steps >= max_snap_pixels:
                    continue
                for delta_x, delta_y in (
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                ):
                    next_x = current_x + delta_x
                    next_y = current_y + delta_y
                    if (
                        0 <= next_x < width
                        and 0 <= next_y < height
                        and not visited[next_y, next_x]
                        and int(reachable[next_y, next_x]) > 0
                    ):
                        visited[next_y, next_x] = 1
                        queue.append(
                            (
                                next_x,
                                next_y,
                                steps + 1,
                            )
                        )
        if snapped is None:
            return None, "geometric_point_clearance_too_small"
        click_x, click_y, snap_steps = snapped
        point_clearance_m = (
            float(distance[click_y, click_x]) / pixels_per_m
        )
        snap_distance_m = float(snap_steps) / pixels_per_m

    snapped_norm_x = float(click_x) / max(
        1.0,
        float(width - 1),
    )
    snapped_norm_y = float(click_y) / max(
        1.0,
        float(height - 1),
    )
    effective_norm_x = (
        snapped_norm_x if snap_distance_m > 0.0 else norm_x
    )
    effective_norm_y = (
        snapped_norm_y if snap_distance_m > 0.0 else norm_y
    )
    world_x = float(layout["center_x"]) + (
        effective_norm_x - 0.5
    ) * float(layout["view_range_m"])
    world_y = float(layout["center_y"]) + (
        0.5 - effective_norm_y
    ) * float(layout["view_range_m"])
    forward, left, radius_m = _relative_position(
        (
            world_x,
            world_y,
            float(layout.get("robot_z", 0.0)),
        ),
        layout,
    )
    if not math.isfinite(radius_m):
        return None, "geometric_point_range_invalid"
    if radius_m < float(min_range_m):
        return None, "geometric_point_too_close"
    if radius_m > float(max_range_m):
        return None, "geometric_point_too_far"

    for item in filter_hsgm_semantic_objects(semantic_objects):
        object_xyz = _semantic_world_xyz(item)
        if object_xyz is None:
            continue
        if (
            math.hypot(
                world_x - object_xyz[0],
                world_y - object_xyz[1],
            )
            < float(semantic_clearance_m)
        ):
            return None, "geometric_point_too_close_to_semantic_object"

    return (
        {
            "candidate_source": "geometric_global_bev_click",
            "geometric_clicked": True,
            "canvas_u": int(map_left + click_x),
            "canvas_v": int(map_top + click_y),
            "bev_x": round(effective_norm_x, 6),
            "bev_y": round(effective_norm_y, 6),
            "requested_bev_x": round(norm_x, 6),
            "requested_bev_y": round(norm_y, 6),
            "geometric_clearance_snapped": bool(
                snap_distance_m > 0.0
            ),
            "geometric_clearance_snap_distance_m": round(
                snap_distance_m,
                3,
            ),
            "world_x": round(world_x, 4),
            "world_y": round(world_y, 4),
            "world_z": round(float(layout.get("robot_z", 0.0)), 4),
            "forward_m": round(forward, 3),
            "left_m": round(left, 3),
            "radius_m": round(radius_m, 3),
            "clearance_m": round(point_clearance_m, 3),
            "robot_connected": True,
        },
        "",
    )


def global_bev_reachable_mask(
    masks,
    layout,
    *,
    robot_radius_m=0.12,
    robot_link_radius_m=0.5,
):
    """Return cells connected to the robot under BEV A* clearance rules.

    ``build_hsgm_candidates`` and free-point validation previously used the
    raw walkable component.  The global A* planner then inflated obstacles by
    the robot radius, so a narrow-looking road could be displayed as valid
    while no executable route existed.  This helper mirrors that inflation
    and returns the connected component reachable from the robot's current
    free-space anchor.
    """
    if (
        not isinstance(masks, dict)
        or not isinstance(layout, dict)
    ):
        return None, "geometric_global_bev_unavailable"
    try:
        walkable = np.asarray(masks["walkable"], dtype=np.float32) > 0
        obstacle = np.asarray(
            masks.get(
                "obstacle",
                np.zeros_like(walkable, dtype=bool),
            ),
            dtype=np.float32,
        ) > 0
        map_left, map_top, map_size, _ = layout["map_rect"]
        view_range_m = float(layout["view_range_m"])
        robot_x = float(layout["robot_x"])
        robot_y = float(layout["robot_y"])
        center_x = float(layout["center_x"])
        center_y = float(layout["center_y"])
        radius_m = max(0.0, float(robot_radius_m))
        link_radius_m = max(0.0, float(robot_link_radius_m))
    except (KeyError, TypeError, ValueError):
        return None, "geometric_navigation_parameters_invalid"
    if (
        walkable.ndim != 2
        or walkable.shape[0] != int(map_size)
        or walkable.shape[1] != int(map_size)
        or obstacle.shape != walkable.shape
        or view_range_m <= 1e-6
    ):
        return None, "geometric_navigation_mask_invalid"
    known_free = walkable & ~obstacle
    blocked = (~known_free).astype(np.uint8)
    resolution = view_range_m / max(1.0, float(map_size))
    radius_cells = max(
        1,
        int(math.ceil(radius_m / max(resolution, 1e-9))),
    )
    kernel_size = radius_cells * 2 + 1
    inflated = cv2.dilate(
        blocked,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        ),
    )
    free = inflated == 0
    if not np.any(free):
        return None, "geometric_navigation_space_unavailable"

    norm_x = 0.5 + (robot_x - center_x) / view_range_m
    norm_y = 0.5 - (robot_y - center_y) / view_range_m
    robot_x_px = int(
        round(norm_x * float(int(map_size) - 1))
    )
    robot_y_px = int(
        round(norm_y * float(int(map_size) - 1))
    )
    robot_x_px = max(0, min(int(map_size) - 1, robot_x_px))
    robot_y_px = max(0, min(int(map_size) - 1, robot_y_px))
    start_cell = None
    if free[robot_y_px, robot_x_px]:
        start_cell = (robot_x_px, robot_y_px)
    else:
        search_radius = max(
            2,
            int(math.ceil(link_radius_m / max(resolution, 1e-9))),
        )
        best_distance = float("inf")
        for delta_y in range(-search_radius, search_radius + 1):
            candidate_y = robot_y_px + delta_y
            if not 0 <= candidate_y < int(map_size):
                continue
            for delta_x in range(
                -search_radius,
                search_radius + 1,
            ):
                candidate_x = robot_x_px + delta_x
                if not 0 <= candidate_x < int(map_size):
                    continue
                if not free[candidate_y, candidate_x]:
                    continue
                distance = math.hypot(delta_x, delta_y)
                if distance < best_distance:
                    best_distance = distance
                    start_cell = (candidate_x, candidate_y)
    if start_cell is None:
        return None, "robot_not_connected_to_navigation_space"

    count, labels, _, _ = cv2.connectedComponentsWithStats(
        free.astype(np.uint8),
        8,
    )
    if count <= 1:
        return None, "no_robot_connected_navigation_space"
    start_label = int(labels[start_cell[1], start_cell[0]])
    if start_label <= 0:
        return None, "robot_navigation_component_unavailable"
    reachable = labels == start_label
    return reachable, ""


def refine_geometric_point_to_road_center(
    masks,
    layout,
    bev_x,
    bev_y,
    *,
    panorama_road_mask=None,
    snap_max_distance_m=1.25,
    robot_radius_m=0.12,
    min_clearance_m=0.28,
    center_distance_bias=0.12,
):
    """Move a VLM point onto a reachable road and toward its center.

    Known obstacles and unknown cells are rejected by construction.  When a
    fresh panorama-road mask is available and overlaps the local road, it is
    used as the preferred destination mask.  Within the bounded correction
    radius, road clearance is maximized with a small distance penalty so the
    point moves toward the local road center without jumping to an unrelated
    corridor.
    """
    try:
        norm_x = float(bev_x)
        norm_y = float(bev_y)
        snap_max = max(0.0, float(snap_max_distance_m))
        robot_radius = max(0.0, float(robot_radius_m))
        minimum_clearance = max(0.0, float(min_clearance_m))
        distance_bias = max(0.0, float(center_distance_bias))
    except (TypeError, ValueError):
        return None, "invalid_road_center_parameters"
    if not (
        math.isfinite(norm_x)
        and math.isfinite(norm_y)
        and 0.0 <= norm_x <= 1.0
        and 0.0 <= norm_y <= 1.0
    ):
        return None, "geometric_coordinates_out_of_map"
    reachable, reachable_error = global_bev_reachable_mask(
        masks,
        layout,
        robot_radius_m=robot_radius,
    )
    if reachable is None:
        return None, reachable_error
    height, width = reachable.shape[:2]
    clicked_x = max(
        0,
        min(
            width - 1,
            int(round(norm_x * float(width - 1))),
        ),
    )
    clicked_y = max(
        0,
        min(
            height - 1,
            int(round(norm_y * float(height - 1))),
        ),
    )
    view_range = float(layout["view_range_m"])
    pixels_per_m = max(1.0, float(width - 1)) / max(
        view_range,
        1e-6,
    )
    radius_px = max(
        1,
        int(math.ceil(snap_max * pixels_per_m)),
    )
    x0 = max(0, clicked_x - radius_px)
    x1 = min(width, clicked_x + radius_px + 1)
    y0 = max(0, clicked_y - radius_px)
    y1 = min(height, clicked_y + radius_px + 1)

    preferred = None
    panorama_aligned = False
    if (
        isinstance(panorama_road_mask, np.ndarray)
        and panorama_road_mask.ndim == 2
        and panorama_road_mask.size > 0
    ):
        panorama_resized = (
            cv2.resize(
                panorama_road_mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        candidate_preferred = reachable & panorama_resized
        if np.any(candidate_preferred[y0:y1, x0:x1]):
            preferred = candidate_preferred
            panorama_aligned = True

    candidates_mask = (
        preferred if preferred is not None else reachable
    )
    local_y, local_x = np.nonzero(
        candidates_mask[y0:y1, x0:x1]
    )
    if not len(local_y):
        return None, "no_reachable_road_near_clicked_point"
    candidate_x = local_x + x0
    candidate_y = local_y + y0
    distance_to_click = np.hypot(
        candidate_x.astype(np.float32) - float(clicked_x),
        candidate_y.astype(np.float32) - float(clicked_y),
    )
    maximum_pixel_distance = snap_max * pixels_per_m + 0.75
    within_snap = distance_to_click <= maximum_pixel_distance
    if not np.any(within_snap):
        return None, "clicked_road_outside_correction_radius"
    candidate_x = candidate_x[within_snap]
    candidate_y = candidate_y[within_snap]
    distance_to_click = distance_to_click[within_snap]
    seed_index = int(np.argmin(distance_to_click))
    seed_x = int(candidate_x[seed_index])
    seed_y = int(candidate_y[seed_index])
    component_count, component_labels = cv2.connectedComponents(
        candidates_mask.astype(np.uint8),
        connectivity=8,
    )
    if component_count <= 1:
        return None, "no_connected_road_component"
    seed_component = int(component_labels[seed_y, seed_x])
    if seed_component <= 0:
        return None, "road_correction_seed_not_walkable"
    same_component = (
        component_labels[candidate_y, candidate_x]
        == seed_component
    )
    candidate_x = candidate_x[same_component]
    candidate_y = candidate_y[same_component]
    distance_to_click = distance_to_click[same_component]
    if not len(candidate_x):
        return None, "road_correction_component_unavailable"

    clearance_px = cv2.distanceTransform(
        reachable.astype(np.uint8),
        cv2.DIST_L2,
        5,
    )
    clearance_candidates = (
        clearance_px[candidate_y, candidate_x]
        / pixels_per_m
    )
    distance_candidates = distance_to_click / pixels_per_m
    score = (
        clearance_candidates
        - distance_bias * distance_candidates
    )
    chosen_index = int(np.argmax(score))
    chosen_x = int(candidate_x[chosen_index])
    chosen_y = int(candidate_y[chosen_index])
    clearance_m = float(clearance_candidates[chosen_index])
    if clearance_m + 1e-6 < minimum_clearance:
        return None, "no_safe_road_center_within_correction_radius"

    effective_norm_x = float(chosen_x) / max(
        1.0,
        float(width - 1),
    )
    effective_norm_y = float(chosen_y) / max(
        1.0,
        float(height - 1),
    )
    world_x = float(layout["center_x"]) + (
        effective_norm_x - 0.5
    ) * view_range
    world_y = float(layout["center_y"]) + (
        0.5 - effective_norm_y
    ) * view_range
    correction_m = math.hypot(
        effective_norm_x - norm_x,
        effective_norm_y - norm_y,
    ) * view_range
    return (
        {
            "candidate_source": (
                "panorama_road_centerline"
                if panorama_aligned
                else "geometric_road_centerline"
            ),
            "bev_x": round(effective_norm_x, 6),
            "bev_y": round(effective_norm_y, 6),
            "world_x": round(world_x, 4),
            "world_y": round(world_y, 4),
            "world_z": round(
                float(layout.get("robot_z", 0.0)),
                4,
            ),
            "clearance_m": round(clearance_m, 3),
            "correction_distance_m": round(correction_m, 3),
            "panorama_road_aligned": bool(panorama_aligned),
            "robot_connected": True,
        },
        "",
    )


def _draw_text_box(image, text, origin, color, scale=0.38):
    text = str(text)
    if not text.isascii():
        try:
            from PIL import Image as PillowImage
            from PIL import ImageDraw, ImageFont

            font = None
            font_size = max(11, int(round(float(scale) * 34.0)))
            for path in HSGM_CJK_FONT_CANDIDATES:
                if not os.path.isfile(path):
                    continue
                try:
                    font = ImageFont.truetype(path, font_size)
                    break
                except OSError:
                    continue
            if font is None:
                raise OSError("no CJK font")
            text_width, text_height = font.getsize(text)
            x = max(2, min(image.shape[1] - 8, int(round(origin[0]))))
            y = max(2, min(image.shape[0] - 8, int(round(origin[1]))))
            panel_width = min(image.shape[1] - x, int(text_width) + 14)
            panel_height = min(image.shape[0] - y, int(text_height) + 10)
            panel_rgb = PillowImage.new(
                "RGB",
                (panel_width, panel_height),
                (20, 20, 24),
            )
            draw = ImageDraw.Draw(panel_rgb)
            rgb = tuple(int(value) for value in reversed(color))
            draw.text((7, 4), text, font=font, fill=rgb)
            image[y:y + panel_height, x:x + panel_width] = (
                np.asarray(panel_rgb)[:, :, ::-1]
            )
            cv2.rectangle(
                image,
                (x, y),
                (x + panel_width - 1, y + panel_height - 1),
                color,
                1,
                cv2.LINE_AA,
            )
            return
        except Exception:
            text = text.encode(
                "ascii",
                errors="ignore",
            ).decode("ascii").strip() or "OBJECT"
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    size, baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    right = min(image.shape[1] - 2, x + size[0] + 8)
    bottom = min(image.shape[0] - 2, y + size[1] + baseline + 6)
    top = max(0, y - 2)
    left = max(0, x - 3)
    cv2.rectangle(image, (left, top), (right, bottom), (20, 20, 24), -1)
    cv2.rectangle(image, (left, top), (right, bottom), color, 1, cv2.LINE_AA)
    cv2.putText(
        image,
        text,
        (x + 1, y + size[1] + 1),
        font,
        scale,
        (250, 250, 250),
        thickness,
        cv2.LINE_AA,
    )


def _panorama_road_overlay_pixels(image, layout, road_mask):
    if road_mask is None:
        return None
    mask = np.asarray(road_mask)
    if mask.ndim != 2:
        return None
    map_left, map_top, map_size, _ = layout["map_rect"]
    selected = cv2.resize(
        mask.astype(np.uint8),
        (int(map_size), int(map_size)),
        interpolation=cv2.INTER_NEAREST,
    ) > 0
    if not np.any(selected):
        return selected
    roi = image[
        map_top:map_top + map_size,
        map_left:map_left + map_size,
    ]
    # A panorama segmentation miss must never visually cover a confirmed
    # geometry obstacle.  Keep black obstacle pixels visible.
    confirmed_obstacle = np.max(roi, axis=2) <= 70
    selected &= ~confirmed_obstacle
    return selected


def apply_panorama_road_overlay(
    image,
    layout,
    road_mask,
    *,
    opacity=0.38,
):
    """Draw projected panorama road pixels as a visual-only map overlay."""
    annotated = image.copy()
    alpha = max(0.0, min(1.0, float(opacity)))
    if alpha <= 0.0:
        return annotated
    map_left, map_top, map_size, _ = layout["map_rect"]
    selected = _panorama_road_overlay_pixels(
        image,
        layout,
        road_mask,
    )
    if selected is None or not np.any(selected):
        return annotated
    roi = annotated[
        map_top:map_top + map_size,
        map_left:map_left + map_size,
    ]
    color = np.asarray(HSGM_PANORAMA_ROAD_BGR, dtype=np.float32)
    pixels = roi[selected].astype(np.float32)
    roi[selected] = np.clip(
        pixels * (1.0 - alpha) + color * alpha,
        0.0,
        255.0,
    ).astype(np.uint8)
    contours, _ = cv2.findContours(
        selected.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if contours:
        cv2.drawContours(
            roi,
            contours,
            -1,
            HSGM_PANORAMA_ROAD_BORDER_BGR,
            2,
            cv2.LINE_AA,
        )
    _draw_text_box(
        annotated,
        "PANORAMA ROAD PROJECTION",
        (map_left + 8, map_top + 8),
        HSGM_PANORAMA_ROAD_BORDER_BGR,
        scale=0.34,
    )
    return annotated


def _candidate_canvas_center(candidate, layout):
    if not isinstance(candidate, dict):
        return None
    map_left, map_top, map_size, _ = layout["map_rect"]
    pixel = None
    try:
        pixel = (
            float(candidate["canvas_u"]),
            float(candidate["canvas_v"]),
        )
    except (KeyError, TypeError, ValueError):
        try:
            pixel = world_to_hsgm_pixel(
                float(candidate["world_x"]),
                float(candidate["world_y"]),
                layout,
            )
        except (KeyError, TypeError, ValueError):
            pixel = None
    if pixel is None:
        return None
    u, v = float(pixel[0]), float(pixel[1])
    if not (
        math.isfinite(u)
        and math.isfinite(v)
        and map_left <= u < map_left + map_size
        and map_top <= v < map_top + map_size
    ):
        return None
    return u, v


def _trajectory_canvas_center(point, layout):
    if not isinstance(point, dict):
        return None
    try:
        pixel = world_to_hsgm_pixel(
            float(point["world_x"]),
            float(point["world_y"]),
            layout,
        )
    except (KeyError, TypeError, ValueError):
        return None
    if pixel is None:
        return None
    map_left, map_top, map_size, _ = layout["map_rect"]
    u, v = float(pixel[0]), float(pixel[1])
    if not (
        math.isfinite(u)
        and math.isfinite(v)
        and map_left <= u < map_left + map_size
        and map_top <= v < map_top + map_size
    ):
        return None
    return u, v


def _trajectory_points_connected(previous, current):
    """Return whether two trajectory samples belong to one real segment."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    if current.get("connected_from_previous") is False:
        return False
    previous_segment = previous.get("segment_id")
    current_segment = current.get("segment_id")
    if previous_segment is not None and current_segment is not None:
        try:
            return int(previous_segment) == int(current_segment)
        except (TypeError, ValueError):
            return False
    return True


def _trajectory_segment_count(trajectory):
    count = 0
    previous = None
    for point in trajectory or []:
        if not isinstance(point, dict):
            previous = None
            continue
        try:
            current = (
                float(point["world_x"]),
                float(point["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            previous = None
            continue
        if not all(math.isfinite(value) for value in current):
            previous = None
            continue
        if previous is None or not _trajectory_points_connected(
            previous,
            point,
        ):
            count += 1
        previous = point
    return count


def _trajectory_total_length_m(trajectory):
    total = 0.0
    previous_point = None
    previous_xy = None
    for point in trajectory or []:
        if not isinstance(point, dict):
            previous_point = None
            previous_xy = None
            continue
        try:
            current = (
                float(point["world_x"]),
                float(point["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            previous_point = None
            previous_xy = None
            continue
        if not all(math.isfinite(value) for value in current):
            previous_point = None
            previous_xy = None
            continue
        if (
            previous_xy is not None
            and _trajectory_points_connected(previous_point, point)
        ):
            total += math.hypot(
                current[0] - previous_xy[0],
                current[1] - previous_xy[1],
            )
        previous_point = point
        previous_xy = current
    return total


def _history_color(index, count):
    ratio = (
        1.0
        if count <= 1
        else max(0.0, min(1.0, float(index) / float(count - 1)))
    )
    return tuple(
        int(round(old * (1.0 - ratio) + new * ratio))
        for old, new in zip(
            HSGM_HISTORY_OLD_BGR,
            HSGM_HISTORY_NEW_BGR,
        )
    )


def annotate_hsgm(
    image,
    layout,
    candidates,
    frontier_candidates=None,
    target_world=None,
    trajectory=None,
    detected_target=None,
    target_label="TARGET",
    panorama_road_mask=None,
    panorama_road_opacity=0.38,
):
    annotated = apply_panorama_road_overlay(
        image,
        layout,
        panorama_road_mask,
        opacity=panorama_road_opacity,
    )
    map_left, map_top, map_size, _ = layout["map_rect"]
    trajectory_points = [
        point
        for point in list(trajectory or [])
        if isinstance(point, dict)
    ]
    trajectory_pixels = [
        _trajectory_canvas_center(point, layout)
        for point in trajectory_points
    ]
    trajectory_segment_count = max(
        1,
        _trajectory_segment_count(trajectory_points),
    )
    for index in range(1, len(trajectory_pixels)):
        if not _trajectory_points_connected(
            trajectory_points[index - 1],
            trajectory_points[index],
        ):
            continue
        start = trajectory_pixels[index - 1]
        end = trajectory_pixels[index]
        if start is None or end is None:
            continue
        cv2.line(
            annotated,
            (int(round(start[0])), int(round(start[1]))),
            (int(round(end[0])), int(round(end[1]))),
            _history_color(index - 1, trajectory_segment_count),
            4,
            cv2.LINE_AA,
        )
    for index, pixel in enumerate(trajectory_pixels):
        if pixel is None:
            continue
        if (
            trajectory_points[index].get("draw_marker") is False
            and index != len(trajectory_points) - 1
        ):
            continue
        center = (int(round(pixel[0])), int(round(pixel[1])))
        color = _history_color(index, len(trajectory_pixels))
        radius = 6 if index == len(trajectory_pixels) - 1 else 4
        cv2.circle(
            annotated,
            center,
            radius + 2,
            (245, 245, 245),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            annotated,
            center,
            radius,
            color,
            -1,
            cv2.LINE_AA,
        )

    for candidate in candidates or []:
        center = _candidate_canvas_center(candidate, layout)
        if center is None:
            continue
        u = int(round(center[0]))
        v = int(round(center[1]))
        cv2.circle(
            annotated,
            (u, v),
            HSGM_CANDIDATE_OUTLINE_RADIUS,
            (18, 20, 24),
            HSGM_CANDIDATE_OUTLINE_THICKNESS,
            cv2.LINE_AA,
        )
        cv2.circle(
            annotated,
            (u, v),
            HSGM_CANDIDATE_RADIUS,
            HSGM_CANDIDATE_BGR,
            -1,
            cv2.LINE_AA,
        )
        text = str(candidate["id"])
        size = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            HSGM_CANDIDATE_LABEL_SCALE,
            1,
        )[0]
        cv2.putText(
            annotated,
            text,
            (u - size[0] // 2, v + size[1] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            HSGM_CANDIDATE_LABEL_SCALE,
            (18, 20, 24),
            1,
            cv2.LINE_AA,
        )

    for candidate in frontier_candidates or []:
        center = _candidate_canvas_center(candidate, layout)
        if center is None:
            continue
        u = int(round(center[0]))
        v = int(round(center[1]))
        try:
            frontier_id = int(candidate["id"])
        except (KeyError, TypeError, ValueError):
            continue
        diamond = np.array(
            [
                [u, v - GEOMETRIC_FRONTIER_RADIUS],
                [u + GEOMETRIC_FRONTIER_RADIUS, v],
                [u, v + GEOMETRIC_FRONTIER_RADIUS],
                [u - GEOMETRIC_FRONTIER_RADIUS, v],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(
            annotated,
            diamond,
            GEOMETRIC_FRONTIER_BGR,
            cv2.LINE_AA,
        )
        cv2.polylines(
            annotated,
            [diamond],
            True,
            GEOMETRIC_FRONTIER_OUTLINE_BGR,
            GEOMETRIC_FRONTIER_OUTLINE_THICKNESS,
            cv2.LINE_AA,
        )
        text = "F%d" % frontier_id
        scale = 0.23 if len(text) > 2 else 0.28
        size = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            1,
        )[0]
        cv2.putText(
            annotated,
            text,
            (u - size[0] // 2, v + size[1] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            GEOMETRIC_FRONTIER_OUTLINE_BGR,
            1,
            cv2.LINE_AA,
        )

    robot_pixel = world_to_hsgm_pixel(
        layout["robot_x"],
        layout["robot_y"],
        layout,
    )
    if robot_pixel is not None:
        robot_u, robot_v = robot_pixel
        yaw = float(layout["robot_yaw"])
        tip = (
            int(round(robot_u + math.cos(yaw) * 34)),
            int(round(robot_v - math.sin(yaw) * 34)),
        )
        center = (int(round(robot_u)), int(round(robot_v)))
        cv2.arrowedLine(
            annotated,
            center,
            tip,
            (250, 250, 250),
            8,
            cv2.LINE_AA,
            tipLength=0.32,
        )
        cv2.arrowedLine(
            annotated,
            center,
            tip,
            HSGM_ROBOT_BGR,
            4,
            cv2.LINE_AA,
            tipLength=0.32,
        )
        cv2.circle(annotated, center, 7, (250, 250, 250), -1, cv2.LINE_AA)
        cv2.circle(annotated, center, 4, HSGM_ROBOT_BGR, -1, cv2.LINE_AA)

    detected_world = (
        _semantic_world_xyz(detected_target)
        if isinstance(detected_target, dict)
        else None
    )
    detected_pixel = (
        world_to_hsgm_pixel(
            detected_world[0],
            detected_world[1],
            layout,
        )
        if detected_world is not None
        else None
    )
    target_pixel = None
    if target_world is not None:
        target_pixel = world_to_hsgm_pixel(
            target_world[0],
            target_world[1],
            layout,
        )
    if detected_pixel is not None and target_pixel is not None:
        detected_u = int(round(detected_pixel[0]))
        detected_v = int(round(detected_pixel[1]))
        target_u = int(round(target_pixel[0]))
        target_v = int(round(target_pixel[1]))
        if (
            map_left <= detected_u < map_left + map_size
            and map_top <= detected_v < map_top + map_size
            and map_left <= target_u < map_left + map_size
            and map_top <= target_v < map_top + map_size
        ):
            cv2.line(
                annotated,
                (detected_u, detected_v),
                (target_u, target_v),
                HSGM_OBSERVATION_BGR,
                2,
                cv2.LINE_AA,
            )
    if detected_pixel is not None:
        target_u = int(round(detected_pixel[0]))
        target_v = int(round(detected_pixel[1]))
        if (
            map_left <= target_u < map_left + map_size
            and map_top <= target_v < map_top + map_size
        ):
            cv2.drawMarker(
                annotated,
                (target_u, target_v),
                HSGM_DETECTED_TARGET_BGR,
                cv2.MARKER_CROSS,
                16,
                2,
                cv2.LINE_AA,
            )
            cv2.circle(
                annotated,
                (target_u, target_v),
                7,
                HSGM_DETECTED_TARGET_BGR,
                2,
                cv2.LINE_AA,
            )
            label = str(
                detected_target.get("label", "object")
            )
            text = "OBJECT %s" % label
            _draw_text_box(
                annotated,
                text[:28],
                (target_u + 10, max(map_top + 12, target_v - 10)),
                HSGM_DETECTED_TARGET_BGR,
                scale=0.34,
            )
    if target_pixel is not None:
        target_u = int(round(target_pixel[0]))
        target_v = int(round(target_pixel[1]))
        if (
            map_left <= target_u < map_left + map_size
            and map_top <= target_v < map_top + map_size
        ):
            marker_color = (
                HSGM_OBSERVATION_BGR
                if target_label == "OBSERVE"
                else HSGM_TARGET_BGR
            )
            cv2.circle(
                annotated,
                (target_u, target_v),
                10,
                (18, 20, 24),
                5,
                cv2.LINE_AA,
            )
            cv2.circle(
                annotated,
                (target_u, target_v),
                10,
                marker_color,
                3,
                cv2.LINE_AA,
            )
            cv2.drawMarker(
                annotated,
                (target_u, target_v),
                marker_color,
                cv2.MARKER_CROSS,
                18,
                2,
                cv2.LINE_AA,
            )
            _draw_text_box(
                annotated,
                str(target_label)[:18],
                (target_u + 12, max(map_top + 12, target_v - 12)),
                marker_color,
                scale=0.36,
            )

    legend_top = int(layout["legend_top"])
    cv2.line(
        annotated,
        (map_left, legend_top - 4),
        (map_left + map_size, legend_top - 4),
        (70, 70, 72),
        1,
        cv2.LINE_AA,
    )
    legend_y = legend_top + 16
    legend_x = map_left
    entries = [
        ("WALKABLE", HSGM_WALKABLE_BGR, "box"),
        ("OBSTACLE", HSGM_OBSTACLE_BGR, "box"),
        ("UNKNOWN", HSGM_UNKNOWN_BGR, "outline"),
        ("ROBOT", HSGM_ROBOT_BGR, "box"),
        ("CANDIDATE P", HSGM_CANDIDATE_BGR, "circle"),
        ("FRONTIER F", GEOMETRIC_FRONTIER_BGR, "diamond"),
    ]
    if trajectory is not None:
        entries.append(
            ("HISTORY", HSGM_HISTORY_NEW_BGR, "line")
        )
    x = legend_x
    for title, color, style in entries:
        if style == "circle":
            cv2.circle(
                annotated,
                (x + 8, legend_y - 4),
                5,
                (18, 20, 24),
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(
                annotated,
                (x + 8, legend_y - 4),
                3,
                color,
                -1,
                cv2.LINE_AA,
            )
        elif style == "line":
            cv2.line(
                annotated,
                (x, legend_y - 4),
                (x + 16, legend_y - 4),
                color,
                3,
                cv2.LINE_AA,
            )
        elif style == "diamond":
            diamond = np.array(
                [
                    [x + 8, legend_y - 12],
                    [x + 15, legend_y - 4],
                    [x + 8, legend_y + 4],
                    [x + 1, legend_y - 4],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(
                annotated,
                diamond,
                color,
                cv2.LINE_AA,
            )
        else:
            cv2.rectangle(
                annotated,
                (x, legend_y - 11),
                (x + 15, legend_y + 3),
                color,
                -1 if style == "box" else 2,
            )
        cv2.putText(
            annotated,
            title,
            (x + 20, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (40, 40, 44),
            1,
            cv2.LINE_AA,
        )
        x += 27 + cv2.getTextSize(
            title,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            1,
        )[0][0]
    return annotated


def render_hsgm_bev(
    global_image,
    global_meta,
    candidates=None,
    frontier_candidates=None,
    output_size=768,
    target_world=None,
    build_candidates=True,
    title_text=None,
    trajectory=None,
    detected_target=None,
    target_label="TARGET",
    panorama_road_mask=None,
    panorama_road_opacity=0.38,
    safety_image=None,
):
    if title_text is None:
        title_text = "GEOMETRIC GLOBAL BEV"
    base, layout, masks = render_hsgm_base(
        global_image,
        global_meta,
        output_size=output_size,
        title_text=title_text,
    )
    if base is None:
        return None, None, None
    safety_mask_source = "display_image"
    if safety_image is not None:
        display_array = np.asarray(global_image)
        safety_array = np.asarray(safety_image)
        if (
            display_array.ndim < 2
            or safety_array.ndim < 2
            or display_array.shape[:2] != safety_array.shape[:2]
        ):
            return None, None, None
        (
            safety_base,
            safety_layout,
            safety_masks,
        ) = render_hsgm_base(
            safety_image,
            global_meta,
            output_size=output_size,
            title_text=title_text,
        )
        if (
            safety_base is None
            or not isinstance(safety_masks, dict)
            or safety_layout.get("map_rect")
            != layout.get("map_rect")
        ):
            return None, None, None
        masks = safety_masks
        safety_mask_source = "global_safety_image"

    # A panorama road projection is only a visual hint.  Restrict it to
    # cells already confirmed walkable in the safety mask so it can never
    # invite the VLM to select a painted pixel over an unknown or obstacle
    # cell.  The acceptance/planning checks below still use ``masks``.
    displayed_panorama_road_mask = panorama_road_mask
    if panorama_road_mask is not None:
        road_array = np.asarray(panorama_road_mask)
        walkable_mask = masks.get("walkable")
        if (
            road_array.ndim == 2
            and isinstance(walkable_mask, np.ndarray)
            and walkable_mask.ndim == 2
            and road_array.size > 0
            and walkable_mask.size > 0
        ):
            map_height, map_width = walkable_mask.shape[:2]
            if road_array.shape[:2] != (map_height, map_width):
                road_array = cv2.resize(
                    road_array.astype(np.uint8),
                    (map_width, map_height),
                    interpolation=cv2.INTER_NEAREST,
                )
            displayed_panorama_road_mask = (
                road_array > 0
            ) & (walkable_mask > 0)
    if candidates is None and build_candidates:
        candidates = build_hsgm_candidates(
            masks,
            layout,
            [],
        )
    if frontier_candidates is None and build_candidates:
        frontier_candidates = build_geometric_frontier_candidates(
            masks,
            layout,
        )
    candidates = [
        candidate
        for candidate in list(candidates or [])
        if _candidate_canvas_center(candidate, layout) is not None
    ]
    frontier_candidates = [
        candidate
        for candidate in list(frontier_candidates or [])
        if _candidate_canvas_center(candidate, layout) is not None
    ]
    trajectory_points = (
        None
        if trajectory is None
        else [
            dict(item)
            for item in trajectory
            if isinstance(item, dict)
        ]
    )
    image = annotate_hsgm(
        base,
        layout,
        candidates,
        frontier_candidates=frontier_candidates,
        target_world=target_world,
        trajectory=trajectory_points,
        detected_target=detected_target,
        target_label=target_label,
        panorama_road_mask=displayed_panorama_road_mask,
        panorama_road_opacity=panorama_road_opacity,
    )
    meta = {
        "size": int(layout["canvas_size"]),
        "map_rect": [int(value) for value in layout["map_rect"]],
        "center_x": float(layout["center_x"]),
        "center_y": float(layout["center_y"]),
        "view_range_m": float(layout["view_range_m"]),
        "robot_x": float(layout["robot_x"]),
        "robot_y": float(layout["robot_y"]),
        "robot_z": float(layout.get("robot_z", 0.0)),
        "robot_yaw": float(layout["robot_yaw"]),
        "safety_mask_source": safety_mask_source,
        "candidates": candidates,
        "frontier_candidates": frontier_candidates,
    }
    if target_world is not None:
        meta["target_world_xyz"] = [
            round(float(value), 4)
            for value in list(target_world)[:3]
        ]
        meta["target_label"] = str(target_label)
    if displayed_panorama_road_mask is not None:
        selected = _panorama_road_overlay_pixels(
            base,
            layout,
            displayed_panorama_road_mask,
        )
        overlay_pixels = (
            0
            if selected is None
            else int(np.count_nonzero(selected))
        )
        meta["panorama_road_overlay"] = {
            "available": overlay_pixels > 0,
            "map_pixels": overlay_pixels,
            "opacity": round(
                max(0.0, min(1.0, float(panorama_road_opacity))),
                3,
            ),
            "visual_overlay_only": True,
        }
    if isinstance(detected_target, dict):
        detected_world = _semantic_world_xyz(detected_target)
        meta["detected_target"] = {
            "label": str(
                detected_target.get("label", "object")
            ),
            "confidence": float(
                detected_target.get("confidence", 0.0)
            ),
            "world_xyz": (
                [round(float(value), 4) for value in detected_world]
                if detected_world is not None
                else []
            ),
            "bbox_norm": list(
                detected_target.get("bbox_norm") or []
            ),
        }
    if trajectory_points is not None:
        meta["trajectory"] = trajectory_points
        meta["trajectory_count"] = len(trajectory_points)
        meta["trajectory_in_view_count"] = sum(
            _trajectory_canvas_center(item, layout) is not None
            for item in trajectory_points
        )
        meta["trajectory_length_m"] = round(
            _trajectory_total_length_m(trajectory_points),
            3,
        )
        meta["trajectory_segment_count"] = (
            _trajectory_segment_count(trajectory_points)
        )
    return image, meta, masks
