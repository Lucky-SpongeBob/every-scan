"""Fuse current panorama, LiDAR, and local-BEV evidence into one local map.

The module is deliberately stateless.  Every call creates the map from the
three supplied current frames; no prior fused map is read or retained.  All
inputs are expressed in the robot-centred local frame:

* ``forward_m`` is the robot forward axis (+X);
* ``left_m`` is the robot left axis (+Y);
* BEV image forward is up and left is image-left.

The panorama contributes positive floor visibility only.  Its inability to
recognise a floor is not by itself an obstacle.  A continuous calibrated
panoramic floor corridor can supply free space around the robot, including the
rear blind region of a body-frame LiDAR.  Stable LiDAR/local-BEV obstacle cores
shape the displayed structure; isolated LiDAR returns remain a separate safety
hazard for candidate rejection.
"""

import math

import cv2
import numpy as np

from panorama_candidates import panorama_ground_evidence


LOCAL_BEV_FREE_BGR = (120, 170, 105)
LOCAL_BEV_OBSTACLE_BGR = (48, 48, 92)

FUSION_FREE_BGR = (112, 171, 112)
FUSION_FREE_VISUAL_BGR = (132, 190, 121)
FUSION_OBSTACLE_BGR = (43, 43, 186)
FUSION_UNKNOWN_BGR = (25, 24, 27)

_BEARING_BINS = 180
_UNSET = object()


def _wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _direction_label(bearing):
    degrees = math.degrees(_wrap_angle(float(bearing)))
    if degrees >= 157.5 or degrees < -157.5:
        return "rear"
    if degrees >= 112.5:
        return "rear_left"
    if degrees >= 67.5:
        return "left"
    if degrees >= 22.5:
        return "front_left"
    if degrees > -22.5:
        return "front"
    if degrees > -67.5:
        return "front_right"
    if degrees > -112.5:
        return "right"
    return "rear_right"


def _normalise_size(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value >= 64 else None


def _resize_binary(mask, size):
    if mask.shape[:2] == (size, size):
        return mask.astype(bool, copy=False)
    return cv2.resize(
        mask.astype(np.uint8),
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def square_bgr(image, size):
    """Resize an image to a square used by the fused local BEV."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return None
    if image.shape[:2] == (size, size):
        return image
    return cv2.resize(
        image,
        (size, size),
        interpolation=cv2.INTER_AREA,
    )


def world_xyz_to_robot_local(points, robot_x, robot_y, robot_yaw):
    """Convert world XYZ points to forward/left/height robot coordinates."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float64)
    finite = np.isfinite(points[:, :3]).all(axis=1)
    points = points[finite, :3]
    cos_yaw = math.cos(float(robot_yaw))
    sin_yaw = math.sin(float(robot_yaw))
    dx = points[:, 0] - float(robot_x)
    dy = points[:, 1] - float(robot_y)
    return np.column_stack(
        (
            dx * cos_yaw + dy * sin_yaw,
            -dx * sin_yaw + dy * cos_yaw,
            points[:, 2],
        )
    )


def _estimate_ground_z(z):
    if z.size < 20:
        return None
    low_limit = float(np.percentile(z, 40.0))
    low = z[z <= low_limit]
    if low.size < 8:
        return None
    bins = np.round(low / 0.05) * 0.05
    values, counts = np.unique(bins, return_counts=True)
    return float(values[int(np.argmax(counts))])


def _dilate(mask, kernel_size):
    return cv2.dilate(
        mask.astype(np.uint8),
        np.ones((kernel_size, kernel_size), dtype=np.uint8),
    ).astype(bool)


def extract_local_bev_evidence(image, size):
    """Extract road and obstacle fills from the clean local-BEV image.

    The colour cuts intentionally reject the yellow road contour, bright red
    obstacle contour, and magenta robot arrow.  Those annotations are display
    geometry, not independent occupancy observations.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return {
            "available": False,
            "free": np.zeros((size, size), dtype=bool),
            "obstacle": np.zeros((size, size), dtype=bool),
        }
    if image.shape[:2] == (size, size):
        resized = image.astype(np.float32)
    else:
        resized = cv2.resize(
            image,
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)
    free_distance = np.linalg.norm(
        resized - np.asarray(LOCAL_BEV_FREE_BGR, dtype=np.float32),
        axis=2,
    )
    obstacle_distance = np.linalg.norm(
        resized - np.asarray(LOCAL_BEV_OBSTACLE_BGR, dtype=np.float32),
        axis=2,
    )
    free = (free_distance < 18.0) & (obstacle_distance >= 18.0)
    obstacle = obstacle_distance < 18.0
    return {
        "available": True,
        "free": free,
        "obstacle": obstacle,
    }


def rasterize_lidar_evidence(
    points_local,
    size,
    range_m,
):
    """Project current robot-local LiDAR ground/obstacle returns to BEV."""
    empty = np.zeros((size, size), dtype=bool)
    points = np.asarray(points_local, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[0] < 20
        or points.shape[1] < 3
    ):
        return {
            "available": False,
            "ground": empty,
            "obstacle": empty,
            "obstacle_hazard": empty,
            "ground_z": None,
        }
    finite = np.isfinite(points[:, :3]).all(axis=1)
    points = points[finite, :3]
    if points.shape[0] < 20:
        return {
            "available": False,
            "ground": empty,
            "obstacle": empty,
            "obstacle_hazard": empty,
            "ground_z": None,
        }
    forward = points[:, 0]
    left = points[:, 1]
    half = float(range_m) / 2.0
    inside = (np.abs(forward) <= half) & (np.abs(left) <= half)
    if np.count_nonzero(inside) < 20:
        return {
            "available": False,
            "ground": empty,
            "obstacle": empty,
            "obstacle_hazard": empty,
            "ground_z": None,
        }
    points = points[inside]
    ground_z = _estimate_ground_z(points[:, 2])
    if ground_z is None:
        return {
            "available": False,
            "ground": empty,
            "obstacle": empty,
            "obstacle_hazard": empty,
            "ground_z": None,
        }
    pixels_per_m = float(size) / float(range_m)
    center = size // 2
    u = np.rint(center - points[:, 1] * pixels_per_m).astype(np.int32)
    v = np.rint(center - points[:, 0] * pixels_per_m).astype(np.int32)
    valid = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    ground_point_counts = np.zeros((size, size), dtype=np.int32)
    obstacle_point_counts = np.zeros((size, size), dtype=np.int32)
    ground_points = np.abs(points[:, 2] - ground_z) <= 0.16
    obstacle_points = (
        (points[:, 2] > ground_z + 0.20)
        & (points[:, 2] < ground_z + 2.10)
    )
    ground_valid = valid & ground_points
    obstacle_valid = valid & obstacle_points
    if np.any(ground_valid):
        np.add.at(
            ground_point_counts,
            (v[ground_valid], u[ground_valid]),
            1,
        )
    if np.any(obstacle_valid):
        np.add.at(
            obstacle_point_counts,
            (v[obstacle_valid], u[obstacle_valid]),
            1,
        )
    # One 5x5 cell closes sub-10 cm beaming gaps.  It is much smaller than the
    # old local-BEV smoothing and does not create new long corridors.
    kernel_boundary = max(1, min(2, int(round(0.07 * pixels_per_m))))
    kernel = kernel_boundary * 2 + 1
    ground_support = cv2.boxFilter(
        ground_point_counts.astype(np.float32),
        -1,
        (kernel, kernel),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    ground_core = ground_support >= 2.0
    obstacle_hazard = _dilate(
        obstacle_point_counts > 0,
        kernel,
    )
    # A moving, sparse scan should not turn every isolated return into a
    # large flashing obstacle.  Require at least a second neighboring return
    # for the stable obstacle core used by the display and local-BEV fusion.
    # The raw one-point hazard is retained separately for final path safety.
    support_kernel = max(3, min(7, kernel + 2))
    local_support = cv2.boxFilter(
        obstacle_point_counts.astype(np.float32),
        -1,
        (support_kernel, support_kernel),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    obstacle_core = local_support >= 32.0
    return {
        "available": True,
        "ground": ground_core,
        "obstacle": obstacle_core,
        "obstacle_hazard": obstacle_hazard,
        "ground_z": ground_z,
    }


def rasterize_panorama_evidence(
    evidence,
    size,
    range_m,
    *,
    forward_offset_deg=0.0,
):
    """Map panoramic floor visibility onto the robot-centred BEV grid."""
    visible = np.zeros((size, size), dtype=bool)
    if evidence is None:
        return visible
    reachable = np.asarray(evidence.get("reachable"), dtype=np.float32)
    if reachable.shape != (_BEARING_BINS,):
        return visible
    pixels_per_m = float(size) / float(range_m)
    center = size // 2
    vv, uu = np.ogrid[:size, :size]
    forward = (center - vv) / pixels_per_m
    left = (center - uu) / pixels_per_m
    radius = np.hypot(forward, left)
    bearing = np.arctan2(left, forward)
    image_bearing = (
        bearing - math.radians(float(forward_offset_deg))
    )
    u_norm = (0.5 - image_bearing / (2.0 * math.pi)) % 1.0
    bearing_index = (
        np.floor(u_norm * float(_BEARING_BINS)).astype(np.int32)
        % _BEARING_BINS
    )
    # A three-bin median suppresses one-frame segmentation spikes.  It only
    # changes a bearing when all three neighbours are valid, so a narrow
    # obstacle gap is never bridged by smoothing.
    neighbours = np.stack(
        (
            np.roll(reachable, 1),
            reachable,
            np.roll(reachable, -1),
        ),
        axis=0,
    )
    all_valid = np.all(neighbours >= 0.55, axis=0)
    stabilised_reach = reachable.copy()
    stabilised_reach[all_valid] = np.median(
        neighbours[:, all_valid],
        axis=0,
    )
    reach = stabilised_reach[bearing_index]
    visible = (
        (radius >= 0.45)
        & (radius <= float(range_m) / 2.0)
        & (reach >= 0.55)
        & (radius <= reach)
    )

    # The dog body can occlude the near part of the rear panorama while a
    # calibrated floor patch remains visible beyond it.  Add those supported
    # floor samples as visual evidence, but do not bridge them into a
    # candidate route here: robot-component connectivity is enforced later.
    radii = np.asarray(evidence.get("radii"), dtype=np.float32)
    floor_support = np.asarray(evidence.get("support"), dtype=np.float32)
    if (
        radii.ndim == 1
        and radii.size >= 2
        and floor_support.shape
        == (radii.size, _BEARING_BINS)
    ):
        radius_step = float(radii[1] - radii[0])
        radial_index = np.rint(
            (radius - float(radii[0])) / radius_step
        ).astype(np.int32)
        radial_valid = (
            (radial_index >= 0)
            & (radial_index < radii.size)
            & (radius >= 0.45)
            & (radius <= float(radii[-1]))
        )
        safe_radial_index = np.clip(
            radial_index,
            0,
            radii.size - 1,
        )
        supported_floor = (
            radial_valid
            & (
                floor_support[
                    safe_radial_index,
                    bearing_index,
                ]
                >= 0.48
            )
        )
        visible |= supported_floor

    visible = cv2.morphologyEx(
        visible.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    return cv2.morphologyEx(
        visible,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    ).astype(bool)


def _circular_intervals(mask, close_gap_bins):
    size = int(mask.shape[0])
    if not np.any(mask):
        return []
    if np.all(mask):
        return [np.arange(size, dtype=np.int32)]
    closed = mask.copy()
    for index in range(size):
        if closed[index]:
            continue
        for gap in range(1, close_gap_bins + 1):
            if (
                mask[(index - gap) % size]
                and mask[(index + gap) % size]
            ):
                closed[index] = True
                break
    if np.all(closed):
        return [np.arange(size, dtype=np.int32)]
    intervals = []
    starts = np.where(closed & ~np.roll(closed, 1))[0]
    for start in starts.tolist():
        indices = []
        index = int(start)
        while bool(closed[index]):
            indices.append(index)
            index = (index + 1) % size
            if index == int(start):
                break
        if indices:
            intervals.append(np.asarray(indices, dtype=np.int32))
    return intervals


def _circular_bearing_mean(indices, bearings):
    selected = bearings[indices]
    return math.atan2(
        float(np.sin(selected).mean()),
        float(np.cos(selected).mean()),
    )


def _largest_robot_component(
    path_mask,
    hard_obstacle,
    size,
    range_m,
):
    center = size // 2
    pixels_per_m = float(size) / float(range_m)
    # The panorama's continuous floor ray starts at 0.45 m.  The known robot
    # footprint therefore reaches 0.50 m so a fused corridor can connect to
    # the robot without a narrow one-pixel unknown ring.  Real hard obstacle
    # evidence is still applied after this fill.
    robot_radius = max(2, int(round(0.50 * pixels_per_m)))
    connected_input = path_mask.astype(np.uint8) * 255
    cv2.circle(
        connected_input,
        (center, center),
        robot_radius,
        255,
        -1,
    )
    connected_input[hard_obstacle] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        connected_input,
        8,
    )
    if count <= 1:
        return np.zeros_like(path_mask, dtype=bool), np.zeros_like(
            path_mask,
            dtype=np.float32,
        )
    seed_radius = max(2, int(round(0.30 * pixels_per_m)))
    y0 = max(0, center - seed_radius)
    y1 = min(size, center + seed_radius + 1)
    x0 = max(0, center - seed_radius)
    x1 = min(size, center + seed_radius + 1)
    labels_near_robot = labels[y0:y1, x0:x1].reshape(-1)
    labels_near_robot = labels_near_robot[labels_near_robot > 0]
    if labels_near_robot.size == 0:
        return np.zeros_like(path_mask, dtype=bool), np.zeros_like(
            path_mask,
            dtype=np.float32,
        )
    candidates = np.unique(labels_near_robot)
    component_id = int(
        candidates[
            np.argmax(stats[candidates, cv2.CC_STAT_AREA])
        ]
    )
    component = (labels == component_id) & ~hard_obstacle
    distance_m = (
        cv2.distanceTransform(
            component.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        * float(range_m)
        / float(size)
    )
    return component, distance_m


def _polar_reach(
    component,
    clearance_map,
    required_clearance_m,
    size,
    range_m,
    max_range_m,
):
    radii = np.arange(
        0.50,
        max_range_m + 0.31,
        0.05,
        dtype=np.float32,
    )
    bearings = np.linspace(
        -math.pi,
        math.pi,
        _BEARING_BINS,
        endpoint=False,
        dtype=np.float32,
    )
    pixels_per_m = float(size) / float(range_m)
    center = size // 2
    u = np.rint(
        center - np.sin(bearings)[:, None] * radii[None, :] * pixels_per_m
    ).astype(np.int32)
    v = np.rint(
        center - np.cos(bearings)[:, None] * radii[None, :] * pixels_per_m
    ).astype(np.int32)
    valid_pixel = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    safe_distance = min(
        0.28,
        max(0.16, required_clearance_m * 0.62),
    )
    good = np.zeros((_BEARING_BINS, len(radii)), dtype=bool)
    safe_u = u[valid_pixel]
    safe_v = v[valid_pixel]
    good_values = (
        component[safe_v, safe_u]
        & (clearance_map[safe_v, safe_u] >= safe_distance)
    )
    good[valid_pixel] = good_values

    allowed_gap = max(1, int(round(0.08 / 0.05)))
    reach = np.zeros(_BEARING_BINS, dtype=np.float32)
    for bearing_index in range(_BEARING_BINS):
        if np.count_nonzero(good[bearing_index, :5]) < 4:
            continue
        final_good = 0
        missing = 0
        for radius_index in range(len(radii)):
            if good[bearing_index, radius_index]:
                final_good = radius_index
                missing = 0
            else:
                missing += 1
                if missing > allowed_gap:
                    break
        reach[bearing_index] = radii[final_good]
    return bearings, radii, reach


def build_local_bev_candidates(
    component,
    clearance_m,
    free_score,
    source_masks,
    *,
    size,
    range_m,
    min_range_m,
    max_range_m,
    max_candidates,
    visual_margin_m,
    min_region_width_deg,
    max_region_width_deg,
    min_spacing_m,
    required_clearance_m,
    previous_candidates=None,
    retained_clearance_m=None,
):
    """Sample one sparse representative per surrounding reachable sector.

    This follows the HSGM candidate strategy: derive the safe free-space
    component first, then sample every reachable point in distance/clearance
    space.  The earlier ray-based method required an entire radial segment
    from the robot to remain clear, which rejects reachable positions around
    corners and in cluttered rooms even though the local BEV component is
    connected.
    """
    sector_count = max(
        12,
        min(
            24,
            int(math.ceil(360.0 / max_region_width_deg)),
        ),
    )
    sector_width_deg = 360.0 / float(sector_count)
    desired_radius = min(max_range_m, 2.8)
    pixels_per_m = float(size) / float(range_m)
    center = size // 2
    ys, xs = np.nonzero(component)
    if ys.size == 0:
        return []
    x_coords = xs.astype(np.float64)
    y_coords = ys.astype(np.float64)
    forward_values = (float(center) - y_coords) / pixels_per_m
    left_values = (float(center) - x_coords) / pixels_per_m
    radii = np.hypot(forward_values, left_values)
    clearance_values = clearance_m[ys, xs].astype(np.float64)
    bearings = np.arctan2(left_values, forward_values)
    sectors = (
        np.floor(
            (bearings + math.pi)
            / (2.0 * math.pi)
            * float(sector_count)
        ).astype(np.int32)
        % sector_count
    )

    retained_clearance = (
        float(required_clearance_m)
        if retained_clearance_m is None
        else float(retained_clearance_m)
    )
    retained_clearance = max(
        0.0,
        min(float(required_clearance_m), retained_clearance),
    )
    clearance_thresholds = np.full(
        len(radii),
        float(required_clearance_m),
        dtype=np.float64,
    )
    continuity_scores = np.zeros(len(radii), dtype=np.float64)
    stability_radius_m = 0.65
    previous_by_sector = {}
    for item in previous_candidates or []:
        try:
            sector = int(item["sampling_sector"])
            previous_forward = float(item["forward_m"])
            previous_left = float(item["left_m"])
        except (KeyError, TypeError, ValueError):
            try:
                previous_bearing = math.radians(
                    float(item["bearing_deg"])
                )
            except (KeyError, TypeError, ValueError):
                continue
            sector = int(
                math.floor(
                    (previous_bearing + math.pi)
                    / (2.0 * math.pi)
                    * sector_count
                )
            ) % sector_count
            continue
        else:
            if not (
                math.isfinite(previous_forward)
                and math.isfinite(previous_left)
            ):
                continue
        if 0 <= sector < sector_count:
            previous_by_sector[sector] = (
                previous_forward,
                previous_left,
            )

    for sector, previous_position in previous_by_sector.items():
        sector_mask = sectors == sector
        if not np.any(sector_mask):
            continue
        clearance_thresholds[sector_mask] = np.minimum(
            clearance_thresholds[sector_mask],
            retained_clearance,
        )
        previous_forward, previous_left = previous_position
        distances = np.hypot(
            forward_values[sector_mask] - previous_forward,
            left_values[sector_mask] - previous_left,
        )
        continuity_scores[sector_mask] = (
            0.18
            * np.clip(
                1.0 - distances / stability_radius_m,
                0.0,
                1.0,
            )
        )

    valid = (
        (radii >= min_range_m)
        & (radii <= max_range_m)
        & (clearance_values >= clearance_thresholds)
    )
    if not np.any(valid):
        return []
    xs = xs[valid]
    ys = ys[valid]
    forward_values = forward_values[valid]
    left_values = left_values[valid]
    radii = radii[valid]
    clearance_values = clearance_values[valid]
    bearings = bearings[valid]
    sectors = sectors[valid]
    continuity_scores = continuity_scores[valid]
    confidences = np.clip(
        free_score[ys, xs].astype(np.float64),
        0.0,
        1.0,
    )

    # Match HSGM's high-clearance preference while also preferring a
    # useful mid-range waypoint.  Using raw clearance without a ceiling
    # would always collapse candidates toward the nearest ring and leave
    # only a handful of directions after spacing checks.
    clearance_scores = np.minimum(clearance_values, 1.0)
    sector_centers = (
        -math.pi
        + (sectors.astype(np.float64) + 0.5)
        * (2.0 * math.pi / float(sector_count))
    )
    sector_offsets = np.abs(
        np.degrees(
            (bearings - sector_centers + math.pi)
            % (2.0 * math.pi)
            - math.pi
        )
    )
    scores = (
        0.55 * clearance_scores
        + 0.08 * confidences
        - 0.16 * np.abs(radii - desired_radius)
        + 0.04 * np.maximum(0.0, radii - 2.0)
        - 0.006 * sector_offsets
        + continuity_scores
    )

    # Keep several spatially separated points from each reachable sector.
    # A single best point per sector is often too close to the best point in
    # a neighbouring sector and is then discarded by the spacing filter,
    # which makes an otherwise safe direction disappear.  Alternatives at
    # different ranges preserve directional coverage while every selected
    # candidate still satisfies the global spacing constraint.
    order = np.lexsort(
        (
            np.arange(len(scores), dtype=np.int64),
            -scores,
            sectors,
        )
    )
    grouped_indices = {}
    for index in order.tolist():
        grouped_indices.setdefault(int(sectors[index]), []).append(index)

    alternative_spacing_m = max(
        0.45,
        min(0.75, max(0.0, min_spacing_m) * 0.75),
    )
    max_alternatives_per_sector = 4
    proposals = []
    for sector, indices in grouped_indices.items():
        alternatives = []
        previous_position = previous_by_sector.get(sector)
        if previous_position is not None:
            previous_forward, previous_left = previous_position
            nearest_index = min(
                indices,
                key=lambda candidate_index: math.hypot(
                    float(forward_values[candidate_index])
                    - previous_forward,
                    float(left_values[candidate_index])
                    - previous_left,
                ),
            )
            if (
                math.hypot(
                    float(forward_values[nearest_index])
                    - previous_forward,
                    float(left_values[nearest_index])
                    - previous_left,
                )
                <= stability_radius_m
            ):
                alternatives.append((nearest_index, True))

        for index in indices:
            if len(alternatives) >= max_alternatives_per_sector:
                break
            if any(
                math.hypot(
                    float(forward_values[index])
                    - float(forward_values[chosen]),
                    float(left_values[index])
                    - float(left_values[chosen]),
                )
                < alternative_spacing_m
                for chosen, _ in alternatives
            ):
                continue
            alternatives.append((index, False))

        for index, continuity_pinned in alternatives:
            x = int(xs[index])
            y = int(ys[index])
            radius = float(radii[index])
            clearance_value = float(clearance_values[index])
            bearing = float(bearings[index])
            proposals.append(
                {
                    # Stable IDs follow the fixed 12-way sector, so adding
                    # or dropping another direction never renumbers this
                    # point.
                    "id": sector + 1,
                    "forward_m": round(
                        float(forward_values[index]),
                        3,
                    ),
                    "left_m": round(
                        float(left_values[index]),
                        3,
                    ),
                    "radius_m": round(radius, 3),
                    "bearing_deg": round(
                        math.degrees(bearing),
                        2,
                    ),
                    "direction": _direction_label(bearing),
                    "region_width_deg": round(
                        sector_width_deg,
                        1,
                    ),
                    "visible_ground_reach_m": round(radius, 3),
                    "visual_margin_m": round(
                        max(
                            0.0,
                            clearance_value
                            - required_clearance_m,
                        ),
                        3,
                    ),
                    "fused_bev_pixel": [x, y],
                    "fused_bev_x": round(
                        float(x) / float(size - 1),
                        6,
                    ),
                    "fused_bev_y": round(
                        float(y) / float(size - 1),
                        6,
                    ),
                    "clearance_m": round(
                        clearance_value,
                        3,
                    ),
                    "fusion_confidence": round(
                        float(confidences[index]),
                        3,
                    ),
                    "sampling_sector": sector,
                    "candidate_source": "fused_local_bev",
                    # A previously stable point stays ahead of score-only
                    # alternatives while the current frame still proves it
                    # is inside the connected safe component.
                    "_score": (
                        float(scores[index])
                        + (2.0 if continuity_pinned else 0.0)
                    ),
                }
            )

    def local_support(x, y, mask):
        y0 = max(0, y - 1)
        y1 = min(size, y + 2)
        x0 = max(0, x - 1)
        x1 = min(size, x + 2)
        return round(float(mask[y0:y1, x0:x1].mean()), 3)

    selected_candidates = []
    selected_sectors = set()
    for proposal in sorted(
        proposals,
        key=lambda item: item["_score"],
        reverse=True,
    ):
        sector = int(proposal["sampling_sector"])
        if sector in selected_sectors:
            continue
        if any(
            math.hypot(
                float(proposal["forward_m"])
                - float(existing["forward_m"]),
                float(proposal["left_m"])
                - float(existing["left_m"]),
            )
            < min_spacing_m
            for existing in selected_candidates
        ):
            continue
        item = dict(proposal)
        item.pop("_score", None)
        x, y = item["fused_bev_pixel"]
        item["local_bev_support"] = local_support(
            x,
            y,
            source_masks["local_bev"],
        )
        item["lidar_support"] = local_support(
            x,
            y,
            source_masks["lidar_ground"],
        )
        item["panorama_visual_support"] = local_support(
            x,
            y,
            source_masks["panorama_visual"],
        )
        selected_candidates.append(item)
        selected_sectors.add(sector)
        if len(selected_candidates) >= max_candidates:
            break
    return sorted(
        selected_candidates,
        key=lambda item: float(item["bearing_deg"]),
    )


class FusedCandidateStabilizer:
    """Stabilize proposals without retaining a historical map.

    Every retained candidate is still checked against the current safe
    component, clearance and obstacle masks.  While the robot is stationary,
    a candidate that remains safe in the current component may persist even
    if the score-based sampler temporarily chooses another point or drops
    that direction.  If current support disappears, ``hold_seconds`` is only
    a short grace period.  A real obstacle always removes the point
    immediately.
    """

    def __init__(
        self,
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        obstacle_margin_px=2,
        min_spacing_m=0.0,
        retained_clearance_m=0.20,
    ):
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.obstacle_margin_px = max(
            1, int(obstacle_margin_px)
        )
        self.min_spacing_m = max(0.0, float(min_spacing_m))
        self.retained_clearance_m = max(
            0.0, float(retained_clearance_m)
        )
        self._cached = {}

    def reset(self):
        self._cached = {}

    def _candidate_state(self, result, candidate):
        try:
            u = int(candidate["fused_bev_pixel"][0])
            v = int(candidate["fused_bev_pixel"][1])
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
        ):
            return False, False
        obstacle_mask = result.get("obstacle_mask")
        safety_mask = result.get("safety_obstacle_mask")
        if obstacle_mask is None or safety_mask is None:
            return False, False
        height, width = safety_mask.shape[:2]
        if not (0 <= u < width and 0 <= v < height):
            return False, False
        y0 = max(0, v - self.obstacle_margin_px)
        y1 = min(height, v + self.obstacle_margin_px + 1)
        x0 = max(0, u - self.obstacle_margin_px)
        x1 = min(width, u + self.obstacle_margin_px + 1)
        if bool(obstacle_mask[y0:y1, x0:x1].any()):
            return False, False
        if bool(safety_mask[y0:y1, x0:x1].any()):
            return False, False
        try:
            size = float(result["size"])
            range_m = float(result["range_m"])
        except (KeyError, TypeError, ValueError):
            return False, False
        if size <= 0.0 or range_m <= 0.0:
            return False, False
        pixels_per_m = size / range_m
        center = int(result["size"]) // 2
        forward = float(center - v) / pixels_per_m
        left = float(center - u) / pixels_per_m
        radius = math.hypot(forward, left)
        if not self.min_range_m <= radius <= self.max_range_m:
            return False, False

        # A point inside the current robot-connected component and above the
        # hysteresis clearance remains supported even if the score changes.
        # Missing component/clearance data cannot justify an unbounded hold.
        component = result.get("robot_component_mask")
        clearance = result.get("clearance_m")
        current_supported = False
        if (
            component is not None
            and clearance is not None
            and component.shape[:2] == (height, width)
            and clearance.shape[:2] == (height, width)
        ):
            current_supported = bool(
                component[v, u]
                and float(clearance[v, u])
                >= self.retained_clearance_m
            )
        return True, current_supported

    def _candidate_is_safe(self, result, candidate):
        hard_safe, _ = self._candidate_state(result, candidate)
        return hard_safe

    @staticmethod
    def _position_m(candidate):
        try:
            return (
                float(candidate["forward_m"]),
                float(candidate["left_m"]),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _has_spacing_conflict(self, candidate, established):
        if self.min_spacing_m <= 0.0:
            return False
        position = self._position_m(candidate)
        if position is None:
            return True
        for other in established:
            other_position = self._position_m(other)
            if other_position is None:
                continue
            if math.hypot(
                position[0] - other_position[0],
                position[1] - other_position[1],
            ) < self.min_spacing_m:
                return True
        return False

    def update(
        self,
        result,
        candidates,
        now_s,
        hold_seconds=None,
    ):
        if not result.get("ready"):
            self.reset()
            return []
        now_s = float(now_s)
        hold = (
            self.hold_seconds
            if hold_seconds is None
            else max(0.0, float(hold_seconds))
        )
        current_by_sector = {}
        for item in candidates or []:
            candidate = dict(item)
            try:
                sector = int(candidate["sampling_sector"])
            except (KeyError, TypeError, ValueError):
                try:
                    bearing = math.radians(
                        float(candidate["bearing_deg"])
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                sector = int(
                    math.floor(
                        (bearing + math.pi)
                        / (2.0 * math.pi)
                        * 12.0
                    )
                ) % 12
            candidate["stabilized"] = False
            candidate["hold_age_s"] = 0.0
            current_by_sector[sector] = {
                "candidate": candidate,
                "last_seen": now_s,
                "last_supported": now_s,
            }

        active = dict(current_by_sector)
        if hold > 0.0:
            for sector, cached in self._cached.items():
                if sector in current_by_sector:
                    continue
                candidate = cached["candidate"]
                hard_safe, current_supported = (
                    self._candidate_state(
                        result,
                        candidate,
                    )
                )
                if not hard_safe:
                    continue
                last_supported = float(
                    cached.get("last_supported", now_s)
                )
                if current_supported:
                    last_supported = now_s
                elif now_s - last_supported > hold:
                    continue
                retained = dict(candidate)
                retained["stabilized"] = True
                retained["hold_age_s"] = round(
                    max(
                        0.0,
                        now_s
                        - float(cached.get("last_seen", now_s)),
                    ),
                    3,
                )
                active[sector] = {
                    "candidate": retained,
                    "last_seen": float(
                        cached.get("last_seen", now_s)
                    ),
                    "last_supported": last_supported,
                }

        # Current proposals already satisfy the sampler spacing constraint.
        # Retained points are accepted only when they do not overlap those
        # current proposals or another retained point.
        selected_by_sector = dict(current_by_sector)
        selected_candidates = [
            record["candidate"]
            for record in current_by_sector.values()
        ]
        retained_records = sorted(
            (
                (sector, record)
                for sector, record in active.items()
                if sector not in current_by_sector
            ),
            key=lambda item: (
                -float(item[1]["last_supported"]),
                int(item[0]),
            ),
        )
        for sector, record in retained_records:
            if self._has_spacing_conflict(
                record["candidate"],
                selected_candidates,
            ):
                continue
            selected_by_sector[sector] = record
            selected_candidates.append(record["candidate"])

        self._cached = selected_by_sector
        return sorted(
            [
                record["candidate"]
                for record in selected_by_sector.values()
            ],
            key=lambda item: float(item["bearing_deg"]),
        )


def _diagnostic_image(size, message):
    image = np.full(
        (size, size, 3),
        FUSION_UNKNOWN_BGR,
        dtype=np.uint8,
    )
    cv2.putText(
        image,
        message,
        (12, size // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (90, 190, 245),
        1,
        cv2.LINE_AA,
    )
    return image


def render_fused_local_bev(result):
    """Render the current fused evidence, robot pose, and sparse candidates."""
    if not result.get("ready"):
        missing = ", ".join(result.get("missing_sources") or [])
        return _diagnostic_image(
            int(result["size"]),
            "WAITING CURRENT: %s" % (missing or "sources"),
        )
    image = np.full(
        (int(result["size"]), int(result["size"]), 3),
        FUSION_UNKNOWN_BGR,
        dtype=np.uint8,
    )
    source_masks = result["source_masks"]
    visual_only = (
        source_masks["panorama_visual"]
        & ~result["free_mask"]
        & ~result["obstacle_mask"]
    )
    image[visual_only] = (39, 54, 47)
    image[result["free_mask"]] = FUSION_FREE_BGR
    image[
        result["free_mask"]
        & source_masks["panorama_visual"]
    ] = FUSION_FREE_VISUAL_BGR
    image[result["obstacle_mask"]] = FUSION_OBSTACLE_BGR

    size = int(result["size"])
    center = size // 2
    pixels_per_m = float(size) / float(result["range_m"])
    for metres in range(
        -int(result["range_m"] // 2),
        int(result["range_m"] // 2) + 1,
    ):
        offset = int(round(metres * pixels_per_m))
        coordinate = center - offset
        if 0 <= coordinate < size:
            cv2.line(
                image,
                (coordinate, 0),
                (coordinate, size - 1),
                (47, 47, 49),
                1,
            )
            cv2.line(
                image,
                (0, coordinate),
                (size - 1, coordinate),
                (47, 47, 49),
                1,
            )

    arrow_tip = (
        center,
        center - max(8, int(round(0.55 * pixels_per_m))),
    )
    cv2.arrowedLine(
        image,
        (center, center),
        arrow_tip,
        (245, 245, 245),
        max(3, size // 80),
        cv2.LINE_AA,
        tipLength=0.26,
    )
    cv2.circle(
        image,
        (center, center),
        max(4, int(round(0.10 * pixels_per_m))),
        (255, 0, 255),
        -1,
        cv2.LINE_AA,
    )

    candidate_radius = max(6, min(12, size // 38))
    for index, candidate in enumerate(result.get("candidates") or [], 1):
        u, v = candidate["fused_bev_pixel"]
        cv2.circle(
            image,
            (int(u), int(v)),
            candidate_radius + 2,
            (17, 18, 22),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            image,
            (int(u), int(v)),
            candidate_radius,
            (255, 225, 30),
            max(2, size // 180),
            cv2.LINE_AA,
        )
        # The candidate ID is the shared contract with the panorama
        # projection.  Do not derive it from list position: both views must
        # keep the exact same number after either image is resized.
        text = str(candidate.get("id", index))
        text_size, _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            1,
        )
        cv2.putText(
            image,
            text,
            (
                int(u) - text_size[0] // 2,
                int(v) + text_size[1] // 2,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    bar_height = max(24, size // 13)
    cv2.rectangle(
        image,
        (0, 0),
        (size - 1, bar_height),
        (17, 18, 21),
        -1,
    )
    cv2.putText(
        image,
        "FUSION | green=free red=blocked cyan#=stable candidate",
        (6, bar_height - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.30, min(0.42, size / 920.0)),
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return image


def build_fused_local_bev(
    panorama_image,
    local_bev_image,
    lidar_points_local,
    *,
    size=320,
    range_m=9.0,
    min_range_m=1.2,
    max_range_m=4.5,
    max_candidates=12,
    visual_margin_m=0.35,
    required_clearance_m=0.24,
    retained_clearance_m=None,
    previous_candidates=None,
    min_region_width_deg=8.0,
    max_region_width_deg=60.0,
    min_spacing_m=0.8,
    camera_height_m=0.45,
    horizon_fraction=0.5,
    forward_offset_deg=0.0,
    panorama_evidence=_UNSET,
):
    """Build one stateless fused BEV from the three current source frames."""
    size = _normalise_size(size)
    retained_clearance = (
        float(required_clearance_m)
        if retained_clearance_m is None
        else float(retained_clearance_m)
    )
    ranges_ok = all(
        math.isfinite(float(value))
        for value in (
            range_m,
            min_range_m,
            max_range_m,
            visual_margin_m,
            required_clearance_m,
            retained_clearance,
            min_region_width_deg,
            max_region_width_deg,
            min_spacing_m,
            camera_height_m,
            horizon_fraction,
            forward_offset_deg,
        )
    )
    if (
        size is None
        or not ranges_ok
        or range_m <= 0.5
        or min_range_m <= 0.0
        or max_range_m <= min_range_m
        or max_candidates <= 0
        or visual_margin_m < 0.0
        or required_clearance_m < 0.0
        or retained_clearance < 0.0
        or retained_clearance > required_clearance_m
        or min_region_width_deg <= 0.0
        or max_region_width_deg < min_region_width_deg
        or min_spacing_m < 0.0
        or camera_height_m <= 0.0
        or not 0.1 <= horizon_fraction <= 0.9
    ):
        raise ValueError("invalid fused local BEV parameters")

    source_masks = {
        "local_bev": np.zeros((size, size), dtype=bool),
        "local_bev_obstacle": np.zeros((size, size), dtype=bool),
        "lidar_ground": np.zeros((size, size), dtype=bool),
        "lidar_obstacle": np.zeros((size, size), dtype=bool),
        "lidar_obstacle_hazard": np.zeros((size, size), dtype=bool),
        "panorama_visual": np.zeros((size, size), dtype=bool),
    }
    missing = []
    if (
        panorama_image is None
        or panorama_image.ndim != 3
        or panorama_image.shape[2] != 3
    ):
        missing.append("panorama")
    if (
        local_bev_image is None
        or local_bev_image.ndim != 3
        or local_bev_image.shape[2] != 3
    ):
        missing.append("local_bev")
    if lidar_points_local is None:
        missing.append("lidar")
    if missing:
        result = {
            "ready": False,
            "size": size,
            "range_m": float(range_m),
            "missing_sources": missing,
            "candidates": [],
            "source_masks": source_masks,
        }
        result["image"] = render_fused_local_bev(result)
        return result

    local_evidence = extract_local_bev_evidence(
        local_bev_image,
        size,
    )
    lidar_evidence = rasterize_lidar_evidence(
        lidar_points_local,
        size,
        float(range_m),
    )
    if panorama_evidence is _UNSET:
        panorama_evidence = panorama_ground_evidence(
            panorama_image,
            max_range_m=float(max_range_m),
            camera_height_m=float(camera_height_m),
            horizon_fraction=float(horizon_fraction),
        )
    visual_mask = rasterize_panorama_evidence(
        panorama_evidence,
        size,
        float(range_m),
        forward_offset_deg=float(forward_offset_deg),
    )
    source_masks["local_bev"] = local_evidence["free"]
    source_masks["local_bev_obstacle"] = local_evidence["obstacle"]
    source_masks["lidar_ground"] = lidar_evidence["ground"]
    source_masks["lidar_obstacle"] = lidar_evidence["obstacle"]
    source_masks["lidar_obstacle_hazard"] = (
        lidar_evidence["obstacle_hazard"]
    )
    source_masks["panorama_visual"] = visual_mask

    # The current local BEV supplies a spatially cleaned obstacle skeleton.
    # Every raw current LiDAR return remains in safety_obstacle below, so a
    # lidar-only thin object still rejects route candidates.
    stable_obstacle = source_masks["local_bev_obstacle"]
    safety_obstacle = (
        stable_obstacle
        | source_masks["lidar_obstacle_hazard"]
    )
    free_score = (
        0.42 * source_masks["lidar_ground"].astype(np.float32)
        + 0.28 * source_masks["local_bev"].astype(np.float32)
        + 0.40 * source_masks["panorama_visual"].astype(np.float32)
    )
    # The cleaned local BEV is already a current-frame LiDAR product.  Let it
    # and the calibrated panorama own the road shape; raw one-frame ground
    # returns remain in free_score as candidate confidence instead of moving
    # the binary road boundary from frame to frame.  Panorama extends the map
    # behind the dog when FAST-LIO's body-frame cloud has a blind region.
    evidence_free = (
        source_masks["local_bev"]
        | source_masks["panorama_visual"]
    )
    free_mask = cv2.morphologyEx(
        evidence_free.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((5, 5), dtype=np.uint8),
    )
    free_mask = cv2.morphologyEx(
        free_mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    ).astype(bool)
    # Stable obstacle cores shape the map.  Isolated current returns remain in
    # the safety mask, so they can stop a route candidate without causing the
    # rendered road/obstacle structure to flash every scan.
    free_mask &= ~stable_obstacle
    candidate_free_mask = free_mask & ~safety_obstacle

    component, clearance_m = _largest_robot_component(
        candidate_free_mask,
        safety_obstacle,
        size,
        float(range_m),
    )
    candidates = build_local_bev_candidates(
        component,
        clearance_m,
        free_score,
        source_masks,
        size=size,
        range_m=float(range_m),
        min_range_m=float(min_range_m),
        max_range_m=float(max_range_m),
        max_candidates=int(max_candidates),
        visual_margin_m=float(visual_margin_m),
        min_region_width_deg=float(min_region_width_deg),
        max_region_width_deg=float(max_region_width_deg),
        min_spacing_m=float(min_spacing_m),
        required_clearance_m=float(required_clearance_m),
        retained_clearance_m=float(retained_clearance),
        previous_candidates=previous_candidates,
    )
    ready = (
        local_evidence["available"]
        and lidar_evidence["available"]
        and panorama_evidence is not None
    )
    missing_evidence = []
    if not local_evidence["available"]:
        missing_evidence.append("local_bev")
    if not lidar_evidence["available"]:
        missing_evidence.append("lidar")
    if panorama_evidence is None:
        missing_evidence.append("panorama_visual_ground")
    result = {
        "ready": ready,
        "size": size,
        "range_m": float(range_m),
        "resolution_m": float(range_m) / float(size),
        "missing_sources": missing_evidence,
        "source_masks": source_masks,
        "free_score": free_score,
        "free_mask": free_mask,
        "candidate_free_mask": candidate_free_mask,
        "obstacle_mask": stable_obstacle,
        "safety_obstacle_mask": safety_obstacle,
        "unknown_mask": ~free_mask & ~stable_obstacle,
        "robot_component_mask": component,
        "clearance_m": clearance_m,
        "candidates": candidates if ready else [],
        "lidar_ground_z": lidar_evidence["ground_z"],
    }
    result["image"] = render_fused_local_bev(result)
    return result
