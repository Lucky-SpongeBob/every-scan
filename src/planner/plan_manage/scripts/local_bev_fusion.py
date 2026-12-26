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

from hsgm_bev import (
    HSGM_CANDIDATE_BGR,
    HSGM_CANDIDATE_LABEL_SCALE,
    HSGM_CANDIDATE_OUTLINE_RADIUS,
    HSGM_CANDIDATE_OUTLINE_THICKNESS,
    HSGM_CANDIDATE_RADIUS,
)
from panorama_candidates import panorama_ground_evidence


LOCAL_BEV_FREE_BGR = (120, 170, 105)
LOCAL_BEV_OBSTACLE_BGR = (48, 48, 92)

FUSION_FREE_BGR = (112, 171, 112)
FUSION_FREE_VISUAL_BGR = (132, 190, 121)
FUSION_OBSTACLE_BGR = (43, 43, 186)
FUSION_UNKNOWN_BGR = (25, 24, 27)
FUSION_CANDIDATE_FILL_BGR = HSGM_CANDIDATE_BGR
FUSION_CANDIDATE_OUTLINE_BGR = (18, 20, 24)
FUSION_CANDIDATE_LABEL_BGR = (18, 20, 24)

_BEARING_BINS = 180
_UNSET = object()

# Shared Go2/Insta360 values from Astra's WaypointConfig.
ASTRA_WAYPOINT_GRID_SIZE = 120
ASTRA_WAYPOINT_RESOLUTION_M = 0.05
ASTRA_WAYPOINT_RANGE_M = 6.0
ASTRA_WAYPOINT_ROBOT_RADIUS_M = 0.18
ASTRA_WAYPOINT_MIN_RANGE_M = 0.35
ASTRA_WAYPOINT_MAX_RANGE_M = 2.95
ASTRA_WAYPOINT_MIN_SPACING_M = 0.60
ASTRA_WAYPOINT_CLUSTER_COUNT = 10
ASTRA_WAYPOINT_CLUSTER_ITERATIONS = 64
ASTRA_WAYPOINT_CLUSTER_SEED = 42


def fused_direction_sector_count(max_region_width_deg):
    """Return the fixed angular sectors used for fused direction candidates."""
    width = max(1.0, float(max_region_width_deg))
    return max(8, min(24, int(math.ceil(360.0 / width))))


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


def estimate_lidar_ground_plane(
    points,
    *,
    fit_radius_m=3.0,
    fit_tolerance_m=0.03,
    min_below_body_m=0.18,
    max_below_body_m=0.85,
    max_tilt_deg=25.0,
    iterations=128,
    seed=17,
):
    """Fit a robust ground plane using Astra's shared Go2 parameters.

    The returned normal/offset use ``normal dot point + offset = height``
    in the robot-local frame.  The horizontal mode fallback keeps sparse
    frames usable without relaxing the RANSAC inlier gate.
    """
    points = np.asarray(points, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[0] == 0
        or points.shape[1] < 3
    ):
        return None
    points = points[:, :3]
    points = points[np.isfinite(points).all(axis=1)]
    fallback_z = _estimate_ground_z(points[:, 2])
    if fallback_z is None:
        return None
    fallback = {
        "normal": [0.0, 0.0, 1.0],
        "offset": float(-fallback_z),
        "ground_z": float(fallback_z),
        "inliers": 0,
        "source": "height_mode",
    }
    radius = np.hypot(points[:, 0], points[:, 1])
    candidates = points[
        (radius <= float(fit_radius_m))
        & (points[:, 2] >= -float(max_below_body_m) - 0.15)
        & (points[:, 2] <= -float(min_below_body_m) + 0.10)
    ]
    if len(candidates) < 80:
        return fallback
    if len(candidates) > 4000:
        indices = np.linspace(
            0,
            len(candidates) - 1,
            4000,
            dtype=np.int64,
        )
        samples = candidates[indices]
    else:
        samples = candidates

    minimum_normal_z = math.cos(math.radians(float(max_tilt_deg)))
    rng = np.random.default_rng(int(seed))
    best_normal = None
    best_offset = 0.0
    best_count = 0
    for _ in range(max(1, int(iterations))):
        triple = samples[
            rng.choice(len(samples), 3, replace=False)
        ]
        first, second, third = triple
        normal = np.cross(second - first, third - first)
        length = float(np.linalg.norm(normal))
        if length < 1e-6:
            continue
        normal /= length
        if normal[2] < 0.0:
            normal = -normal
        if normal[2] < minimum_normal_z:
            continue
        offset = -float(normal @ first)
        if not (
            float(min_below_body_m)
            <= offset
            <= float(max_below_body_m)
        ):
            continue
        residual = np.abs(samples @ normal + offset)
        count = int(
            np.count_nonzero(
                residual <= float(fit_tolerance_m)
            )
        )
        if count > best_count:
            best_count = count
            best_normal = normal
            best_offset = offset
    if (
        best_normal is None
        or best_count < max(20, len(samples) // 8)
    ):
        return fallback

    normal = best_normal
    offset = best_offset
    for _ in range(3):
        inliers = candidates[
            np.abs(candidates @ normal + offset)
            <= float(fit_tolerance_m) * 1.25
        ]
        if len(inliers) < 30:
            return fallback
        center = inliers.mean(axis=0)
        _, _, vectors = np.linalg.svd(
            inliers - center,
            full_matrices=False,
        )
        refined = vectors[-1]
        if refined[2] < 0.0:
            refined = -refined
        norm = float(np.linalg.norm(refined))
        if norm < 1e-6 or refined[2] < minimum_normal_z:
            return fallback
        normal = refined / norm
        offset = -float(normal @ center)
    if abs(float(normal[2])) < 1e-6:
        return fallback
    return {
        "normal": [float(value) for value in normal],
        "offset": float(offset),
        "ground_z": float(-offset / normal[2]),
        "inliers": int(
            np.count_nonzero(
                np.abs(candidates @ normal + offset)
                <= float(fit_tolerance_m) * 1.25
            )
        ),
        "source": "ransac_plane",
    }


def ground_height_at(
    ground_plane,
    forward_m,
    left_m,
):
    """Evaluate the fitted local ground plane at a candidate position."""
    if not isinstance(ground_plane, dict):
        return None
    try:
        normal = np.asarray(
            ground_plane["normal"],
            dtype=np.float64,
        ).reshape(3)
        offset = float(ground_plane["offset"])
    except (KeyError, TypeError, ValueError):
        return None
    if abs(float(normal[2])) < 1e-6:
        return None
    value = -(
        normal[0] * float(forward_m)
        + normal[1] * float(left_m)
        + offset
    ) / normal[2]
    return float(value) if math.isfinite(value) else None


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


def _local_bev_for_astra_range(
    image,
    target_range_m,
    source_range_m,
):
    """Crop a wider local-BEV image to the fused map's physical extent."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return image
    try:
        target = float(target_range_m)
        source = float(source_range_m)
    except (TypeError, ValueError):
        return image
    if not (
        math.isfinite(target)
        and math.isfinite(source)
        and target > 0.0
        and source > target
    ):
        return image
    height, width = image.shape[:2]
    fraction = max(0.05, min(1.0, target / source))
    crop_width = max(1, int(round(width * fraction)))
    crop_height = max(1, int(round(height * fraction)))
    x0 = max(0, (width - crop_width) // 2)
    y0 = max(0, (height - crop_height) // 2)
    return image[y0:y0 + crop_height, x0:x0 + crop_width]


def rasterize_lidar_evidence(
    points_local,
    size,
    range_m,
    *,
    obstacle_min_height_m=0.12,
    obstacle_max_height_m=1.20,
    observed_min_height_m=-0.10,
    observed_max_height_m=1.20,
    self_filter_radius_m=0.28,
    ground_fit_radius_m=3.0,
    ground_fit_tolerance_m=0.03,
    ground_min_below_body_m=0.18,
    ground_max_below_body_m=0.85,
    ground_max_tilt_deg=25.0,
):
    """Project current robot-local LiDAR returns using Astra's Go2 settings."""
    empty = np.zeros((size, size), dtype=bool)
    empty_plane = None

    def unavailable():
        return {
            "available": False,
            "ground": empty,
            "obstacle": empty,
            "obstacle_cluster": empty,
            "obstacle_hazard": empty,
            "observed": empty,
            "ground_plane": empty_plane,
            "ground_z": None,
        }

    points = np.asarray(points_local, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[0] < 20
        or points.shape[1] < 3
    ):
        return unavailable()
    finite = np.isfinite(points[:, :3]).all(axis=1)
    points = points[finite, :3]
    if points.shape[0] < 20:
        return unavailable()
    forward = points[:, 0]
    left = points[:, 1]
    half = float(range_m) / 2.0
    inside = (np.abs(forward) <= half) & (np.abs(left) <= half)
    if np.count_nonzero(inside) < 20:
        return unavailable()
    points = points[inside]
    ground_plane = estimate_lidar_ground_plane(
        points,
        fit_radius_m=ground_fit_radius_m,
        fit_tolerance_m=ground_fit_tolerance_m,
        min_below_body_m=ground_min_below_body_m,
        max_below_body_m=ground_max_below_body_m,
        max_tilt_deg=ground_max_tilt_deg,
    )
    if ground_plane is None:
        return unavailable()
    ground_z = float(ground_plane["ground_z"])
    normal = np.asarray(
        ground_plane["normal"],
        dtype=np.float64,
    )
    height = points @ normal + float(ground_plane["offset"])
    radius = np.hypot(points[:, 0], points[:, 1])
    self_clear = radius >= max(0.0, float(self_filter_radius_m))
    observed = (
        self_clear
        & (height >= float(observed_min_height_m))
        & (height <= float(observed_max_height_m))
    )
    pixels_per_m = float(size) / float(range_m)
    center = size // 2
    u = np.rint(center - points[:, 1] * pixels_per_m).astype(np.int32)
    v = np.rint(center - points[:, 0] * pixels_per_m).astype(np.int32)
    valid = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    ground_point_counts = np.zeros((size, size), dtype=np.int32)
    obstacle_point_counts = np.zeros((size, size), dtype=np.int32)
    ground_tolerance = max(
        0.05,
        float(ground_fit_tolerance_m) * 1.25,
    )
    ground_points = (
        self_clear
        & (np.abs(height) <= ground_tolerance)
    )
    obstacle_points = (
        self_clear
        & (height >= float(obstacle_min_height_m))
        & (height <= float(obstacle_max_height_m))
    )
    ground_valid = valid & ground_points
    obstacle_valid = valid & obstacle_points
    observed_valid = valid & observed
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
    # Astra marks rays from the robot to every visible return.  Here it is a
    # soft confidence mask only: sparse one-frame rays never widen the stable
    # road/obstacle boundary or override panorama evidence.
    observed_grid = np.zeros((size, size), dtype=np.uint8)
    observed_grid[center, center] = 1
    if np.any(observed_valid):
        observed_indices = np.flatnonzero(observed_valid)
        observed_angles = (
            np.arctan2(
                points[observed_indices, 1],
                points[observed_indices, 0],
            )
            % (2.0 * math.pi)
        )
        observed_bins = (
            np.floor(
                observed_angles
                / (2.0 * math.pi)
                * 360.0
            ).astype(np.int32)
            % 360
        )
        farthest = {}
        for local_index, bearing_bin in enumerate(
            observed_bins.tolist()
        ):
            point_index = int(observed_indices[local_index])
            distance = float(radius[point_index])
            previous = farthest.get(bearing_bin)
            if previous is None or distance > previous[0]:
                farthest[bearing_bin] = (
                    distance,
                    int(v[point_index]),
                    int(u[point_index]),
                )
        observed_endpoints = np.asarray(
            [
                (row, col)
                for _, row, col in farthest.values()
            ],
            dtype=np.int32,
        )
    else:
        observed_endpoints = np.empty((0, 2), dtype=np.int32)
    for row, col in observed_endpoints:
        cv2.line(
            observed_grid,
            (center, center),
            (int(col), int(row)),
            1,
            1,
            cv2.LINE_8,
        )
    observed_mask = observed_grid.astype(bool)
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
    # A thin real obstacle produces several returns across height and range.
    # Six returns in the local 7x7 neighborhood are enough to confirm it as a
    # candidate hazard, while one or two sparse returns remain path-level
    # safety evidence without making the VLM candidate overlay flash.
    obstacle_cluster = local_support >= 6.0
    return {
        "available": True,
        "ground": ground_core,
        "obstacle": obstacle_core,
        "obstacle_cluster": obstacle_cluster,
        "obstacle_hazard": obstacle_hazard,
        "observed": observed_mask,
        "ground_plane": ground_plane,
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


def _kmeans_pp(
    points,
    count,
    *,
    seed=42,
    iterations=64,
):
    """Deterministic K-means++ used for Astra-style navigable centers."""
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or count <= 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    cluster_count = min(int(count), len(values))
    rng = np.random.default_rng(int(seed))
    centers = np.empty((cluster_count, 2), dtype=np.float64)
    centers[0] = values[int(rng.integers(0, len(values)))]
    closest = np.sum((values - centers[0]) ** 2, axis=1)
    for index in range(1, cluster_count):
        total = float(closest.sum())
        if total <= 1e-12:
            centers[index] = values[
                int(rng.integers(0, len(values)))
            ]
        else:
            centers[index] = values[
                int(rng.choice(len(values), p=closest / total))
            ]
        distance = np.sum((values - centers[index]) ** 2, axis=1)
        closest = np.minimum(closest, distance)

    labels = np.zeros(len(values), dtype=np.int64)
    for _ in range(max(1, int(iterations))):
        distance = (
            np.sum(values * values, axis=1)[:, None]
            + np.sum(centers * centers, axis=1)[None, :]
            - 2.0 * values @ centers.T
        )
        next_labels = np.argmin(distance, axis=1)
        totals = np.zeros((cluster_count, 2), dtype=np.float64)
        np.add.at(totals, next_labels, values)
        counts = np.bincount(
            next_labels,
            minlength=cluster_count,
        )
        next_centers = centers.copy()
        populated = counts > 0
        next_centers[populated] = (
            totals[populated] / counts[populated, None]
        )
        if not populated.all():
            farthest = values[
                int(np.argmax(np.min(distance, axis=1)))
            ]
            next_centers[~populated] = farthest
        movement = float(
            np.max(np.linalg.norm(next_centers - centers, axis=1))
        )
        centers = next_centers
        converged = (
            np.array_equal(labels, next_labels)
            and movement < 1e-4
        )
        labels = next_labels
        if converged:
            break
    return centers, labels, np.bincount(
        labels,
        minlength=cluster_count,
    )


def rasterize_panorama_road_points_to_local_mask(
    points_local,
    *,
    size=ASTRA_WAYPOINT_GRID_SIZE,
    range_m=ASTRA_WAYPOINT_RANGE_M,
    close_kernel_cells=3,
):
    """Rasterize robot-local panorama road points on the Astra grid.

    The mask uses the same forward/left pixel convention as
    ``build_fused_local_bev``.  It is positive visual-road evidence: a
    candidate outside this mask is hidden even when its LiDAR/local-BEV
    clearance remains valid.
    """
    grid_size = int(size)
    if grid_size < 64:
        raise ValueError("road support grid size must be >= 64")
    try:
        extent_m = float(range_m)
        close_cells = int(close_kernel_cells)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "invalid road support raster parameters"
        ) from exc
    if not math.isfinite(extent_m) or extent_m <= 0.0:
        raise ValueError(
            "road support range must be positive"
        )
    close_cells = max(1, close_cells)
    if close_cells % 2 == 0:
        close_cells += 1
    empty = np.zeros((grid_size, grid_size), dtype=bool)
    summary = {
        "input_points": 0,
        "points_in_grid": 0,
        "support_pixels": 0,
        "coverage_ratio": 0.0,
        "reason": "",
    }
    points = np.asarray(points_local, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] < 3
        or not len(points)
    ):
        summary["reason"] = "no_local_road_points"
        return empty, summary
    finite = np.isfinite(points[:, :3]).all(axis=1)
    local = points[finite, :3]
    summary["input_points"] = int(len(local))
    if not len(local):
        summary["reason"] = "no_finite_local_road_points"
        return empty, summary
    pixels_per_m = float(grid_size) / extent_m
    center = float(grid_size // 2)
    columns = np.rint(
        center - local[:, 1] * pixels_per_m
    ).astype(np.int32)
    rows = np.rint(
        center - local[:, 0] * pixels_per_m
    ).astype(np.int32)
    in_bounds = (
        (columns >= 0)
        & (columns < grid_size)
        & (rows >= 0)
        & (rows < grid_size)
    )
    if not np.any(in_bounds):
        summary["reason"] = "no_road_points_in_candidate_grid"
        return empty, summary
    summary["points_in_grid"] = int(np.count_nonzero(in_bounds))
    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    mask[
        rows[in_bounds],
        columns[in_bounds],
    ] = 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (close_cells, close_cells),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    support = mask > 0
    summary["support_pixels"] = int(np.count_nonzero(support))
    summary["coverage_ratio"] = round(
        float(summary["support_pixels"])
        / float(grid_size * grid_size),
        6,
    )
    summary["reason"] = (
        "" if summary["support_pixels"] else "empty_road_support"
    )
    return support, summary


def _navigable_cluster_centers(
    component,
    clearance_m,
    free_score,
    *,
    size,
    range_m,
    min_range_m,
    max_range_m,
    required_clearance_m,
    cluster_count=10,
    cluster_iterations=64,
    cluster_seed=42,
    min_spacing_m=0.60,
    max_sample_points=4000,
):
    """Build Astra-style K-means++ centers inside the current safe road."""
    if int(cluster_count) <= 0:
        return []
    if (
        component.shape[:2] != (size, size)
        or clearance_m.shape[:2] != (size, size)
        or free_score.shape[:2] != (size, size)
    ):
        return []
    ys, xs = np.nonzero(component)
    if ys.size == 0:
        return []
    center = size // 2
    pixels_per_m = float(size) / float(range_m)
    forward = (float(center) - ys.astype(np.float64)) / pixels_per_m
    left = (float(center) - xs.astype(np.float64)) / pixels_per_m
    radius = np.hypot(forward, left)
    valid = (
        (radius >= float(min_range_m))
        & (radius <= float(max_range_m))
        & (
            clearance_m[ys, xs].astype(np.float64)
            >= float(required_clearance_m)
        )
    )
    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return []
    if indices.size > max(1, int(max_sample_points)):
        sample_positions = np.linspace(
            0,
            indices.size - 1,
            int(max_sample_points),
            dtype=np.int64,
        )
        sampled = indices[sample_positions]
    else:
        sampled = indices
    values = np.column_stack((forward[sampled], left[sampled]))
    centers, labels, counts = _kmeans_pp(
        values,
        int(cluster_count),
        seed=cluster_seed,
        iterations=cluster_iterations,
    )
    if len(centers) == 0:
        return []

    proposals = []
    for cluster_index, cluster_center in enumerate(centers):
        members = np.flatnonzero(labels == cluster_index)
        if members.size == 0:
            continue
        member_points = values[members]
        nearest_member = int(
            np.argmin(
                np.sum(
                    (member_points - cluster_center[None, :]) ** 2,
                    axis=1,
                )
            )
        )
        sample_index = int(sampled[members[nearest_member]])
        x = int(xs[sample_index])
        y = int(ys[sample_index])
        f = float(forward[sample_index])
        l = float(left[sample_index])
        r = float(radius[sample_index])
        proposals.append(
            {
                "x": x,
                "y": y,
                "forward_m": f,
                "left_m": l,
                "radius_m": r,
                "bearing_deg": math.degrees(math.atan2(l, f)),
                "clearance_m": float(clearance_m[y, x]),
                "fusion_confidence": float(
                    np.clip(free_score[y, x], 0.0, 1.0)
                ),
                "cluster_count": int(counts[cluster_index]),
            }
        )
    proposals.sort(
        key=lambda item: (
            -int(item["cluster_count"]),
            -float(item["clearance_m"]),
            float(item["radius_m"]),
        )
    )
    selected = []
    for item in proposals:
        if any(
            math.hypot(
                item["forward_m"] - existing["forward_m"],
                item["left_m"] - existing["left_m"],
            )
            < float(min_spacing_m)
            for existing in selected
        ):
            continue
        selected.append(item)
    return selected


def build_astra_waypoint_grid(
    observed_mask,
    occupied_mask,
    *,
    size=ASTRA_WAYPOINT_GRID_SIZE,
    range_m=ASTRA_WAYPOINT_RANGE_M,
    robot_radius_m=ASTRA_WAYPOINT_ROBOT_RADIUS_M,
    min_range_m=ASTRA_WAYPOINT_MIN_RANGE_M,
    max_range_m=ASTRA_WAYPOINT_MAX_RANGE_M,
):
    """Build Astra's connected navigation grid from fused observations."""
    size = int(size)
    if (
        size < 64
        or observed_mask.shape[:2] != (size, size)
        or occupied_mask.shape[:2] != (size, size)
    ):
        raise ValueError("Astra waypoint masks must match the grid size")
    observed = np.asarray(observed_mask, dtype=bool).copy()
    occupied = np.asarray(occupied_mask, dtype=bool).copy()
    center = size // 2
    # Astra always seeds visibility at the robot.  Fused road evidence can
    # start at 0.35-0.50 m, so keep this seed compatible with the shared
    # Go2 sensor placement.
    observed[center, center] = True
    observed &= ~occupied
    # Astra draws one visibility ray from the robot to every unique observed
    # return.  Apply that exact closure to the fused evidence mask so the
    # 0.35 m panorama-road annulus connects to the robot instead of remaining
    # an isolated ring.  Occupied cells are removed after rasterization.
    observed_rows, observed_cols = np.nonzero(observed)
    if len(observed_rows):
        ray_mask = np.zeros((size, size), dtype=np.uint8)
        ray_mask[center, center] = 1
        endpoints = np.unique(
            np.column_stack((observed_rows, observed_cols)),
            axis=0,
        )
        for row, col in endpoints:
            cv2.line(
                ray_mask,
                (center, center),
                (int(col), int(row)),
                1,
                1,
                cv2.LINE_8,
            )
        observed |= ray_mask.astype(bool)
        observed &= ~occupied

    resolution = float(range_m) / float(size)
    half_range = float(range_m) / 2.0
    if np.any(occupied):
        clearance = (
            cv2.distanceTransform(
                (~occupied).astype(np.uint8),
                cv2.DIST_L2,
                5,
            )
            * resolution
        )
    else:
        clearance = np.full(
            (size, size),
            half_range,
            dtype=np.float32,
        )

    count, labels = cv2.connectedComponents(
        observed.astype(np.uint8),
        connectivity=4,
    )
    connected = np.zeros_like(observed, dtype=bool)
    if count > 1:
        component = int(labels[center, center])
        if component <= 0:
            y0 = max(0, center - 7)
            y1 = min(size, center + 8)
            x0 = max(0, center - 7)
            x1 = min(size, center + 8)
            nearby = labels[y0:y1, x0:x1]
            nonzero = nearby[nearby > 0]
            if nonzero.size:
                component = int(
                    np.bincount(nonzero).argmax()
                )
        if component > 0:
            connected = labels == component

    rows, cols = np.indices((size, size), dtype=np.float64)
    pixels_per_m = float(size) / float(range_m)
    forward = (float(center) - rows) / pixels_per_m
    left = (float(center) - cols) / pixels_per_m
    radial = np.hypot(forward, left)
    navigable = (
        connected
        & (clearance >= float(robot_radius_m))
        & (radial >= float(min_range_m))
        & (radial <= float(max_range_m))
    )
    return {
        "size": size,
        "range_m": float(range_m),
        "resolution_m": resolution,
        "origin_forward_m": -half_range,
        "origin_left_m": -half_range,
        "observed": observed,
        "occupied": occupied,
        "clearance": clearance,
        "connected": connected,
        "navigable": navigable,
        "center_cell": (center, center),
        "min_range_m": float(min_range_m),
        "max_range_m": float(max_range_m),
        "robot_radius_m": float(robot_radius_m),
    }


def build_astra_cluster_candidates(
    grid,
    free_score,
    source_masks,
    *,
    cluster_count=ASTRA_WAYPOINT_CLUSTER_COUNT,
    cluster_iterations=ASTRA_WAYPOINT_CLUSTER_ITERATIONS,
    cluster_seed=ASTRA_WAYPOINT_CLUSTER_SEED,
    min_spacing_m=ASTRA_WAYPOINT_MIN_SPACING_M,
    min_range_m=ASTRA_WAYPOINT_MIN_RANGE_M,
    max_range_m=ASTRA_WAYPOINT_MAX_RANGE_M,
    max_candidates=12,
):
    """Cluster Astra's navigable grid directly into ``g1..gN`` waypoints."""
    size = int(grid["size"])
    range_m = float(grid["range_m"])
    pixels_per_m = float(size) / range_m
    center = size // 2
    rows, cols = np.nonzero(grid["navigable"])
    if not len(rows) or int(cluster_count) <= 0:
        return []
    forward_values = (float(center) - rows.astype(np.float64)) / pixels_per_m
    left_values = (float(center) - cols.astype(np.float64)) / pixels_per_m
    navigable_xy = np.column_stack((forward_values, left_values))
    centers, _, counts = _kmeans_pp(
        navigable_xy,
        int(cluster_count),
        seed=int(cluster_seed),
        iterations=int(cluster_iterations),
    )
    kept = []
    for order in np.argsort(-counts, kind="stable"):
        forward = float(centers[order, 0])
        left = float(centers[order, 1])
        radius = math.hypot(forward, left)
        row = int(round(center - forward * pixels_per_m))
        col = int(round(center - left * pixels_per_m))
        if not (
            float(min_range_m) <= radius <= float(max_range_m)
            and 0 <= row < size
            and 0 <= col < size
            and grid["connected"][row, col]
            and grid["clearance"][row, col]
            >= float(grid.get(
                "robot_radius_m",
                ASTRA_WAYPOINT_ROBOT_RADIUS_M,
            ))
        ):
            continue
        if any(
            math.hypot(forward - old_forward, left - old_left)
            < float(min_spacing_m)
            for _, _, old_forward, old_left, _, _ in kept
        ):
            continue
        kept.append(
            (
                int(counts[order]),
                (row, col),
                forward,
                left,
                radius,
                float(grid["clearance"][row, col]),
            )
        )
        if len(kept) >= max(1, int(max_candidates)):
            break
    if not kept:
        return []

    # Astra orders waypoint labels by their left-to-right appearance on the
    # top-down panel, while retaining the left-positive bearing convention.
    ordered = []
    for cluster_size, cell, forward, left, radius, clearance in kept:
        bearing = math.degrees(math.atan2(left, forward))
        ordered.append(
            (
                (180.0 - bearing) % 360.0,
                cluster_size,
                cell,
                forward,
                left,
                radius,
                clearance,
                bearing,
            )
        )
    ordered.sort(key=lambda item: item[0])

    def support(mask, row, col):
        y0 = max(0, row - 1)
        y1 = min(size, row + 2)
        x0 = max(0, col - 1)
        x1 = min(size, col + 2)
        return round(float(mask[y0:y1, x0:x1].mean()), 3)

    candidates = []
    for index, (
        _,
        cluster_size,
        (row, col),
        forward,
        left,
        radius,
        clearance,
        bearing,
    ) in enumerate(ordered, start=1):
        candidates.append(
            {
                "id": index,
                "label": "g%d" % index,
                "forward_m": round(forward, 3),
                "left_m": round(left, 3),
                "radius_m": round(radius, 3),
                "bearing_deg": round(bearing, 2),
                "direction": _direction_label(math.radians(bearing)),
                "clearance_m": round(clearance, 3),
                "fusion_confidence": round(
                    float(np.clip(free_score[row, col], 0.0, 1.0)),
                    3,
                ),
                "fused_bev_pixel": [int(col), int(row)],
                "fused_bev_x": round(
                    float(col) / float(size - 1),
                    6,
                ),
                "fused_bev_y": round(
                    float(row) / float(size - 1),
                    6,
                ),
                "candidate_source": "astra_kmeans",
                "astra_cluster_count": int(cluster_size),
                "local_bev_support": support(
                    source_masks["local_bev"],
                    row,
                    col,
                ),
                "lidar_support": support(
                    source_masks["lidar_ground"],
                    row,
                    col,
                ),
                "panorama_visual_support": support(
                    source_masks["panorama_visual"],
                    row,
                    col,
                ),
            }
        )
    return candidates


class AstraCandidateStabilizer:
    """Keep current-frame Astra candidates visually stable while stationary.

    Candidate generation remains Astra's deterministic K-means++.  This layer
    only protects the displayed point once it has already been generated.  A
    held point is never trusted blindly: it must still be a navigable cell in
    the current Astra grid (including the global-BEV obstacle gate).  Motion
    or a safety-mask change immediately returns to the current-frame result.
    """

    def __init__(
        self,
        *,
        max_candidates=ASTRA_WAYPOINT_CLUSTER_COUNT,
        match_radius_m=0.45,
        hold_seconds=8.0,
        confirm_frames=4,
        pending_ttl_seconds=0.60,
    ):
        self.max_candidates = max(1, int(max_candidates))
        self.match_radius_m = max(0.05, float(match_radius_m))
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.confirm_frames = max(1, int(confirm_frames))
        self.pending_ttl_seconds = max(
            0.10,
            float(pending_ttl_seconds),
        )
        self._tracks = {}
        self._pending = []
        self._cold_start = True

    def reset(self):
        self._tracks = {}
        self._pending = []
        self._cold_start = True

    @staticmethod
    def _candidate_copy(candidate):
        col, row = candidate["fused_bev_pixel"]
        result = dict(candidate)
        result["fused_bev_pixel"] = [int(col), int(row)]
        result["forward_m"] = float(candidate["forward_m"])
        result["left_m"] = float(candidate["left_m"])
        result["radius_m"] = float(
            candidate.get(
                "radius_m",
                math.hypot(
                    result["forward_m"],
                    result["left_m"],
                ),
            )
        )
        result["bearing_deg"] = float(
            candidate.get(
                "bearing_deg",
                math.degrees(
                    math.atan2(
                        result["left_m"],
                        result["forward_m"],
                    )
                ),
            )
        )
        return result

    @staticmethod
    def _allowed(mask, candidate):
        col, row = candidate["fused_bev_pixel"]
        if mask is None:
            return False
        if not 0 <= row < mask.shape[0]:
            return False
        if not 0 <= col < mask.shape[1]:
            return False
        return bool(mask[row, col])

    def _snap_to_road(
        self,
        result,
        candidate,
        allowed_mask,
        required_mask,
    ):
        """Move an edge anchor to the nearest still-safe road cell."""
        if allowed_mask is None or required_mask is None:
            return None
        try:
            size = int(result["size"])
            range_m = float(result["range_m"])
            col, row = (
                int(candidate["fused_bev_pixel"][0]),
                int(candidate["fused_bev_pixel"][1]),
            )
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ):
            return None
        if (
            size != allowed_mask.shape[0]
            or size != allowed_mask.shape[1]
            or size != required_mask.shape[0]
            or size != required_mask.shape[1]
            or range_m <= 0.0
        ):
            return None
        pixels_per_m = float(size) / range_m
        radius_px = max(
            1,
            int(math.ceil(self.match_radius_m * pixels_per_m)),
        )
        row0 = max(0, row - radius_px)
        row1 = min(size, row + radius_px + 1)
        col0 = max(0, col - radius_px)
        col1 = min(size, col + radius_px + 1)
        support = (
            np.asarray(allowed_mask, dtype=bool)
            & np.asarray(required_mask, dtype=bool)
        )[row0:row1, col0:col1]
        local_rows, local_columns = np.nonzero(support)
        if not len(local_rows):
            return None
        rows = local_rows + row0
        columns = local_columns + col0
        distance_sq = (
            (rows - row) ** 2 + (columns - col) ** 2
        )
        nearest = int(np.argmin(distance_sq))
        snapped_row = int(rows[nearest])
        snapped_col = int(columns[nearest])
        if (
            float(distance_sq[nearest])
            > (radius_px * radius_px)
        ):
            return None
        item = self._candidate_copy(candidate)
        center = float(size // 2)
        item["fused_bev_pixel"] = [snapped_col, snapped_row]
        item["forward_m"] = round(
            (center - float(snapped_row)) / pixels_per_m,
            3,
        )
        item["left_m"] = round(
            (center - float(snapped_col)) / pixels_per_m,
            3,
        )
        item["radius_m"] = round(
            math.hypot(item["forward_m"], item["left_m"]),
            3,
        )
        item["bearing_deg"] = round(
            math.degrees(
                math.atan2(
                    item["left_m"],
                    item["forward_m"],
                )
            ),
            2,
        )
        item["fused_bev_x"] = round(
            float(snapped_col) / float(size - 1),
            6,
        )
        item["fused_bev_y"] = round(
            float(snapped_row) / float(size - 1),
            6,
        )
        return item

    def _renumber_current(self, candidates):
        output = []
        for index, candidate in enumerate(
            candidates[: self.max_candidates],
            start=1,
        ):
            item = self._candidate_copy(candidate)
            item["id"] = index
            item["label"] = "g%d" % index
            item["candidate_source"] = "astra_kmeans"
            output.append(item)
        return output

    def _next_free_id(self, used):
        for candidate_id in range(1, self.max_candidates + 1):
            if candidate_id not in used:
                return candidate_id
        return None

    @staticmethod
    def _set_track_metadata(
        item,
        *,
        state,
        held=False,
        held_age_s=0.0,
        match_distance_m=0.0,
    ):
        item["candidate_source"] = "astra_kmeans"
        item["stabilized"] = True
        item["stability_state"] = state
        item["held"] = bool(held)
        item["held_age_s"] = round(max(0.0, held_age_s), 3)
        item["track_match_distance_m"] = round(
            max(0.0, match_distance_m),
            3,
        )
        return item

    def update(
        self,
        result,
        candidates,
        allowed_mask,
        now_s,
        *,
        moving=False,
        required_mask=None,
        stability_mask=None,
        safety_grace_frames=2,
    ):
        """Return a stable, still-current candidate list for one frame.

        ``allowed_mask`` is the strict current candidate gate.  The optional
        ``stability_mask`` is the cleaned current road/obstacle gate used only
        to hold an existing anchor across a transient raw-LiDAR return.  It
        never admits a candidate outside ``required_mask`` and never creates a
        new candidate.  Without ``stability_mask`` the strict gate is used.
        """
        now_s = float(now_s)
        grace_frames = max(1, int(safety_grace_frames))
        stability_allowed_mask = (
            allowed_mask
            if stability_mask is None
            else stability_mask
        )

        def anchor_supported(candidate):
            return bool(
                self._allowed(allowed_mask, candidate)
                or self._allowed(stability_allowed_mask, candidate)
            )

        current = []
        for candidate in candidates or []:
            try:
                item = self._candidate_copy(candidate)
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if (
                self._allowed(allowed_mask, item)
                and (
                    required_mask is None
                    or self._allowed(required_mask, item)
                )
            ):
                current.append(item)
        current = current[: self.max_candidates]

        if moving:
            self._tracks = {}
            self._pending = []
            self._cold_start = True
            output = self._renumber_current(current)
            for index, item in enumerate(output, 1):
                item["id"] = index
                item["label"] = "g%d" % index
                item["candidate_source"] = "astra_kmeans"
                item["stabilized"] = False
                item["stability_state"] = "moving_current_frame"
                item["held"] = False
            result["candidate_stability"] = {
                "mode": "reset_while_moving",
                "active_count": len(output),
                "matched_count": 0,
                "held_count": 0,
                "new_count": 0,
                "pending_count": 0,
                "safety_grace_count": 0,
                "match_radius_m": self.match_radius_m,
                "hold_seconds": self.hold_seconds,
                "confirm_frames": self.confirm_frames,
            }
            return output

        if allowed_mask is None:
            self.reset()
            output = self._renumber_current(current)
            for item in output:
                item["stabilized"] = False
                item["stability_state"] = "safety_mask_unavailable"
                item["held"] = False
            result["candidate_stability"] = {
                "mode": "fail_closed_without_safety_mask",
                "active_count": len(output),
                "matched_count": 0,
                "held_count": 0,
                "new_count": 0,
                "pending_count": 0,
                "safety_grace_count": 0,
                "match_radius_m": self.match_radius_m,
                "hold_seconds": self.hold_seconds,
                "confirm_frames": self.confirm_frames,
            }
            return output

        if self._cold_start and not self._tracks:
            self._pending = []
            self._cold_start = False
            output = self._renumber_current(current)
            for item in output:
                candidate_id = int(item["id"])
                item["id"] = candidate_id
                item["label"] = "g%d" % candidate_id
                self._tracks[candidate_id] = {
                    "candidate": dict(item),
                    "last_seen_s": now_s,
                    "miss_count": 0,
                    "safety_miss_count": 0,
                }
                self._set_track_metadata(
                    item,
                    state="seeded",
                )
            result["candidate_stability"] = {
                "mode": "stationary_anchor_tracks",
                "active_count": len(output),
                "matched_count": 0,
                "held_count": 0,
                "new_count": len(output),
                "pending_count": 0,
                "safety_grace_count": 0,
                "match_radius_m": self.match_radius_m,
                "hold_seconds": self.hold_seconds,
                "confirm_frames": self.confirm_frames,
            }
            return output

        pairs = []
        for candidate_index, candidate in enumerate(current):
            for track_id, track in self._tracks.items():
                anchor = track["candidate"]
                if (
                    required_mask is not None
                    and not self._allowed(required_mask, anchor)
                ):
                    continue
                if not anchor_supported(anchor):
                    continue
                distance = math.hypot(
                    candidate["forward_m"] - anchor["forward_m"],
                    candidate["left_m"] - anchor["left_m"],
                )
                if distance <= self.match_radius_m:
                    pairs.append(
                        (
                            distance,
                            int(track_id),
                            int(candidate_index),
                        )
                    )
        pairs.sort()
        matched_tracks = {}
        matched_current = set()
        for distance, track_id, candidate_index in pairs:
            if track_id in matched_tracks:
                continue
            if candidate_index in matched_current:
                continue
            matched_tracks[track_id] = (
                candidate_index,
                distance,
            )
            matched_current.add(candidate_index)

        output_by_id = {}
        removed_off_road_count = 0
        removed_safety_count = 0
        removed_stale_count = 0
        road_snapped_count = 0
        for track_id, track in list(self._tracks.items()):
            anchor = track["candidate"]
            road_snapped = False
            if (
                required_mask is not None
                and not self._allowed(required_mask, anchor)
            ):
                snapped = self._snap_to_road(
                    result,
                    anchor,
                    allowed_mask,
                    required_mask,
                )
                if snapped is None:
                    del self._tracks[track_id]
                    removed_off_road_count += 1
                    continue
                anchor = snapped
                track["candidate"] = dict(snapped)
                road_snapped = True
                road_snapped_count += 1
            safety_allowed = self._allowed(
                allowed_mask,
                anchor,
            )
            if not safety_allowed:
                stability_allowed = self._allowed(
                    stability_allowed_mask,
                    anchor,
                )
                track["safety_miss_count"] = int(
                    track.get("safety_miss_count", 0)
                ) + 1
                if stability_allowed:
                    track["safety_miss_count"] = 0
                elif track["safety_miss_count"] >= grace_frames:
                    del self._tracks[track_id]
                    removed_safety_count += 1
                    continue
            else:
                stability_allowed = True
                track["safety_miss_count"] = 0
            match = matched_tracks.get(track_id)
            if match is not None:
                candidate_index, distance = match
                current_item = current[candidate_index]
                item = dict(anchor)
                for key in (
                    "fusion_confidence",
                    "astra_cluster_count",
                    "local_bev_support",
                    "lidar_support",
                    "panorama_visual_support",
                ):
                    if key in current_item:
                        item[key] = current_item[key]
                item["id"] = int(track_id)
                item["label"] = "g%d" % int(track_id)
                self._set_track_metadata(
                    item,
                    state="matched_anchor",
                    match_distance_m=distance,
                )
                track["candidate"] = dict(item)
                track["last_seen_s"] = now_s
                track["miss_count"] = 0
                track["safety_miss_count"] = 0
                output_by_id[int(track_id)] = item
                continue

            age_s = max(0.0, now_s - float(track["last_seen_s"]))
            if age_s > self.hold_seconds:
                del self._tracks[track_id]
                removed_stale_count += 1
                continue
            item = dict(anchor)
            item["id"] = int(track_id)
            item["label"] = "g%d" % int(track_id)
            track["miss_count"] = int(track.get("miss_count", 0)) + 1
            self._set_track_metadata(
                item,
                state=(
                    "road_snapped"
                    if road_snapped
                    else (
                        "held_current_safe"
                        if safety_allowed
                        else (
                            "held_stable_evidence"
                            if stability_allowed
                            else "held_safety_grace"
                        )
                    )
                ),
                held=not road_snapped,
                held_age_s=age_s,
            )
            if road_snapped:
                item["road_snapped"] = True
            track["candidate"] = dict(item)
            output_by_id[int(track_id)] = item

        # A newly introduced cluster must survive consecutive current frames
        # before it is displayed.  This removes one-frame K-means noise while
        # preserving real newly opened branches.
        matched_pending = set()
        next_pending = []
        for candidate_index, candidate in enumerate(current):
            if candidate_index in matched_current:
                continue
            if any(
                math.hypot(
                    candidate["forward_m"] - item["forward_m"],
                    candidate["left_m"] - item["left_m"],
                )
                <= self.match_radius_m
                for item in output_by_id.values()
            ):
                continue
            best_index = None
            best_distance = None
            for index, record in enumerate(self._pending):
                if index in matched_pending:
                    continue
                anchor = record["candidate"]
                if (
                    required_mask is not None
                    and not self._allowed(required_mask, anchor)
                ):
                    continue
                if not self._allowed(allowed_mask, anchor):
                    continue
                distance = math.hypot(
                    candidate["forward_m"] - anchor["forward_m"],
                    candidate["left_m"] - anchor["left_m"],
                )
                if distance > self.match_radius_m:
                    continue
                if best_distance is None or distance < best_distance:
                    best_index = index
                    best_distance = distance
            if best_index is None:
                next_pending.append(
                    {
                        "candidate": dict(candidate),
                        "seen_count": 1,
                        "last_seen_s": now_s,
                    }
                )
                continue
            matched_pending.add(best_index)
            record = self._pending[best_index]
            record["seen_count"] = int(record["seen_count"]) + 1
            record["last_seen_s"] = now_s
            promoted = False
            if (
                record["seen_count"] >= self.confirm_frames
                and len(output_by_id) < self.max_candidates
            ):
                used_ids = set(output_by_id)
                candidate_id = self._next_free_id(used_ids)
                if candidate_id is not None:
                    item = self._candidate_copy(record["candidate"])
                    item["id"] = candidate_id
                    item["label"] = "g%d" % candidate_id
                    self._set_track_metadata(
                        item,
                        state="confirmed_new",
                        match_distance_m=float(best_distance or 0.0),
                    )
                    self._tracks[candidate_id] = {
                        "candidate": dict(item),
                        "last_seen_s": now_s,
                        "miss_count": 0,
                        "safety_miss_count": 0,
                    }
                    output_by_id[candidate_id] = item
                    promoted = True
            if not promoted:
                next_pending.append(record)

        # Only consecutive fresh proposals survive.  An interrupted one-frame
        # K-means proposal therefore cannot pop into the overlay later.
        self._pending = [
            record
            for record in next_pending
            if now_s - float(record["last_seen_s"])
            <= self.pending_ttl_seconds
        ]

        output = [
            output_by_id[candidate_id]
            for candidate_id in sorted(output_by_id)
        ]
        held_count = sum(
            1 for item in output if item.get("held", False)
        )
        safety_grace_count = sum(
            1
            for item in output
            if item.get("stability_state") == "held_safety_grace"
        )
        stable_safety_hold_count = sum(
            1
            for item in output
            if item.get("stability_state") == "held_stable_evidence"
        )
        result["candidate_stability"] = {
            "mode": "stationary_anchor_tracks",
            "active_count": len(output),
            "matched_count": sum(
                1
                for item in output
                if item.get("stability_state") == "matched_anchor"
            ),
            "held_count": held_count,
            "new_count": sum(
                1
                for item in output
                if item.get("stability_state") == "confirmed_new"
            ),
            "pending_count": len(self._pending),
            "safety_grace_count": safety_grace_count,
            "stable_safety_hold_count": stable_safety_hold_count,
            "removed_off_road_count": removed_off_road_count,
            "removed_safety_count": removed_safety_count,
            "removed_stale_count": removed_stale_count,
            "road_snapped_count": road_snapped_count,
            "match_radius_m": self.match_radius_m,
            "hold_seconds": self.hold_seconds,
            "confirm_frames": self.confirm_frames,
        }
        return output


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
    cluster_count=10,
    cluster_iterations=64,
    cluster_seed=42,
    cluster_bonus=0.50,
):
    """Sample one sparse representative per surrounding reachable sector.

    This follows the HSGM candidate strategy: derive the safe free-space
    component first, then sample every reachable point in distance/clearance
    space.  The earlier ray-based method required an entire radial segment
    from the robot to remain clear, which rejects reachable positions around
    corners and in cluttered rooms even though the local BEV component is
    connected.
    """
    sector_count = fused_direction_sector_count(max_region_width_deg)
    sector_width_deg = 360.0 / float(sector_count)
    # Keep local waypoints comfortably inside SCAN's 5 m planning horizon and
    # close enough that one replan does not make the dog commit to a long
    # route and then reverse when new LiDAR evidence arrives.
    desired_radius = min(max_range_m, 2.8)
    pixels_per_m = float(size) / float(range_m)
    center = size // 2
    cluster_centers = _navigable_cluster_centers(
        component,
        clearance_m,
        free_score,
        size=size,
        range_m=range_m,
        min_range_m=min_range_m,
        max_range_m=max_range_m,
        required_clearance_m=required_clearance_m,
        cluster_count=cluster_count,
        cluster_iterations=cluster_iterations,
        cluster_seed=cluster_seed,
        min_spacing_m=min_spacing_m,
    )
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
    # Astra's K-means++ centers capture where the navigable road is densest.
    # Use their radial preference only; bearing coverage stays owned by the
    # fixed sectors so a cluster cannot pull a representative onto a sector
    # boundary and create a large angular gap.
    cluster_radii_by_sector = {}
    for cluster in cluster_centers:
        bearing = math.radians(float(cluster["bearing_deg"]))
        sector = int(
            math.floor(
                (bearing + math.pi)
                / (2.0 * math.pi)
                * float(sector_count)
            )
        ) % sector_count
        cluster_radii_by_sector.setdefault(sector, []).append(
            (
                float(cluster["radius_m"]),
                max(1, int(cluster.get("cluster_count", 1))),
            )
        )
    for sector, cluster_radii in cluster_radii_by_sector.items():
        total_weight = float(
            sum(weight for _, weight in cluster_radii)
        )
        if total_weight <= 0.0:
            continue
        preferred_radius = sum(
            radius * weight for radius, weight in cluster_radii
        ) / total_weight
        sector_mask = sectors == sector
        if not np.any(sector_mask):
            continue
        # Quantize the radial band to 10 cm so pixel-discretization at the
        # same range cannot bias a candidate sideways and widen the angular
        # gap between fixed sectors.
        preferred_band = round(preferred_radius / 0.10) * 0.10
        quantized_radii = (
            np.round(radii[sector_mask] / 0.10) * 0.10
        )
        scores[sector_mask] += (
            float(cluster_bonus)
            * np.clip(
                1.0
                - np.abs(quantized_radii - preferred_band),
                0.0,
                1.0,
            )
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
                    # Stable IDs follow the fixed direction sector, so
                    # adding or dropping another direction never renumbers
                    # this point.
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
        if cluster_centers:
            nearest_cluster = min(
                cluster_centers,
                key=lambda cluster: math.hypot(
                    float(item["forward_m"])
                    - float(cluster["forward_m"]),
                    float(item["left_m"])
                    - float(cluster["left_m"]),
                ),
            )
            item["astra_kmeans_guided"] = True
            item["astra_cluster_center_distance_m"] = round(
                math.hypot(
                    float(item["forward_m"])
                    - float(nearest_cluster["forward_m"]),
                    float(item["left_m"])
                    - float(nearest_cluster["left_m"]),
                ),
                3,
            )
            item["astra_cluster_points"] = int(
                nearest_cluster["cluster_count"]
            )
        else:
            item["astra_kmeans_guided"] = False
        selected_candidates.append(item)
        selected_sectors.add(sector)
        if len(selected_candidates) >= max_candidates:
            break
    return sorted(
        selected_candidates,
        key=lambda item: float(item["bearing_deg"]),
    )


def aggregate_candidates_by_branch(
    component,
    candidates,
    *,
    size,
    range_m,
    robot_separation_radius_m=0.80,
    branch_probe_outer_radius_m=1.10,
    open_branch_min_span_deg=120.0,
    branch_assignment_max_angle_deg=10.0,
    duplicate_bearing_deg=12.0,
    max_candidates=12,
    return_details=False,
):
    """Cluster sector proposals by the actual opening beside the robot.

    Fixed sectors remain the proposal source.  A narrow annulus around the
    robot identifies the openings that are physically available before paths
    reconnect farther away.  A narrow opening gets one representative even if
    several sectors sampled it; a wide/open opening keeps each sector because
    it represents several true directions rather than one branch.
    """
    items = [dict(item) for item in (candidates or [])]

    def result_payload(selected, same_pairs=()):
        selected = sorted(
            selected,
            key=lambda item: float(item.get("bearing_deg", 0.0)),
        )
        if not return_details:
            return selected
        selected_ids = [
            int(item["id"])
            for item in selected
            if "id" in item
        ]
        return selected, {
            "selected_ids": selected_ids,
            "same_branch_pairs": [
                [int(first), int(second)]
                for first, second in same_pairs
            ],
        }

    if len(items) < 2 or component is None:
        return result_payload(items)
    try:
        size = int(size)
        range_m = float(range_m)
        separation = max(0.1, float(robot_separation_radius_m))
        outer_radius = max(
            separation + 0.1,
            float(branch_probe_outer_radius_m),
        )
        open_span = min(
            359.0,
            max(30.0, float(open_branch_min_span_deg)),
        )
        assignment_angle = min(
            45.0,
            max(
                1.0,
                float(branch_assignment_max_angle_deg),
            ),
        )
        duplicate_bearing = min(
            45.0,
            max(1.0, float(duplicate_bearing_deg)),
        )
        max_candidates = max(1, int(max_candidates))
    except (TypeError, ValueError):
        return result_payload(items)
    if (
        component.shape[:2] != (size, size)
        or range_m <= 1e-6
        or not math.isfinite(separation)
        or not math.isfinite(outer_radius)
        or not math.isfinite(open_span)
        or not math.isfinite(assignment_angle)
        or not math.isfinite(duplicate_bearing)
    ):
        return result_payload(items)

    center = size // 2
    pixels_per_m = float(size) / range_m
    yy, xx = np.indices((size, size), dtype=np.float32)
    radius_m = np.hypot(
        xx - float(center),
        yy - float(center),
    ) / pixels_per_m
    annulus_mask = (
        component.astype(bool)
        & (radius_m >= separation)
        & (radius_m <= outer_radius)
    )
    ring_mask = cv2.morphologyEx(
        annulus_mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((5, 5), dtype=np.uint8),
    ).astype(bool) & annulus_mask
    component_count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            ring_mask.astype(np.uint8),
            8,
        )
    )
    branches = []
    for label in range(1, component_count):
        if int(stats[label, cv2.CC_STAT_AREA]) < 6:
            continue
        branch_y, branch_x = np.nonzero(labels == label)
        angles = (
            np.degrees(
                np.arctan2(
                    (float(center) - branch_x) / pixels_per_m,
                    (float(center) - branch_y) / pixels_per_m,
                )
            )
            % 360.0
        )
        angle_bins = np.zeros(360, dtype=bool)
        angle_bins[
            angles.astype(np.int32) % 360
        ] = True
        repeated_bins = np.concatenate(
            (angle_bins, angle_bins)
        )
        largest_gap = 0
        current_gap = 0
        for occupied in repeated_bins:
            if occupied:
                current_gap = 0
            else:
                current_gap += 1
                largest_gap = max(largest_gap, current_gap)
        span_deg = 360.0 - min(largest_gap, 359)
        branches.append(
            {
                "id": label,
                "angle_bins": angle_bins,
                "span_deg": span_deg,
            }
        )
    if not branches:
        return result_payload(items)

    source_priority = {
        "fused_local_bev": 0,
        "hsgm_global_bev_fallback": 1,
        "panorama_ground_fallback": 2,
    }
    desired_radius = min(float(range_m) / 2.0, 2.8)

    def branch_score(item):
        try:
            clearance = float(item.get("clearance_m", 0.0))
            radius = float(
                item.get(
                    "radius_m",
                    math.hypot(
                        float(item.get("forward_m", 0.0)),
                        float(item.get("left_m", 0.0)),
                    ),
                )
            )
            sector = int(item.get("sampling_sector", 0))
        except (TypeError, ValueError):
            clearance = 0.0
            radius = desired_radius
            sector = 0
        return (
            0
            if item.get("position_locked")
            else (1 if item.get("stabilized") else 2),
            source_priority.get(
                str(item.get("candidate_source", "")),
                3,
            ),
            abs(radius - desired_radius),
            -clearance,
            sector,
        )

    def nearest_branch(bearing_deg):
        nearest = None
        nearest_distance = math.inf
        for branch in branches:
            occupied = np.flatnonzero(branch["angle_bins"])
            if occupied.size == 0:
                continue
            angular_distance = float(
                np.min(
                    np.abs(
                        (occupied - float(bearing_deg) + 180.0)
                        % 360.0
                        - 180.0
                    )
                )
            )
            if angular_distance < nearest_distance:
                nearest = branch
                nearest_distance = angular_distance
        if nearest_distance <= assignment_angle:
            return nearest
        return None

    grouped = {}
    unassigned = []
    for item in items:
        try:
            u, v = (
                int(value)
                for value in item["fused_bev_pixel"]
            )
            sector = int(item["sampling_sector"])
            bearing = float(item["bearing_deg"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= u < size and 0 <= v < size):
            continue
        label = int(labels[v, u])
        branch = (
            next(
                (
                    value
                    for value in branches
                    if value["id"] == label
                ),
                None,
            )
            if label > 0
            else None
        )
        if branch is None:
            branch = nearest_branch(bearing)
        if branch is None:
            unassigned.append(item)
            continue
        if branch["span_deg"] >= open_span:
            key = ("open", branch["id"], sector)
        else:
            key = ("branch", branch["id"])
        grouped.setdefault(key, []).append(item)

    selected = [
        min(branch_items, key=branch_score)
        for branch_items in grouped.values()
    ]
    selected.extend(unassigned)
    direction_clusters = []
    for item in sorted(selected, key=branch_score):
        try:
            bearing = float(item["bearing_deg"])
        except (KeyError, TypeError, ValueError):
            direction_clusters.append([item])
            continue
        selected_cluster = None
        for cluster in direction_clusters:
            if all(
                abs(
                    (
                        bearing
                        - float(member["bearing_deg"])
                        + 180.0
                    )
                    % 360.0
                    - 180.0
                )
                <= duplicate_bearing
                for member in cluster
            ):
                selected_cluster = cluster
                break
        if selected_cluster is None:
            direction_clusters.append([item])
        else:
            selected_cluster.append(item)
    selected = [
        min(cluster, key=branch_score)
        for cluster in direction_clusters
    ]
    if len(selected) > max_candidates:
        selected = sorted(
            selected,
            key=branch_score,
        )[:max_candidates]
    same_pairs = []
    for key, branch_items in grouped.items():
        if key[0] != "branch":
            continue
        candidate_ids = sorted(
            int(item["id"])
            for item in branch_items
            if "id" in item
        )
        for first_index, first in enumerate(candidate_ids):
            for second in candidate_ids[first_index + 1:]:
                same_pairs.append((first, second))
    for cluster in direction_clusters:
        candidate_ids = sorted(
            int(item["id"])
            for item in cluster
            if "id" in item
        )
        for first_index, first in enumerate(candidate_ids):
            for second in candidate_ids[first_index + 1:]:
                same_pairs.append((first, second))
    same_pairs = sorted(set(same_pairs))
    return result_payload(selected, same_pairs)


class FusedBranchStabilizer:
    """Add frame hysteresis to real-branch duplicate suppression."""

    def __init__(
        self,
        confirm_frames=1,
        release_frames=4,
        retention_frames=8,
    ):
        self.confirm_frames = max(1, int(confirm_frames))
        self.release_frames = max(1, int(release_frames))
        self.retention_frames = max(
            self.release_frames,
            int(retention_frames),
        )
        self._pairs = {}
        self._visible_ids = set()

    def reset(self):
        self._pairs = {}
        self._visible_ids = set()

    @staticmethod
    def _pair_key(first, second):
        return (
            (int(first), int(second))
            if int(first) < int(second)
            else (int(second), int(first))
        )

    def update(
        self,
        candidates,
        stateless_selected,
        same_branch_pairs,
        *,
        max_candidates=12,
    ):
        items = [dict(item) for item in (candidates or [])]
        by_id = {
            int(item["id"]): item
            for item in items
            if "id" in item
        }
        active_ids = sorted(by_id)
        stateless_rank = {
            int(item["id"]): index
            for index, item in enumerate(stateless_selected or [])
            if "id" in item
        }
        current_same = {
            self._pair_key(first, second)
            for first, second in same_branch_pairs or []
            if int(first) in by_id and int(second) in by_id
        }

        next_pairs = {}
        for index, first in enumerate(active_ids):
            for second in active_ids[index + 1:]:
                key = self._pair_key(first, second)
                previous = self._pairs.get(key)
                if previous is None:
                    previous = {
                        "same": bool(key in current_same),
                        "same_frames": 0,
                        "different_frames": 0,
                    }
                current_is_same = key in current_same
                if current_is_same:
                    same_frames = min(
                        self.confirm_frames,
                        int(previous["same_frames"]) + 1,
                    )
                    different_frames = 0
                else:
                    same_frames = 0
                    different_frames = min(
                        self.release_frames,
                        int(previous["different_frames"]) + 1,
                    )
                is_same = bool(previous["same"])
                if not is_same and same_frames >= self.confirm_frames:
                    is_same = True
                elif (
                    is_same
                    and different_frames >= self.release_frames
                ):
                    is_same = False
                next_pairs[key] = {
                    "same": is_same,
                    "same_frames": same_frames,
                    "different_frames": different_frames,
                    "missing_frames": 0,
                }
        for key, previous in self._pairs.items():
            if key in next_pairs:
                continue
            missing_frames = int(
                previous.get("missing_frames", 0)
            ) + 1
            if missing_frames < self.retention_frames:
                retained = dict(previous)
                retained["missing_frames"] = missing_frames
                next_pairs[key] = retained
        self._pairs = next_pairs

        parent = {candidate_id: candidate_id for candidate_id in active_ids}

        def find(value):
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(first, second):
            first_root = find(first)
            second_root = find(second)
            if first_root != second_root:
                parent[second_root] = first_root

        active_same_pairs = []
        for index, first in enumerate(active_ids):
            for second in active_ids[index + 1:]:
                key = self._pair_key(first, second)
                state = self._pairs.get(key)
                if state is not None and state["same"]:
                    union(first, second)
                    active_same_pairs.append([first, second])

        groups = {}
        for candidate_id in active_ids:
            groups.setdefault(find(candidate_id), []).append(candidate_id)

        selected_ids = []
        for group_ids in groups.values():
            previous_visible = [
                candidate_id
                for candidate_id in group_ids
                if candidate_id in self._visible_ids
            ]
            preferred = (
                previous_visible
                if previous_visible
                else [
                    candidate_id
                    for candidate_id in group_ids
                    if candidate_id in stateless_rank
                ]
            )
            choices = preferred or group_ids
            chosen = min(
                choices,
                key=lambda candidate_id: (
                    stateless_rank.get(candidate_id, 10**6),
                    int(
                        by_id[candidate_id].get(
                            "sampling_sector",
                            candidate_id,
                        )
                    ),
                    candidate_id,
                ),
            )
            selected_ids.append(chosen)

        if selected_ids:
            previous_order = [
                candidate_id
                for candidate_id in stateless_rank
                if candidate_id in selected_ids
            ]
            remaining = sorted(
                candidate_id
                for candidate_id in selected_ids
                if candidate_id not in set(previous_order)
            )
            ordered_ids = previous_order + remaining
            selected_ids = ordered_ids[: max(1, int(max_candidates))]
        selected = [by_id[candidate_id] for candidate_id in selected_ids]
        self._visible_ids = set(selected_ids)
        return selected, {
            "confirm_frames": self.confirm_frames,
            "release_frames": self.release_frames,
            "active_same_branch_pairs": active_same_pairs,
            "selected_ids": selected_ids,
            "removed_ids": sorted(
                set(active_ids) - set(selected_ids)
            ),
        }


class FusedCandidateStabilizer:
    """Stabilize proposals without retaining a historical map.

    The fused map is rebuilt from the current panorama, LiDAR and local BEV
    on every call.  This class only removes short-lived sampling noise from
    the sparse candidate overlay:

    * a stable obstacle removes a point immediately;
    * a confirmed LiDAR point cluster, clearance dip, or temporary road
      disconnection must persist across several frames before it removes a
      point; a one-frame segmentation change cannot erase it;
    * isolated LiDAR returns remain in SCAN's path-safety mask but do not
      drive the VLM candidate overlay;
    * while stationary, a supported point keeps its established pixel and
      position instead of following a one-pixel score fluctuation;
    * a new or replacement point must be observed on consecutive frames.
    * an optional global count limit fills only free slots, so an additional
      proposal cannot evict an already confirmed direction.

    A point is never moved into a stable obstacle.  Every established point
    must keep current support, allowing only the bounded road-segmentation
    grace above; a sustained hazard or disconnection removes it.
    """

    def __init__(
        self,
        hold_seconds=3.0,
        min_range_m=0.35,
        max_range_m=2.95,
        obstacle_margin_px=2,
        min_spacing_m=0.0,
        retained_clearance_m=0.18,
        support_grace_seconds=3.0,
        obstruction_confirm_frames=5,
        obstruction_confirm_seconds=2.8,
        new_candidate_confirm_frames=4,
        new_candidate_support_window_frames=4,
        new_candidate_min_support_ratio=1.0,
        max_candidates=None,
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
        self.support_grace_seconds = max(
            0.0, float(support_grace_seconds)
        )
        self.obstruction_confirm_frames = max(
            1, int(obstruction_confirm_frames)
        )
        self.obstruction_confirm_seconds = max(
            0.0, float(obstruction_confirm_seconds)
        )
        self.new_candidate_confirm_frames = max(
            1, int(new_candidate_confirm_frames)
        )
        self.new_candidate_support_window_frames = max(
            self.new_candidate_confirm_frames,
            int(new_candidate_support_window_frames),
        )
        self.new_candidate_min_support_ratio = min(
            1.0,
            max(0.0, float(new_candidate_min_support_ratio)),
        )
        self.max_candidates = (
            None
            if max_candidates is None
            else max(1, int(max_candidates))
        )
        self._cached = {}
        self._pending = {}

    def reset(self):
        self._cached = {}
        self._pending = {}

    def hold(self, result, now_s, hold_seconds=None):
        """Keep established points through a short current-source outage."""
        now_s = float(now_s)
        hold = (
            self.hold_seconds
            if hold_seconds is None
            else max(0.0, float(hold_seconds))
        )
        self._pending = {}
        if hold <= 0.0:
            self._cached = {}
            return []
        retained = []
        next_cached = {}
        for sector, cached in self._cached.items():
            last_supported = float(
                cached.get("last_supported", now_s)
            )
            age = max(0.0, now_s - last_supported)
            if age > min(hold, self.support_grace_seconds):
                continue
            candidate = self._annotate_stability(
                cached["candidate"],
                stabilized=True,
                position_locked=False,
                hold_age_s=age,
                support_grace=True,
                reason="fusion_source_hold",
            )
            record = dict(cached)
            record["candidate"] = candidate
            retained.append(candidate)
            next_cached[sector] = record
        self._cached = next_cached
        if isinstance(result, dict):
            result["candidate_stability"] = {
                "source_available": False,
                "held_count": len(retained),
                "reason": "waiting_for_current_fusion_sources",
            }
        return sorted(
            retained,
            key=lambda item: float(item["bearing_deg"]),
        )

    def _candidate_state(self, result, candidate):
        """Return (hard_allowed, current_support, reason)."""
        try:
            u = int(candidate["fused_bev_pixel"][0])
            v = int(candidate["fused_bev_pixel"][1])
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
        ):
            return False, False, "invalid_candidate"
        stable_obstacle_mask = result.get("obstacle_mask")
        confirmed_mask = result.get("candidate_obstacle_mask")
        if confirmed_mask is None:
            confirmed_mask = result.get("safety_obstacle_mask")
        if stable_obstacle_mask is None or confirmed_mask is None:
            return False, False, "missing_obstacle_masks"
        height, width = confirmed_mask.shape[:2]
        if not (0 <= u < width and 0 <= v < height):
            return False, False, "outside_image"
        y0 = max(0, v - self.obstacle_margin_px)
        y1 = min(height, v + self.obstacle_margin_px + 1)
        x0 = max(0, u - self.obstacle_margin_px)
        x1 = min(width, u + self.obstacle_margin_px + 1)
        if bool(stable_obstacle_mask[y0:y1, x0:x1].any()):
            return False, False, "stable_obstacle"
        try:
            size = float(result["size"])
            range_m = float(result["range_m"])
        except (KeyError, TypeError, ValueError):
            return False, False, "invalid_geometry"
        if size <= 0.0 or range_m <= 0.0:
            return False, False, "invalid_geometry"
        pixels_per_m = size / range_m
        center = int(result["size"]) // 2
        forward = float(center - v) / pixels_per_m
        left = float(center - u) / pixels_per_m
        radius = math.hypot(forward, left)
        if not self.min_range_m <= radius <= self.max_range_m:
            return False, False, "outside_range"

        # A Semantic-Geometric global fallback has already passed the global
        # reachable-candidate and world-obstacle validation.  It is retained
        # when the current local map has no obstacle at that location, even
        # if the sparser local connected component does not cover it in this
        # particular scan.  Requiring a local distance-transform component
        # here caused globally valid fork directions to flash while the local
        # map recovered the same area.
        if (
            candidate.get("candidate_source")
            == "hsgm_global_bev_fallback"
        ):
            local_free = result.get("free_mask")
            local_free_supported = True
            if (
                local_free is not None
                and local_free.shape[:2] == (height, width)
            ):
                local_free_supported = bool(local_free[v, u])
            current_supported = bool(
                local_free_supported
                and not confirmed_mask[y0:y1, x0:x1].any()
            )
            return (
                True,
                current_supported,
                (
                    "supported"
                    if current_supported
                    else (
                        "outside_local_free_space"
                        if not local_free_supported
                        else "transient_clearance"
                    )
                ),
            )

        # Use the stable road structure rather than the component that
        # excludes isolated LiDAR returns.  Stable obstacles are already a
        # hard rejection above; a momentary component dropout is handled by
        # bounded support hysteresis in update().
        stable_component = result.get("stable_robot_component_mask")
        if stable_component is None:
            stable_component = result.get("robot_component_mask")
        clearance = result.get("stable_clearance_m")
        if clearance is None:
            clearance = result.get("clearance_m")
        if not (
            stable_component is not None
            and clearance is not None
            and stable_component.shape[:2] == (height, width)
            and clearance.shape[:2] == (height, width)
        ):
            return False, False, "missing_support_maps"
        if not bool(stable_component[v, u]):
            # Road segmentation can lose and recover a narrow connected neck
            # for one frame.  Keep this as current support evidence rather
            # than a hard object hit; sustained disconnection still removes
            # the point through the short obstruction confirmation above.
            return True, False, "unreachable"
        current_supported = bool(
            not confirmed_mask[y0:y1, x0:x1].any()
            and float(clearance[v, u])
            >= self.retained_clearance_m
        )
        reason = (
            "supported"
            if current_supported
            else "transient_clearance"
        )
        return True, current_supported, reason

    @staticmethod
    def _position_m(candidate):
        try:
            return (
                float(candidate["forward_m"]),
                float(candidate["left_m"]),
            )
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _position_distance(first, second):
        first_position = (
            FusedCandidateStabilizer._position_m(first)
        )
        second_position = (
            FusedCandidateStabilizer._position_m(second)
        )
        if first_position is None or second_position is None:
            return math.inf
        return math.hypot(
            first_position[0] - second_position[0],
            first_position[1] - second_position[1],
        )

    @staticmethod
    def _sector(candidate):
        try:
            return int(candidate["sampling_sector"])
        except (KeyError, TypeError, ValueError):
            try:
                bearing = math.radians(
                    float(candidate["bearing_deg"])
                )
            except (KeyError, TypeError, ValueError):
                return None
            return int(
                math.floor(
                    (bearing + math.pi)
                    / (2.0 * math.pi)
                    * 12.0
                )
            ) % 12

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

    def _annotate_stability(
        self,
        candidate,
        *,
        stabilized,
        position_locked=False,
        hold_age_s=0.0,
        support_grace=False,
        reason=None,
    ):
        item = dict(candidate)
        item["stabilized"] = bool(stabilized)
        item["position_locked"] = bool(position_locked)
        item["hold_age_s"] = round(max(0.0, float(hold_age_s)), 3)
        item["support_grace"] = bool(support_grace)
        if reason:
            item["stability_reason"] = str(reason)
        return item

    def _pending_is_ready(self, record):
        history = [
            bool(value)
            for value in record.get("support_history", [])
        ]
        if len(history) < self.new_candidate_confirm_frames:
            return False
        if not history[-1]:
            return False
        support_ratio = float(sum(history)) / float(len(history))
        return support_ratio >= self.new_candidate_min_support_ratio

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
            sector = self._sector(candidate)
            if sector is None:
                continue
            candidate = self._annotate_stability(
                candidate,
                stabilized=False,
                reason="current_proposal",
            )
            current_by_sector[sector] = {
                "candidate": candidate,
                "last_seen": now_s,
            }

        # Motion has no position hysteresis or multi-frame introduction
        # delay.  The next frame must follow the current map immediately.
        if hold <= 0.0:
            self._pending = {}
            self._cached = {
                sector: {
                    "candidate": dict(record["candidate"]),
                    "last_seen": now_s,
                    "last_supported": now_s,
                    "unsupported_frames": 0,
                }
                for sector, record in current_by_sector.items()
            }
            return sorted(
                (
                    dict(record["candidate"])
                    for record in current_by_sector.values()
                ),
                key=lambda item: float(item["bearing_deg"]),
            )

        # Count consecutive proposals separately from established points.
        # The pending sample follows the latest safe proposal, but its
        # confirmation history resets after any unsupported frame.
        pending = {}
        for sector, current in current_by_sector.items():
            previous = self._pending.get(sector)
            if previous is None:
                count = 1
                support_history = []
            else:
                if (
                    self._position_distance(
                        previous["candidate"],
                        current["candidate"],
                    )
                    > 0.60
                ):
                    count = 1
                    support_history = []
                else:
                    count = min(
                        self.new_candidate_confirm_frames,
                        int(previous.get("count", 1)) + 1,
                    )
                    support_history = list(
                        previous.get("support_history", [])
                    )
                    # A new point must be supported on consecutive frames.
                    # Without resetting after an unsupported sample, an
                    # alternating occlusion/free pattern could satisfy the
                    # ratio check and flash back into the overlay.
                    if (
                        support_history
                        and not bool(support_history[-1])
                    ):
                        count = 1
                        support_history = []
            # Pending state follows the newest safe proposal in its sector.
            # Only an established candidate locks its exact pixel.
            pending_candidate = dict(current["candidate"])
            hard_safe, current_supported, _ = (
                self._candidate_state(result, pending_candidate)
            )
            support_history.append(
                bool(hard_safe and current_supported)
            )
            support_history = support_history[
                -self.new_candidate_support_window_frames:
            ]
            pending[sector] = {
                "candidate": pending_candidate,
                "count": count,
                "last_seen": now_s,
                "support_history": support_history,
            }

        active = {}
        next_cached = {}
        diagnostics = {
            "proposal_count": len(current_by_sector),
            "active_count": 0,
            "dropped": [],
        }
        grace = min(hold, self.support_grace_seconds)

        # An established candidate owns its sector while the current map
        # continuously supports it.  A new score result in the same sector
        # cannot replace its coordinate with a one-pixel fluctuation.
        for sector, cached in self._cached.items():
            candidate = cached["candidate"]
            hard_safe, current_supported, state_reason = (
                self._candidate_state(result, candidate)
            )
            if not hard_safe:
                diagnostics["dropped"].append(
                    {
                        "sector": int(sector),
                        "reason": state_reason,
                        "hard": True,
                    }
                )
                continue
            last_supported = float(
                cached.get("last_supported", now_s)
            )
            unsupported_frames = int(
                cached.get("unsupported_frames", 0)
            )
            if current_supported:
                unsupported_frames = 0
                last_supported = now_s
            else:
                unsupported_frames += 1
                elapsed = now_s - last_supported
                if (
                    (
                        unsupported_frames
                        >= self.obstruction_confirm_frames
                        and elapsed
                        >= self.obstruction_confirm_seconds
                    )
                    or elapsed > grace
                ):
                    diagnostics["dropped"].append(
                        {
                            "sector": int(sector),
                            "reason": state_reason,
                            "hard": False,
                            "unsupported_frames": unsupported_frames,
                            "elapsed_s": round(elapsed, 3),
                        }
                    )
                    continue

            proposal = current_by_sector.get(sector)
            position_locked = proposal is not None
            hold_age = (
                0.0
                if position_locked
                else max(
                    0.0,
                    now_s
                    - float(cached.get("last_seen", now_s)),
                )
            )
            if not current_supported:
                reason = state_reason
            elif position_locked:
                reason = "position_locked"
            else:
                reason = "current_support_hold"
            retained = self._annotate_stability(
                candidate,
                stabilized=True,
                position_locked=position_locked,
                hold_age_s=hold_age,
                support_grace=not current_supported,
                reason=reason,
            )
            record = {
                "candidate": retained,
                "last_seen": (
                    now_s
                    if proposal is not None
                    else float(cached.get("last_seen", now_s))
                ),
                "last_supported": last_supported,
                "unsupported_frames": unsupported_frames,
            }
            active[sector] = retained
            next_cached[sector] = record

        # Introduce only proposals that survived the requested number of
        # current-map frames.  A safe replacement can take over a sector as
        # soon as its established point is invalidated.
        replacements = sorted(
            (
                (sector, record)
                for sector, record in pending.items()
                if (
                    sector not in active
                    and int(record["count"])
                    >= self.new_candidate_confirm_frames
                    and self._pending_is_ready(record)
                )
            ),
            key=lambda item: int(item[0]),
        )
        selected_candidates = list(active.values())
        for sector, record in replacements:
            if (
                self.max_candidates is not None
                and len(selected_candidates) >= self.max_candidates
            ):
                break
            candidate = record["candidate"]
            hard_safe, current_supported, _ = (
                self._candidate_state(result, candidate)
            )
            if not hard_safe or not current_supported:
                continue
            if self._has_spacing_conflict(
                candidate,
                selected_candidates,
            ):
                continue
            current = current_by_sector.get(sector)
            locked = bool(
                current is not None
                and self._position_distance(
                    candidate,
                    current["candidate"],
                )
                > 1e-6
            )
            candidate = self._annotate_stability(
                candidate,
                stabilized=locked,
                position_locked=locked,
                reason=(
                    "confirmed_position_lock"
                    if locked
                    else "confirmed_proposal"
                ),
            )
            active[sector] = candidate
            selected_candidates.append(candidate)
            next_cached[sector] = {
                "candidate": candidate,
                "last_seen": (
                    float(current["last_seen"])
                    if current is not None
                    else now_s
                ),
                "last_supported": now_s,
                "unsupported_frames": 0,
            }

        # Keep confirmed proposals ready while an old point is still locked.
        # If the old point becomes unsafe, the sector can switch without a
        # visible empty frame, provided the replacement was current and safe.
        self._pending = pending
        self._cached = next_cached
        diagnostics["active_count"] = len(active)
        result["candidate_stability"] = diagnostics
        return sorted(
            active.values(),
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
    """Render Astra's 6 m candidate view with the same layers and markers."""
    grid_size = int(result["size"])
    try:
        output_size = int(
            result.get("display_size") or grid_size
        )
    except (TypeError, ValueError):
        output_size = grid_size
    if output_size < 64:
        output_size = grid_size
    if not result.get("ready"):
        missing = ", ".join(result.get("missing_sources") or [])
        return _diagnostic_image(
            output_size,
            "WAITING CURRENT: %s" % (missing or "sources"),
        )

    occupied = result.get("astra_occupied_mask")
    observed = result.get("astra_observed_mask")
    navigable = result.get("astra_navigable_mask")
    if occupied is None:
        occupied = result["obstacle_mask"]
    if observed is None:
        observed = result["free_mask"] | occupied
    if navigable is None:
        navigable = result["free_mask"]

    # Exact Astra WaypointConfig palette and draw order.
    panel = np.full(
        (grid_size, grid_size, 3),
        (32, 36, 40),
        dtype=np.uint8,
    )
    panel[observed] = (94, 78, 58)
    panel[navigable] = (64, 138, 82)
    panel[occupied] = (45, 45, 215)
    image = cv2.resize(
        panel,
        (output_size, output_size),
        interpolation=cv2.INTER_NEAREST,
    )

    size = output_size
    scale = float(size) / float(max(1, grid_size))
    center = int(
        round((float(grid_size // 2) + 0.5) * scale - 0.5)
    )
    cv2.circle(
        image,
        (center, center),
        9,
        (255, 255, 255),
        -1,
        cv2.LINE_AA,
    )
    cv2.circle(
        image,
        (center, center),
        12,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )
    _draw_astra_label(
        image,
        "robot",
        center,
        center - 18,
        (240, 240, 240),
        scale=0.48,
    )

    for index, candidate in enumerate(result.get("candidates") or [], 1):
        grid_u, grid_v = candidate["fused_bev_pixel"]
        u = int(
            round(
                (float(grid_u) + 0.5)
                * float(size)
                / float(grid_size)
                - 0.5
            )
        )
        v = int(
            round(
                (float(grid_v) + 0.5)
                * float(size)
                / float(grid_size)
                - 0.5
            )
        )
        u = max(0, min(size - 1, u))
        v = max(0, min(size - 1, v))
        _draw_candidate_marker(
            image,
            (u, v),
            str(int(candidate.get("id", index))),
        )
    return image


def _draw_candidate_marker(
    image,
    center,
    text,
):
    """Draw the same numbered cyan marker used by Geometric Global BEV."""
    x, y = (int(center[0]), int(center[1]))
    cv2.circle(
        image,
        (x, y),
        HSGM_CANDIDATE_OUTLINE_RADIUS,
        FUSION_CANDIDATE_OUTLINE_BGR,
        HSGM_CANDIDATE_OUTLINE_THICKNESS,
        cv2.LINE_AA,
    )
    cv2.circle(
        image,
        (x, y),
        HSGM_CANDIDATE_RADIUS,
        FUSION_CANDIDATE_FILL_BGR,
        -1,
        cv2.LINE_AA,
    )
    text_size = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        HSGM_CANDIDATE_LABEL_SCALE,
        1,
    )[0]
    cv2.putText(
        image,
        text,
        (x - text_size[0] // 2, y + text_size[1] // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        HSGM_CANDIDATE_LABEL_SCALE,
        FUSION_CANDIDATE_LABEL_BGR,
        1,
        cv2.LINE_AA,
    )


def _draw_astra_label(
    image,
    text,
    x,
    y,
    color,
    *,
    scale=0.5,
    thickness=1,
):
    """Draw the same compact dark-backed label used by Astra."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, baseline = cv2.getTextSize(
        text,
        font,
        scale,
        thickness,
    )
    width, height = text_size
    padding = 4
    left = int(
        np.clip(
            x - width // 2 - padding,
            2,
            image.shape[1] - width - 2 * padding,
        )
    )
    top = int(
        np.clip(
            y - height - baseline - padding,
            2,
            image.shape[0] - height - 2 * padding,
        )
    )
    cv2.rectangle(
        image,
        (left, top),
        (
            left + width + 2 * padding,
            top + height + baseline + 2 * padding,
        ),
        (18, 22, 26),
        -1,
    )
    cv2.putText(
        image,
        text,
        (left + padding, top + height + padding),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def build_fused_local_bev(
    panorama_image,
    local_bev_image,
    lidar_points_local,
    *,
    size=120,
    display_size=None,
    range_m=6.0,
    local_bev_range_m=None,
    min_range_m=0.35,
    max_range_m=2.95,
    max_candidates=ASTRA_WAYPOINT_CLUSTER_COUNT,
    required_clearance_m=0.18,
    min_spacing_m=0.60,
    camera_height_m=0.45,
    horizon_fraction=0.5,
    forward_offset_deg=0.0,
    panorama_evidence=_UNSET,
    sampling_allowed_mask=None,
    cluster_count=10,
    cluster_iterations=64,
    cluster_seed=42,
):
    """Build one stateless fused BEV from the three current source frames."""
    size = _normalise_size(size)
    try:
        display_size = (
            size
            if display_size is None
            else int(display_size)
        )
    except (TypeError, ValueError):
        display_size = size
    if display_size is not None and display_size < 64:
        display_size = size
    ranges_ok = all(
        math.isfinite(float(value))
        for value in (
            range_m,
            min_range_m,
            max_range_m,
            required_clearance_m,
            min_spacing_m,
            camera_height_m,
            horizon_fraction,
            forward_offset_deg,
            cluster_count,
            cluster_iterations,
            cluster_seed,
        )
    )
    if (
        size is None
        or display_size is None
        or not ranges_ok
        or range_m <= 0.5
        or min_range_m <= 0.0
        or max_range_m <= min_range_m
        or max_candidates <= 0
        or cluster_count < 0
        or cluster_iterations <= 0
        or required_clearance_m < 0.0
        or min_spacing_m < 0.0
        or camera_height_m <= 0.0
        or not 0.1 <= horizon_fraction <= 0.9
    ):
        raise ValueError("invalid fused local BEV parameters")
    if sampling_allowed_mask is not None:
        sampling_allowed = np.asarray(
            sampling_allowed_mask,
            dtype=bool,
        )
        if sampling_allowed.shape != (size, size):
            raise ValueError(
                "sampling_allowed_mask must match fused BEV size"
            )
    else:
        sampling_allowed = None

    source_masks = {
        "local_bev": np.zeros((size, size), dtype=bool),
        "local_bev_obstacle": np.zeros((size, size), dtype=bool),
        "lidar_ground": np.zeros((size, size), dtype=bool),
        "lidar_obstacle": np.zeros((size, size), dtype=bool),
        "lidar_obstacle_cluster": np.zeros(
            (size, size),
            dtype=bool,
        ),
        "lidar_obstacle_hazard": np.zeros((size, size), dtype=bool),
        "lidar_observed": np.zeros((size, size), dtype=bool),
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
            "display_size": display_size,
            "range_m": float(range_m),
            "missing_sources": missing,
            "candidates": [],
            "source_masks": source_masks,
            "candidate_algorithm": "astra_cluster_waypoints",
        }
        result["image"] = render_fused_local_bev(result)
        return result

    local_source_image = _local_bev_for_astra_range(
        local_bev_image,
        float(range_m),
        local_bev_range_m,
    )
    local_evidence = extract_local_bev_evidence(
        local_source_image,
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
    source_masks["lidar_obstacle_cluster"] = lidar_evidence[
        "obstacle_cluster"
    ]
    source_masks["lidar_obstacle_hazard"] = (
        lidar_evidence["obstacle_hazard"]
    )
    source_masks["lidar_observed"] = lidar_evidence["observed"]
    source_masks["panorama_visual"] = visual_mask

    # The current local BEV supplies a spatially cleaned obstacle skeleton.
    # Every raw LiDAR return remains in safety_obstacle for SCAN path safety;
    # candidate_obstacle adds only locally confirmed point clusters so sparse
    # return noise does not flash the VLM candidate overlay.
    stable_obstacle = source_masks["local_bev_obstacle"]
    safety_obstacle = (
        stable_obstacle
        | source_masks["lidar_obstacle_hazard"]
    )
    candidate_obstacle = (
        stable_obstacle
        | source_masks["lidar_obstacle_cluster"]
    )
    free_score = np.clip(
        0.42 * source_masks["lidar_ground"].astype(np.float32)
        + 0.28 * source_masks["local_bev"].astype(np.float32)
        + 0.40 * source_masks["panorama_visual"].astype(np.float32)
        + 0.08 * source_masks["lidar_observed"].astype(np.float32),
        0.0,
        1.0,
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
    # Stable obstacle cores shape the map.  Isolated current returns remain
    # in SCAN's safety mask without moving the displayed road/obstacle shape.
    free_mask &= ~stable_obstacle
    candidate_free_mask = free_mask & ~safety_obstacle

    component, clearance_m = _largest_robot_component(
        candidate_free_mask,
        safety_obstacle,
        size,
        float(range_m),
    )
    # Keep hard reachability separate from isolated, one-frame LiDAR
    # hazards.  The candidate stabilizer can then ignore a transient return
    # without retaining a point after the stable road structure itself
    # disconnects from the robot.
    stable_component, stable_clearance_m = _largest_robot_component(
        free_mask,
        stable_obstacle,
        size,
        float(range_m),
    )
    # The fused candidate map now follows Astra directly: mark observed road
    # and occupied cells, retain the robot-connected component, enforce the
    # shared 0.18 m clearance and 0.35-2.95 m annulus, then turn the K-means++
    # cluster centers themselves into g1..gN waypoints.
    astra_observed = (
        free_mask
        | source_masks["lidar_ground"]
        | source_masks["lidar_observed"]
    )
    astra_grid = build_astra_waypoint_grid(
        astra_observed,
        safety_obstacle,
        size=size,
        range_m=float(range_m),
        robot_radius_m=float(required_clearance_m),
        min_range_m=float(min_range_m),
        max_range_m=float(max_range_m),
    )
    candidates = build_astra_cluster_candidates(
        astra_grid,
        free_score,
        source_masks,
        cluster_count=int(cluster_count),
        cluster_iterations=int(cluster_iterations),
        cluster_seed=int(cluster_seed),
        min_spacing_m=float(min_spacing_m),
        min_range_m=float(min_range_m),
        max_range_m=float(max_range_m),
        max_candidates=int(max_candidates),
    )
    if sampling_allowed is not None:
        candidates = [
            candidate
            for candidate in candidates
            if sampling_allowed[
                int(candidate["fused_bev_pixel"][1]),
                int(candidate["fused_bev_pixel"][0]),
            ]
        ]
        for index, candidate in enumerate(candidates, 1):
            candidate["id"] = index
            candidate["label"] = "g%d" % index
    candidate_allowed_mask = astra_grid["navigable"].copy()
    if sampling_allowed is not None:
        candidate_allowed_mask &= sampling_allowed
    grid_rows, grid_columns = np.indices(
        (size, size),
        dtype=np.float64,
    )
    grid_center = float(size // 2)
    grid_pixels_per_m = float(size) / float(range_m)
    grid_forward = (
        grid_center - grid_rows
    ) / grid_pixels_per_m
    grid_left = (
        grid_center - grid_columns
    ) / grid_pixels_per_m
    grid_radius = np.hypot(grid_forward, grid_left)
    candidate_stability_mask = (
        stable_component
        & (
            stable_clearance_m
            >= float(required_clearance_m)
        )
        & (grid_radius >= float(min_range_m))
        & (grid_radius <= float(max_range_m))
    )
    if sampling_allowed is not None:
        candidate_stability_mask &= sampling_allowed
    for candidate in candidates:
        local_z_m = ground_height_at(
            lidar_evidence.get("ground_plane"),
            candidate.get("forward_m", 0.0),
            candidate.get("left_m", 0.0),
        )
        if local_z_m is not None:
            candidate["local_z_m"] = round(local_z_m, 4)
    # Panorama RGB ground estimation is useful supporting evidence, but it is
    # a heuristic and can reject a valid scene whose walls and floor share a
    # neutral colour.  Local BEV and LiDAR remain mandatory; the calibrated
    # SegFormer road mask is applied as a hard filter later in the pipeline.
    ready = (
        local_evidence["available"]
        and lidar_evidence["available"]
    )
    missing_evidence = []
    if not local_evidence["available"]:
        missing_evidence.append("local_bev")
    if not lidar_evidence["available"]:
        missing_evidence.append("lidar")
    optional_missing_evidence = (
        []
        if panorama_evidence is not None
        else ["panorama_visual_ground"]
    )
    result = {
        "ready": ready,
        "size": size,
        "display_size": display_size,
        "range_m": float(range_m),
        "resolution_m": float(range_m) / float(size),
        "local_bev_source_range_m": (
            None
            if local_bev_range_m is None
            else float(local_bev_range_m)
        ),
        "missing_sources": missing_evidence,
        "missing_optional_evidence": optional_missing_evidence,
        "panorama_visual_available": (
            panorama_evidence is not None
        ),
        "source_masks": source_masks,
        "candidate_algorithm": "astra_cluster_waypoints",
        "astra_observed_mask": astra_grid["observed"],
        "astra_occupied_mask": astra_grid["occupied"],
        "astra_connected_mask": astra_grid["connected"],
        "astra_navigable_mask": astra_grid["navigable"],
        "candidate_allowed_mask": candidate_allowed_mask,
        "candidate_stability_mask": candidate_stability_mask,
        "astra_clearance_m": astra_grid["clearance"],
        "free_score": free_score,
        "free_mask": free_mask,
        "candidate_free_mask": candidate_free_mask,
        "obstacle_mask": stable_obstacle,
        "safety_obstacle_mask": safety_obstacle,
        "candidate_obstacle_mask": candidate_obstacle,
        "unknown_mask": ~free_mask & ~stable_obstacle,
        "robot_component_mask": component,
        "stable_robot_component_mask": stable_component,
        "clearance_m": clearance_m,
        "stable_clearance_m": stable_clearance_m,
        "candidates": candidates if ready else [],
        "lidar_ground_plane": lidar_evidence.get("ground_plane"),
        "lidar_ground_z": lidar_evidence["ground_z"],
    }
    result["image"] = render_fused_local_bev(result)
    return result
