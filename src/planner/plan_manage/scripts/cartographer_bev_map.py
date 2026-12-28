"""Cartographer-style probability submaps for the local and global BEV maps.

The active local submap is continuously updated with log-odds hits and misses.
When it rolls to a new area, the old submap is retained as immutable history.
The global BEV is composed from finished submaps plus the active local submap,
with newer evidence overriding older evidence in overlapping regions.
"""

import math

import numpy as np


def _logit(probability):
    probability = min(max(float(probability), 1e-6), 1.0 - 1e-6)
    return math.log(probability / (1.0 - probability))


def estimate_ground_z(points_z):
    if points_z.size < 20:
        return None
    low_limit = float(np.percentile(points_z, 40.0))
    low_z = points_z[points_z <= low_limit]
    if low_z.size == 0:
        low_z = points_z
    bins = np.round(low_z / 0.05) * 0.05
    values, counts = np.unique(bins, return_counts=True)
    return float(values[int(np.argmax(counts))])


def filter_mapping_points(
    points,
    *,
    min_range_m=0.25,
    max_range_m=12.0,
    ground_tolerance_m=0.14,
    obstacle_height_m=0.20,
    max_height_m=1.60,
    support_cell_m=0.12,
    min_support_points=2,
    min_output_points=20,
):
    """Filter one raw mapping sweep before any BEV or ray update.

    Invalid coordinates, radial outliers, below-floor returns and ceilings are
    removed first.  Elevated returns without local spatial support are then
    discarded: this suppresses single-ray noise and small moving artifacts
    while continuous walls and furniture surfaces retain their dense cells.
    """
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        return None, {"reason": "invalid_shape"}
    valid = np.isfinite(values).all(axis=1)
    values = values[valid]
    if values.shape[0] == 0:
        return None, {"reason": "no_finite_points"}
    ranges = np.hypot(values[:, 0], values[:, 1])
    range_valid = (
        (ranges >= float(min_range_m))
        & (ranges <= float(max_range_m))
    )
    values = values[range_valid]
    if values.shape[0] < int(min_output_points):
        return None, {"reason": "too_few_points_after_range_filter"}
    ground_z = estimate_ground_z(values[:, 2])
    if ground_z is None or not math.isfinite(ground_z):
        return None, {"reason": "ground_unavailable"}
    height_valid = (
        (values[:, 2] >= ground_z - 0.25)
        & (values[:, 2] <= ground_z + float(max_height_m))
    )
    values = values[height_valid]
    if values.shape[0] < int(min_output_points):
        return None, {"reason": "too_few_points_after_height_filter"}
    ground = (
        np.abs(values[:, 2] - ground_z)
        <= float(ground_tolerance_m)
    )
    obstacle = values[:, 2] > ground_z + float(obstacle_height_m)
    keep = ground.copy()
    supported_cells = 0
    if np.any(obstacle):
        obstacle_indices = np.flatnonzero(obstacle)
        cell_size = max(0.02, float(support_cell_m))
        cells = np.floor(
            values[obstacle_indices, :2] / cell_size
        ).astype(np.int64)
        unique_cells, inverse, counts = np.unique(
            cells,
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        supported = set()
        for cell, count in zip(unique_cells, counts):
            if int(count) < int(min_support_points):
                continue
            cell_x, cell_y = int(cell[0]), int(cell[1])
            supported.add((cell_x, cell_y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    supported.add((cell_x + dx, cell_y + dy))
        cell_support = np.array(
            [
                (int(cell[0]), int(cell[1])) in supported
                for cell in cells
            ],
            dtype=bool,
        )
        achieved = np.unique(inverse[cell_support])
        supported_cells = int(achieved.size)
        supported_indices = obstacle_indices[cell_support]
        keep[supported_indices] = True
    output = values[keep]
    if output.shape[0] < int(min_output_points):
        return None, {"reason": "too_few_points_after_outlier_filter"}
    stats = {
        "reason": "accepted",
        "input_points": int(np.asarray(points).shape[0]),
        "output_points": int(output.shape[0]),
        "ground_z": round(float(ground_z), 4),
        "ground_points": int(np.count_nonzero(ground)),
        "obstacle_points": int(
            np.count_nonzero(output[:, 2] > ground_z + float(obstacle_height_m))
        ),
        "supported_obstacle_cells": supported_cells,
        "min_range_m": float(min_range_m),
        "max_range_m": float(max_range_m),
    }
    return output, stats


def project_scan_to_local_view(
    points_body,
    sensor_pose,
    robot_pose,
    image_size,
    view_range_m,
    min_scan_range=0.15,
    max_scan_range=8.0,
    ground_tolerance=0.14,
    obstacle_height=0.20,
    max_height=1.5,
):
    """Project one fused LiDAR scan directly into a robot-centered BEV view.

    This function intentionally does not ray-cast free space, close gaps, or
    retain only the road component connected to the robot.  Every displayed
    cell comes directly from a measured ground or obstacle point.  The
    probabilistic mapper remains responsible for maintaining local history
    and the composed global map.
    """
    points = np.asarray(points_body, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or points.shape[0] < 20
        or image_size < 1
        or view_range_m <= 0.0
    ):
        return None
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] < 20:
        return None

    sensor_x, sensor_y, sensor_z, sensor_yaw = sensor_pose
    robot_x, robot_y, robot_z, robot_yaw = robot_pose
    sensor_cos = math.cos(sensor_yaw)
    sensor_sin = math.sin(sensor_yaw)
    world_x = (
        points[:, 0] * sensor_cos
        - points[:, 1] * sensor_sin
        + sensor_x
    )
    world_y = (
        points[:, 0] * sensor_sin
        + points[:, 1] * sensor_cos
        + sensor_y
    )
    world_z = points[:, 2] + sensor_z

    sensor_distances = np.hypot(points[:, 0], points[:, 1])
    scan_valid = (
        (sensor_distances >= min_scan_range)
        & (sensor_distances <= max_scan_range)
    )
    if not np.any(scan_valid):
        return None
    ground_z = estimate_ground_z(world_z[scan_valid])
    if ground_z is None:
        return None

    dx = world_x - robot_x
    dy = world_y - robot_y
    robot_cos = math.cos(robot_yaw)
    robot_sin = math.sin(robot_yaw)
    forward = dx * robot_cos + dy * robot_sin
    left = -dx * robot_sin + dy * robot_cos
    half_range = view_range_m * 0.5
    in_view = (
        scan_valid
        & (np.abs(forward) <= half_range)
        & (np.abs(left) <= half_range)
        & (world_z >= ground_z - 0.20)
        & (world_z <= ground_z + max_height)
    )
    if not np.any(in_view):
        return None

    pixels_per_m = float(image_size) / float(view_range_m)
    center = image_size // 2
    u = np.rint(center - left * pixels_per_m).astype(np.int64)
    v = np.rint(center - forward * pixels_per_m).astype(np.int64)
    in_view &= (
        (u >= 0)
        & (u < image_size)
        & (v >= 0)
        & (v < image_size)
    )

    ground = in_view & (
        np.abs(world_z - ground_z) <= ground_tolerance
    )
    obstacle = in_view & (
        world_z > ground_z + obstacle_height
    )
    ground_mask = np.zeros(
        (image_size, image_size),
        dtype=np.uint8,
    )
    obstacle_mask = np.zeros_like(ground_mask)
    ground_mask[v[ground], u[ground]] = 255
    obstacle_mask[v[obstacle], u[obstacle]] = 255
    return ground_mask, obstacle_mask


class LogOddsGrid:
    def __init__(
        self,
        resolution,
        width_m,
        height_m,
        origin_x,
        origin_y,
        min_log_odds,
        max_log_odds,
    ):
        self.resolution = float(resolution)
        self.width = int(math.ceil(float(width_m) / self.resolution))
        self.height = int(math.ceil(float(height_m) / self.resolution))
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.min_log_odds = float(min_log_odds)
        self.max_log_odds = float(max_log_odds)
        self.values = np.zeros(
            (self.height, self.width),
            dtype=np.float32,
        )

    @property
    def width_m(self):
        return self.width * self.resolution

    @property
    def height_m(self):
        return self.height * self.resolution

    def update_world(self, world_x, world_y, delta):
        cells = self.world_indices(world_x, world_y)
        return self.update_indices(cells, delta)

    def world_indices(self, world_x, world_y):
        if world_x.size == 0 or world_y.size == 0:
            return np.empty(0, dtype=np.int64)
        ix = np.floor(
            (np.asarray(world_x) - self.origin_x) / self.resolution
        ).astype(np.int64)
        iy = np.floor(
            (np.asarray(world_y) - self.origin_y) / self.resolution
        ).astype(np.int64)
        valid = (
            (ix >= 0)
            & (ix < self.width)
            & (iy >= 0)
            & (iy < self.height)
        )
        if not np.any(valid):
            return np.empty(0, dtype=np.int64)
        return np.unique(
            iy[valid] * self.width + ix[valid]
        )

    def update_indices(self, cells, delta):
        cells = np.asarray(cells, dtype=np.int64)
        if cells.size == 0:
            return 0
        view = self.values.reshape(-1)
        previous = view[cells]
        updated = np.clip(
            previous + float(delta),
            self.min_log_odds,
            self.max_log_odds,
        )
        changed = int(np.count_nonzero(updated != previous))
        view[cells] = updated
        return changed

    def sample_world(self, world_x, world_y):
        world_x = np.asarray(world_x, dtype=np.float64)
        world_y = np.asarray(world_y, dtype=np.float64)
        ix = np.floor(
            (world_x - self.origin_x) / self.resolution
        ).astype(np.int64)
        iy = np.floor(
            (world_y - self.origin_y) / self.resolution
        ).astype(np.int64)
        inside = (
            (ix >= 0)
            & (ix < self.width)
            & (iy >= 0)
            & (iy < self.height)
        )
        scores = np.zeros(world_x.shape, dtype=np.float32)
        scores[inside] = self.values[
            iy[inside],
            ix[inside],
        ]
        return scores, inside

    def active_cells(self, epsilon=1e-6):
        ys, xs = np.nonzero(np.abs(self.values) > epsilon)
        return xs, ys

    def recenter(self, origin_x, origin_y, new_grid):
        left = max(self.origin_x, new_grid.origin_x)
        right = min(
            self.origin_x + self.width_m,
            new_grid.origin_x + new_grid.width_m,
        )
        bottom = max(self.origin_y, new_grid.origin_y)
        top = min(
            self.origin_y + self.height_m,
            new_grid.origin_y + new_grid.height_m,
        )
        if right <= left or top <= bottom:
            return
        old_ix0 = int(round((left - self.origin_x) / self.resolution))
        new_ix0 = int(round((left - new_grid.origin_x) / self.resolution))
        old_iy0 = int(round((bottom - self.origin_y) / self.resolution))
        new_iy0 = int(round((bottom - new_grid.origin_y) / self.resolution))
        columns = min(
            self.width - old_ix0,
            new_grid.width - new_ix0,
        )
        rows = min(
            self.height - old_iy0,
            new_grid.height - new_iy0,
        )
        if columns <= 0 or rows <= 0:
            return
        new_grid.values[
            new_iy0:new_iy0 + rows,
            new_ix0:new_ix0 + columns,
        ] = self.values[
            old_iy0:old_iy0 + rows,
            old_ix0:old_ix0 + columns,
        ]

    def transform_world(self, dx, dy, yaw):
        """Apply a planar world-frame rigid correction to this grid.

        Loop closure and relocalization change the map-to-odometry transform.
        Existing probabilistic cells must move with that transform; otherwise
        newly corrected scans are accumulated over an old, shifted map.
        """
        dx = float(dx)
        dy = float(dy)
        yaw = float(yaw)
        if not all(math.isfinite(value) for value in (dx, dy, yaw)):
            raise ValueError("grid correction must be finite")
        if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(yaw) < 1e-12:
            return 0

        ys, xs = np.nonzero(np.abs(self.values) > 1e-6)
        if xs.size == 0:
            return 0
        old_x = (
            self.origin_x
            + (xs.astype(np.float64) + 0.5) * self.resolution
        )
        old_y = (
            self.origin_y
            + (ys.astype(np.float64) + 0.5) * self.resolution
        )
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        new_x = cosine * old_x - sine * old_y + dx
        new_y = sine * old_x + cosine * old_y + dy
        new_ix = np.rint(
            new_x / self.resolution - 0.5
        ).astype(np.int64)
        new_iy = np.rint(
            new_y / self.resolution - 0.5
        ).astype(np.int64)
        min_ix = int(new_ix.min())
        min_iy = int(new_iy.min())
        width = max(1, int(new_ix.max()) - min_ix + 1)
        height = max(1, int(new_iy.max()) - min_iy + 1)
        values = np.zeros(
            height * width,
            dtype=np.float64,
        )
        counts = np.zeros_like(values)
        flat = (
            (new_iy - min_iy) * width
            + (new_ix - min_ix)
        )
        np.add.at(
            values,
            flat,
            self.values[ys, xs].astype(np.float64),
        )
        np.add.at(counts, flat, 1.0)
        occupied = counts > 0.0
        values[occupied] /= counts[occupied]

        self.origin_x = min_ix * self.resolution
        self.origin_y = min_iy * self.resolution
        self.width = width
        self.height = height
        self.values = np.clip(
            values.reshape(height, width),
            self.min_log_odds,
            self.max_log_odds,
        ).astype(np.float32)
        return int(xs.size)


def _pick_by_angle(points_xy, origin_xy, distances, bins, farthest=False):
    if points_xy.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    angles = np.arctan2(
        points_xy[:, 1] - origin_xy[1],
        points_xy[:, 0] - origin_xy[0],
    )
    labels = np.floor(
        (angles + math.pi) / (2.0 * math.pi) * bins
    ).astype(np.int64)
    labels = np.clip(labels, 0, bins - 1)
    distance_order = -distances if farthest else distances
    order = np.lexsort((distance_order, labels))
    sorted_labels = labels[order]
    first = np.r_[
        True,
        sorted_labels[1:] != sorted_labels[:-1],
    ]
    return points_xy[order[first]]


class CartographerBEVMapper:
    def __init__(
        self,
        local_resolution=0.05,
        local_size_m=24.0,
        global_resolution=0.1,
        global_size_m=120.0,
        hit_probability=0.70,
        miss_probability=0.35,
        min_log_odds=-4.0,
        max_log_odds=4.0,
        occupied_threshold=0.40,
        free_threshold=-0.10,
        confirmed_free_threshold=-1.20,
        max_scan_range=8.0,
        min_scan_range=0.15,
        obstacle_height=0.20,
        ground_tolerance=0.14,
        max_height=1.5,
        ray_angle_bins=720,
    ):
        if local_resolution <= 0.0 or global_resolution <= 0.0:
            raise ValueError("BEV resolution must be positive")
        if local_size_m <= 0.0 or global_size_m <= 0.0:
            raise ValueError("BEV size must be positive")
        if max_scan_range <= min_scan_range or min_scan_range <= 0.0:
            raise ValueError("invalid scan range")
        if not 0.0 < hit_probability < 1.0:
            raise ValueError("hit_probability must be in (0, 1)")
        if not 0.0 < miss_probability < 1.0:
            raise ValueError("miss_probability must be in (0, 1)")
        if min_log_odds >= max_log_odds:
            raise ValueError("invalid log-odds bounds")
        if not min_log_odds <= confirmed_free_threshold < free_threshold:
            raise ValueError("invalid confirmed-free threshold")
        if not free_threshold < occupied_threshold <= max_log_odds:
            raise ValueError("invalid occupied threshold")
        if ray_angle_bins < 36:
            raise ValueError("ray_angle_bins must be at least 36")
        self.local_resolution = float(local_resolution)
        self.local_size_m = float(local_size_m)
        self.global_resolution = float(global_resolution)
        self.global_size_m = float(global_size_m)
        self.hit_delta = _logit(hit_probability)
        self.miss_delta = _logit(miss_probability)
        self.min_log_odds = float(min_log_odds)
        self.max_log_odds = float(max_log_odds)
        self.occupied_threshold = float(occupied_threshold)
        self.free_threshold = float(free_threshold)
        self.confirmed_free_threshold = float(confirmed_free_threshold)
        self.max_scan_range = float(max_scan_range)
        self.min_scan_range = float(min_scan_range)
        self.obstacle_height = float(obstacle_height)
        self.ground_tolerance = float(ground_tolerance)
        self.max_height = float(max_height)
        self.ray_angle_bins = int(ray_angle_bins)
        self.local_grid = None
        self.finished_submaps = []
        self.finished_submap_bounds = []
        self._active_bounds = None
        self.revision = 0
        self.last_update = {}

    def _ensure_maps(self, sensor_pose):
        sensor_x, sensor_y = sensor_pose[0], sensor_pose[1]
        if self.local_grid is None:
            aligned_x = (
                math.floor(
                    (sensor_x - self.local_size_m * 0.5)
                    / self.local_resolution
                )
                * self.local_resolution
            )
            aligned_y = (
                math.floor(
                    (sensor_y - self.local_size_m * 0.5)
                    / self.local_resolution
                )
                * self.local_resolution
            )
            self.local_grid = LogOddsGrid(
                self.local_resolution,
                self.local_size_m,
                self.local_size_m,
                aligned_x,
                aligned_y,
                self.min_log_odds,
                self.max_log_odds,
            )
    @staticmethod
    def _grid_active_bounds(grid):
        xs, ys = grid.active_cells()
        if xs.size == 0:
            return None
        return (
            grid.origin_x + int(xs.min()) * grid.resolution,
            grid.origin_x + (int(xs.max()) + 1) * grid.resolution,
            grid.origin_y + int(ys.min()) * grid.resolution,
            grid.origin_y + (int(ys.max()) + 1) * grid.resolution,
        )

    def _maybe_recenter_local(self, sensor_x, sensor_y):
        grid = self.local_grid
        inner_min_x = grid.origin_x + 0.25 * self.local_size_m
        inner_max_x = grid.origin_x + 0.75 * self.local_size_m
        inner_min_y = grid.origin_y + 0.25 * self.local_size_m
        inner_max_y = grid.origin_y + 0.75 * self.local_size_m
        if (
            inner_min_x <= sensor_x <= inner_max_x
            and inner_min_y <= sensor_y <= inner_max_y
        ):
            return False
        origin_x = (
            math.floor(
                (sensor_x - self.local_size_m * 0.5)
                / self.local_resolution
            )
            * self.local_resolution
        )
        origin_y = (
            math.floor(
                (sensor_y - self.local_size_m * 0.5)
                / self.local_resolution
            )
            * self.local_resolution
        )
        new_grid = LogOddsGrid(
            self.local_resolution,
            self.local_size_m,
            self.local_size_m,
            origin_x,
            origin_y,
            self.min_log_odds,
            self.max_log_odds,
        )
        old_bounds = self._grid_active_bounds(grid)
        if old_bounds is not None:
            self.finished_submaps.append(grid)
            self.finished_submap_bounds.append(old_bounds)
        grid.recenter(origin_x, origin_y, new_grid)
        self.local_grid = new_grid
        return True

    def _free_ray_cells(self, endpoints, sensor_xy, resolution):
        if endpoints.shape[0] == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        dx = endpoints[:, 0] - sensor_xy[0]
        dy = endpoints[:, 1] - sensor_xy[1]
        lengths = np.hypot(dx, dy)
        max_steps = max(1, int(math.ceil(self.max_scan_range / resolution)))
        steps = np.ceil(lengths / resolution).astype(np.int64)
        steps = np.maximum(steps, 1)
        k = np.arange(max_steps, dtype=np.float64)[None, :]
        counts = steps[:, None].astype(np.float64)
        fraction = (k + 0.5) / counts
        valid = k < counts
        sample_x = sensor_xy[0] + dx[:, None] * fraction
        sample_y = sensor_xy[1] + dy[:, None] * fraction
        return sample_x[valid], sample_y[valid]

    def _ray_endpoints(self, points_world, sensor_xy, ground_z):
        dx = points_world[:, 0] - sensor_xy[0]
        dy = points_world[:, 1] - sensor_xy[1]
        distances = np.hypot(dx, dy)
        z = points_world[:, 2]
        valid = (
            (distances >= self.min_scan_range)
            & (distances <= self.max_scan_range)
            & (z >= ground_z - 0.20)
            & (z <= ground_z + self.max_height)
        )
        obstacles = valid & (z > ground_z + self.obstacle_height)
        ground = valid & (
            np.abs(z - ground_z) <= self.ground_tolerance
        )
        obstacle_points = points_world[obstacles, :2]
        ground_points = points_world[ground, :2]
        obstacle_distances = distances[obstacles]
        ground_distances = distances[ground]
        obstacle_ends = _pick_by_angle(
            obstacle_points,
            sensor_xy,
            obstacle_distances,
            self.ray_angle_bins,
            farthest=False,
        )
        ground_ends = _pick_by_angle(
            ground_points,
            sensor_xy,
            ground_distances,
            self.ray_angle_bins,
            farthest=True,
        )
        if obstacle_ends.size and ground_ends.size:
            obstacle_angles = np.floor(
                (
                    np.arctan2(
                        obstacle_ends[:, 1] - sensor_xy[1],
                        obstacle_ends[:, 0] - sensor_xy[0],
                    )
                    + math.pi
                )
                / (2.0 * math.pi)
                * self.ray_angle_bins
            ).astype(np.int64)
            ground_angles = np.floor(
                (
                    np.arctan2(
                        ground_ends[:, 1] - sensor_xy[1],
                        ground_ends[:, 0] - sensor_xy[0],
                    )
                    + math.pi
                )
                / (2.0 * math.pi)
                * self.ray_angle_bins
            ).astype(np.int64)
            ground_ends = ground_ends[
                ~np.isin(ground_angles, obstacle_angles)
            ]
        ray_ends = np.vstack([
            part
            for part in (obstacle_ends, ground_ends)
            if part.size
        ]) if obstacle_ends.size or ground_ends.size else np.empty(
            (0, 2),
            dtype=np.float64,
        )
        return ray_ends, obstacle_points, ground_points

    def _apply_grid_update(
        self,
        grid,
        sensor_xy,
        ray_ends,
        obstacle_points,
        ground_points,
    ):
        free_x, free_y = self._free_ray_cells(
            ray_ends,
            sensor_xy,
            grid.resolution,
        )
        if ground_points.size:
            free_x = np.concatenate((free_x, ground_points[:, 0]))
            free_y = np.concatenate((free_y, ground_points[:, 1]))
        free_indices = grid.world_indices(free_x, free_y)
        hit_indices = (
            grid.world_indices(
                obstacle_points[:, 0],
                obstacle_points[:, 1],
            )
            if obstacle_points.size
            else np.empty(0, dtype=np.int64)
        )
        # A cell with an endpoint hit in this sweep is an obstacle for this
        # observation.  Neighboring rays must not subtract a miss from the
        # same cell before the hit is recorded, otherwise a dense, genuine
        # object can remain below threshold forever.
        if hit_indices.size:
            free_indices = np.setdiff1d(
                free_indices,
                hit_indices,
                assume_unique=True,
            )
        free_cells = grid.update_indices(
            free_indices,
            self.miss_delta,
        )
        hit_cells = grid.update_indices(
            hit_indices,
            self.hit_delta,
        )
        return free_cells, hit_cells

    def insert_scan(self, points_body, sensor_pose):
        points_body = np.asarray(points_body, dtype=np.float64)
        if (
            points_body.ndim != 2
            or points_body.shape[1] != 3
            or points_body.shape[0] < 20
        ):
            return False
        finite = np.isfinite(points_body).all(axis=1)
        points_body = points_body[finite]
        if points_body.shape[0] < 20:
            return False

        sensor_x, sensor_y, sensor_z, sensor_yaw = sensor_pose
        cosine = math.cos(sensor_yaw)
        sine = math.sin(sensor_yaw)
        points_world = np.empty_like(points_body)
        points_world[:, 0] = (
            points_body[:, 0] * cosine
            - points_body[:, 1] * sine
            + sensor_x
        )
        points_world[:, 1] = (
            points_body[:, 0] * sine
            + points_body[:, 1] * cosine
            + sensor_y
        )
        points_world[:, 2] = points_body[:, 2] + sensor_z
        ground_z = estimate_ground_z(points_world[:, 2])
        if ground_z is None:
            return False

        self._ensure_maps(sensor_pose)
        recentered = self._maybe_recenter_local(sensor_x, sensor_y)
        sensor_xy = (sensor_x, sensor_y)
        ray_ends, obstacle_points, ground_points = self._ray_endpoints(
            points_world,
            sensor_xy,
            ground_z,
        )
        local_free, local_hits = self._apply_grid_update(
            self.local_grid,
            sensor_xy,
            ray_ends,
            obstacle_points,
            ground_points,
        )
        changed_cells = local_free + local_hits
        if changed_cells > 0:
            self.revision += 1
        self._active_bounds = self._grid_active_bounds(self.local_grid)
        self.last_update = {
            "ground_z": ground_z,
            "points": int(points_world.shape[0]),
            "free_rays": int(ray_ends.shape[0]),
            "obstacles": int(obstacle_points.shape[0]),
            "local_free_cells": local_free,
            "local_hit_cells": local_hits,
            "local_recentered": bool(recentered),
            "changed_cells": changed_cells,
        }
        return True

    def transform_world(self, dx, dy, yaw):
        """Move all probability grids owned by this mapping epoch."""
        dx = float(dx)
        dy = float(dy)
        yaw = float(yaw)
        if not all(math.isfinite(value) for value in (dx, dy, yaw)):
            raise ValueError("BEV correction must be finite")
        if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(yaw) < 1e-12:
            return 0

        changed = 0
        for grid in self.finished_submaps:
            changed += grid.transform_world(dx, dy, yaw)
        if self.local_grid is not None:
            changed += self.local_grid.transform_world(
                dx,
                dy,
                yaw,
            )
        self.finished_submap_bounds = [
            self._grid_active_bounds(grid)
            for grid in self.finished_submaps
        ]
        self._active_bounds = (
            self._grid_active_bounds(self.local_grid)
            if self.local_grid is not None
            else None
        )
        self.revision += 1
        self.last_update = {
            "world_correction": True,
            "corrected_cells": int(changed),
            "correction_translation_m": math.hypot(dx, dy),
            "correction_yaw_deg": math.degrees(yaw),
        }
        return changed

    @property
    def ready(self):
        return self.local_grid is not None

    def local_masks(self, sensor_pose, range_m, size):
        if self.local_grid is None:
            return None
        sensor_x, sensor_y, _, sensor_yaw = sensor_pose
        pixels_per_m = float(size) / float(range_m)
        center = size // 2
        yy, xx = np.mgrid[0:size, 0:size]
        forward = (center - yy) / pixels_per_m
        left = (center - xx) / pixels_per_m
        cosine = math.cos(sensor_yaw)
        sine = math.sin(sensor_yaw)
        world_x = sensor_x + forward * cosine - left * sine
        world_y = sensor_y + forward * sine + left * cosine
        scores, inside = self.local_grid.sample_world(world_x, world_y)
        free = (
            inside
            & (scores <= self.free_threshold)
        ).astype(np.uint8) * 255
        occupied = (
            inside
            & (scores >= self.occupied_threshold)
        ).astype(np.uint8) * 255
        return free, occupied

    def sample_global(self, world_x, world_y):
        if self.local_grid is None:
            return None
        world_x = np.asarray(world_x, dtype=np.float64)
        world_y = np.asarray(world_y, dtype=np.float64)
        score = np.zeros(world_x.shape, dtype=np.float32)
        observed = np.zeros(world_x.shape, dtype=bool)
        flat_world_x = world_x.reshape(-1)
        flat_world_y = world_y.reshape(-1)
        flat_score = score.reshape(-1)
        flat_observed = observed.reshape(-1)
        for submap in self.finished_submaps + [self.local_grid]:
            region = (
                (world_x >= submap.origin_x)
                & (world_x < submap.origin_x + submap.width_m)
                & (world_y >= submap.origin_y)
                & (world_y < submap.origin_y + submap.height_m)
            )
            if not np.any(region):
                continue
            region_indices = np.flatnonzero(region.reshape(-1))
            values, inside = submap.sample_world(
                flat_world_x[region_indices],
                flat_world_y[region_indices],
            )
            has_evidence = inside & (np.abs(values) > 1e-6)
            if not np.any(has_evidence):
                continue
            selected = region_indices[has_evidence]
            incoming = values[has_evidence]
            previously_observed = flat_observed[selected]
            update = ~previously_observed
            if np.any(previously_observed):
                current = flat_score[selected[previously_observed]]
                incoming_existing = incoming[previously_observed]
                same_sign = current * incoming_existing > 0.0
                stronger = same_sign & (
                    np.abs(incoming_existing) > np.abs(current)
                )
                confirmed_clear = (
                    (current >= self.occupied_threshold)
                    & (incoming_existing <= self.confirmed_free_threshold)
                )
                confirmed_obstacle = (
                    (current <= self.free_threshold)
                    & (incoming_existing >= self.occupied_threshold)
                )
                update[previously_observed] = (
                    stronger | confirmed_clear | confirmed_obstacle
                )
            flat_score[selected[update]] = incoming[update]
            flat_observed[selected] = True
        return score, observed


class IncrementalGlobalBEV:
    """Sparse log-odds grid accumulated from filtered local BEV views.

    Local submaps are committed in world coordinates.  The store has no fixed
    world origin: new 5 m tiles are allocated only when observations reach
    them, so the global map expands incrementally and keeps all earlier roads
    and obstacles for the lifetime of the process.
    """

    def __init__(
        self,
        resolution=0.1,
        hit_probability=0.72,
        miss_probability=0.38,
        min_log_odds=-4.0,
        max_log_odds=4.0,
        tile_size_cells=50,
    ):
        if resolution <= 0.0:
            raise ValueError("resolution must be positive")
        if tile_size_cells < 8:
            raise ValueError("tile_size_cells must be at least 8")
        if not 0.0 < hit_probability < 1.0:
            raise ValueError("hit_probability must be in (0, 1)")
        if not 0.0 < miss_probability < 1.0:
            raise ValueError("miss_probability must be in (0, 1)")
        if min_log_odds >= max_log_odds:
            raise ValueError("invalid log-odds bounds")
        self.resolution = float(resolution)
        self.hit_delta = _logit(hit_probability)
        self.miss_delta = _logit(miss_probability)
        self.min_log_odds = float(min_log_odds)
        self.max_log_odds = float(max_log_odds)
        self.tile_size_cells = int(tile_size_cells)
        self.tiles = {}
        self.revision = 0
        self.commit_count = 0
        self.last_commit = {}

    def _tile(self, tile_x, tile_y):
        key = (int(tile_x), int(tile_y))
        tile = self.tiles.get(key)
        if tile is None:
            tile = np.zeros(
                (
                    self.tile_size_cells,
                    self.tile_size_cells,
                ),
                dtype=np.float32,
            )
            self.tiles[key] = tile
        return tile

    def update_world(self, world_x, world_y, delta):
        world_x = np.asarray(
            world_x,
            dtype=np.float64,
        ).reshape(-1)
        world_y = np.asarray(
            world_y,
            dtype=np.float64,
        ).reshape(-1)
        valid = (
            np.isfinite(world_x)
            & np.isfinite(world_y)
        )
        if not np.any(valid):
            return 0
        ix = np.floor(
            world_x[valid] / self.resolution
        ).astype(np.int64)
        iy = np.floor(
            world_y[valid] / self.resolution
        ).astype(np.int64)
        tile_x = np.floor_divide(
            ix,
            self.tile_size_cells,
        )
        tile_y = np.floor_divide(
            iy,
            self.tile_size_cells,
        )
        tile_coords = np.unique(
            np.column_stack((tile_x, tile_y)),
            axis=0,
        )
        changed = 0
        for tx, ty in tile_coords:
            selected = (tile_x == tx) & (tile_y == ty)
            local_x = (
                ix[selected]
                - int(tx) * self.tile_size_cells
            )
            local_y = (
                iy[selected]
                - int(ty) * self.tile_size_cells
            )
            flat = np.unique(
                local_y * self.tile_size_cells + local_x
            )
            tile = self._tile(tx, ty)
            view = tile.reshape(-1)
            previous = view[flat]
            updated = np.clip(
                previous + float(delta),
                self.min_log_odds,
                self.max_log_odds,
            )
            changed += int(
                np.count_nonzero(updated != previous)
            )
            view[flat] = updated
        return changed

    def transform_world(self, dx, dy, yaw):
        """Transform the complete sparse probability map in world coordinates."""
        dx = float(dx)
        dy = float(dy)
        yaw = float(yaw)
        if not all(math.isfinite(value) for value in (dx, dy, yaw)):
            raise ValueError("incremental BEV correction must be finite")
        if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(yaw) < 1e-12:
            return 0

        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        transformed = {}
        corrected_cells = 0
        for (tile_x, tile_y), tile in self.tiles.items():
            local_y, local_x = np.nonzero(
                np.abs(tile) > 1e-6
            )
            if local_x.size == 0:
                continue
            global_ix = (
                int(tile_x) * self.tile_size_cells
                + local_x.astype(np.int64)
            )
            global_iy = (
                int(tile_y) * self.tile_size_cells
                + local_y.astype(np.int64)
            )
            old_x = (
                global_ix.astype(np.float64) + 0.5
            ) * self.resolution
            old_y = (
                global_iy.astype(np.float64) + 0.5
            ) * self.resolution
            new_x = cosine * old_x - sine * old_y + dx
            new_y = sine * old_x + cosine * old_y + dy
            new_ix = np.rint(
                new_x / self.resolution - 0.5
            ).astype(np.int64)
            new_iy = np.rint(
                new_y / self.resolution - 0.5
            ).astype(np.int64)
            new_tile_x = np.floor_divide(
                new_ix,
                self.tile_size_cells,
            )
            new_tile_y = np.floor_divide(
                new_iy,
                self.tile_size_cells,
            )
            old_values = tile[
                local_y,
                local_x,
            ].astype(np.float64)
            for tx, ty in np.unique(
                np.column_stack((new_tile_x, new_tile_y)),
                axis=0,
            ):
                selected = (
                    (new_tile_x == tx)
                    & (new_tile_y == ty)
                )
                local_new_x = (
                    new_ix[selected]
                    - int(tx) * self.tile_size_cells
                )
                local_new_y = (
                    new_iy[selected]
                    - int(ty) * self.tile_size_cells
                )
                key = (int(tx), int(ty))
                sums, counts = transformed.setdefault(
                    key,
                    (
                        np.zeros(
                            (
                                self.tile_size_cells,
                                self.tile_size_cells,
                            ),
                            dtype=np.float64,
                        ),
                        np.zeros(
                            (
                                self.tile_size_cells,
                                self.tile_size_cells,
                            ),
                            dtype=np.float64,
                        ),
                    ),
                )
                np.add.at(
                    sums,
                    (local_new_y, local_new_x),
                    old_values[selected],
                )
                np.add.at(
                    counts,
                    (local_new_y, local_new_x),
                    1.0,
                )
                corrected_cells += int(
                    np.count_nonzero(selected)
                )

        new_tiles = {}
        for key, (sums, counts) in transformed.items():
            occupied = counts > 0.0
            sums[occupied] /= counts[occupied]
            new_tiles[key] = np.clip(
                sums,
                self.min_log_odds,
                self.max_log_odds,
            ).astype(np.float32)
        self.tiles = new_tiles
        self.revision += 1
        self.last_commit = {
            "world_correction": True,
            "corrected_cells": int(corrected_cells),
            "correction_translation_m": math.hypot(dx, dy),
            "correction_yaw_deg": math.degrees(yaw),
            "tiles": int(len(self.tiles)),
        }
        return int(corrected_cells)

    def update_masks(
        self,
        road_mask,
        obstacle_mask,
        *,
        origin_x,
        origin_y,
        view_range_m,
    ):
        road = (
            np.asarray(road_mask, dtype=np.uint8) > 0
        )
        obstacle = (
            np.asarray(obstacle_mask, dtype=np.uint8) > 0
        )
        if road.shape != obstacle.shape:
            raise ValueError(
                "road and obstacle masks must have equal shape"
            )
        obstacle &= ~road
        cells = int(road.shape[0])
        resolution = float(view_range_m) / float(cells)
        coordinates = (
            np.arange(cells, dtype=np.float64) + 0.5
        ) * resolution
        world_x = float(origin_x) + coordinates[None, :]
        world_y = (
            float(origin_y)
            + float(view_range_m)
            - coordinates[:, None]
        )
        world_x, world_y = np.broadcast_arrays(
            world_x,
            world_y,
        )
        road_y, road_x = np.nonzero(road)
        obstacle_y, obstacle_x = np.nonzero(obstacle)
        updated_road = self.update_world(
            world_x[road_y, road_x]
            if road_x.size
            else np.empty(0),
            world_y[road_y, road_x]
            if road_y.size
            else np.empty(0),
            self.miss_delta,
        )
        updated_obstacle = self.update_world(
            world_x[obstacle_y, obstacle_x]
            if obstacle_x.size
            else np.empty(0),
            world_y[obstacle_y, obstacle_x]
            if obstacle_y.size
            else np.empty(0),
            self.hit_delta,
        )
        updated = updated_road + updated_obstacle
        if updated > 0:
            self.revision += 1
        self.commit_count += 1
        self.last_commit = {
            "road_cells": int(road_x.size),
            "obstacle_cells": int(obstacle_x.size),
            "changed_cells": int(updated),
            "tiles": int(len(self.tiles)),
        }
        return dict(self.last_commit)

    def sample_world(self, world_x, world_y):
        world_x = np.asarray(
            world_x,
            dtype=np.float64,
        )
        world_y = np.asarray(
            world_y,
            dtype=np.float64,
        )
        scores = np.zeros(world_x.shape, dtype=np.float32)
        inside = np.zeros(world_x.shape, dtype=bool)
        ix = np.floor(
            world_x / self.resolution
        ).astype(np.int64)
        iy = np.floor(
            world_y / self.resolution
        ).astype(np.int64)
        for (tx, ty), tile in self.tiles.items():
            min_x = int(tx) * self.tile_size_cells
            min_y = int(ty) * self.tile_size_cells
            max_x = min_x + self.tile_size_cells
            max_y = min_y + self.tile_size_cells
            region = (
                (ix >= min_x)
                & (ix < max_x)
                & (iy >= min_y)
                & (iy < max_y)
            )
            if not np.any(region):
                continue
            local_x = ix[region] - min_x
            local_y = iy[region] - min_y
            scores[region] = tile[local_y, local_x]
            inside[region] = True
        return scores, inside

    def active_bounds(self):
        min_ix = None
        max_ix = None
        min_iy = None
        max_iy = None
        for (tx, ty), tile in self.tiles.items():
            local_y, local_x = np.nonzero(
                np.abs(tile) > 1e-6
            )
            if local_x.size == 0:
                continue
            x0 = (
                int(tx) * self.tile_size_cells
                + int(local_x.min())
            )
            x1 = (
                int(tx) * self.tile_size_cells
                + int(local_x.max())
                + 1
            )
            y0 = (
                int(ty) * self.tile_size_cells
                + int(local_y.min())
            )
            y1 = (
                int(ty) * self.tile_size_cells
                + int(local_y.max())
                + 1
            )
            min_ix = x0 if min_ix is None else min(min_ix, x0)
            max_ix = x1 if max_ix is None else max(max_ix, x1)
            min_iy = y0 if min_iy is None else min(min_iy, y0)
            max_iy = y1 if max_iy is None else max(max_iy, y1)
        if min_ix is None:
            return None
        return (
            min_ix * self.resolution,
            max_ix * self.resolution,
            min_iy * self.resolution,
            max_iy * self.resolution,
        )

