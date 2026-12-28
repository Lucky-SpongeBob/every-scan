from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from cartographer_bev_map import (  # noqa: E402
    CartographerBEVMapper,
    IncrementalGlobalBEV,
    LogOddsGrid,
    filter_mapping_points,
    project_scan_to_local_view,
)


def test_ray_insertion_marks_road_and_obstacle():
    mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=10.0,
        global_resolution=0.1,
        global_size_m=20.0,
        ray_angle_bins=72,
    )
    points = np.zeros((40, 3), dtype=np.float64)
    points[:20, 0] = 1.0
    points[:20, 2] = -0.1
    points[20:, 0] = 2.0
    points[20:, 1] = 0.05
    points[20:, 2] = 0.5
    assert mapper.insert_scan(points, (0.0, 0.0, 0.1, 0.0))

    road, obstacle = mapper.local_masks(
        (0.0, 0.0, 0.1, 0.0),
        range_m=6.0,
        size=120,
    )
    center = 60
    pixels_per_m = 120 / 6.0
    assert road[int(round(center - 0.5 * pixels_per_m)), center] == 255
    assert obstacle[
        int(round(center - 2.0 * pixels_per_m)),
        center,
    ] == 255


def test_raw_mapping_filter_removes_range_height_and_isolated_returns():
    wall = np.column_stack(
        (
            np.linspace(1.5, 3.0, 40),
            np.full(40, 2.0),
            np.full(40, 0.55),
        )
    )
    ground = np.column_stack(
        (
            np.linspace(0.5, 4.0, 80),
            np.linspace(-1.0, 1.0, 80),
            np.full(80, -0.22),
        )
    )
    noise = np.array(
        [
            [0.05, 0.0, 0.55],
            [15.0, 0.0, 0.55],
            [1.0, 1.0, 3.0],
            [5.0, -4.0, 0.70],
        ]
    )
    filtered, stats = filter_mapping_points(
        np.vstack((wall, ground, noise)),
        max_range_m=12.0,
    )
    assert filtered is not None
    assert stats["reason"] == "accepted"
    assert len(filtered) == len(wall) + len(ground)
    assert not np.any(
        np.all(np.isclose(filtered, [5.0, -4.0, 0.70]), axis=1)
    )


def test_local_pointcloud_projection_keeps_obstacles_behind_robot():
    points = np.zeros((60, 3), dtype=np.float64)
    points[:30, 0] = -1.0
    points[:30, 1] = np.linspace(-0.5, 0.5, 30)
    points[:30, 2] = 0.0
    points[30:, 0] = -2.0
    points[30:, 1] = 0.0
    points[30:, 2] = 0.5

    layers = project_scan_to_local_view(
        points,
        sensor_pose=(0.0, 0.0, 0.1, 0.0),
        robot_pose=(0.0, 0.0, 0.0, 0.0),
        image_size=120,
        view_range_m=6.0,
    )
    assert layers is not None
    ground, obstacle = layers
    center = 60
    pixels_per_m = 120 / 6.0
    behind_obstacle_row = int(round(center + 2.0 * pixels_per_m))
    assert obstacle[behind_obstacle_row, center] == 255
    assert ground[center, center] == 0


def test_recenter_preserves_overlapping_submap_cells():
    mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=6.0,
        global_size_m=20.0,
        ray_angle_bins=72,
    )
    mapper._ensure_maps((0.0, 0.0, 0.0, 0.0))
    old = mapper.local_grid
    old.values[30, 45] = 2.5
    mapper._maybe_recenter_local(4.0, 0.0)
    new = mapper.local_grid
    world_x = old.origin_x + 45.5 * old.resolution
    world_y = old.origin_y + 30.5 * old.resolution
    scores, inside = new.sample_world(
        np.asarray([world_x]),
        np.asarray([world_y]),
    )
    assert inside[0]
    assert scores[0] == 2.5


def test_world_correction_moves_cartographer_submaps_without_losing_history():
    mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=6.0,
        global_size_m=20.0,
        ray_angle_bins=72,
    )
    scan = np.zeros((40, 3), dtype=np.float64)
    scan[:20, 0] = 3.0
    scan[:20, 2] = 0.0
    scan[20:, 0] = 2.0
    scan[20:, 2] = 0.5
    assert mapper.insert_scan(scan, (0.0, 0.0, 0.1, 0.0))
    assert mapper.transform_world(1.0, 0.0, 0.0) > 0
    assert mapper.local_grid is not None
    scores, inside = mapper.sample_global(
        np.asarray([3.05]),
        np.asarray([0.05]),
    )
    assert inside[0]
    assert scores[0] >= mapper.occupied_threshold


def test_world_correction_moves_probability_cells_and_sparse_tiles():
    grid = LogOddsGrid(
        resolution=0.1,
        width_m=5.0,
        height_m=5.0,
        origin_x=-2.5,
        origin_y=-2.5,
        min_log_odds=-4.0,
        max_log_odds=4.0,
    )
    grid.update_world(
        np.asarray([1.05]),
        np.asarray([0.05]),
        2.0,
    )
    assert grid.transform_world(2.0, 1.0, np.pi / 2.0) == 1
    scores, inside = grid.sample_world(
        np.asarray([1.95]),
        np.asarray([2.05]),
    )
    assert inside[0]
    assert np.isclose(scores[0], 2.0)

    incremental = IncrementalGlobalBEV(resolution=0.1)
    incremental.update_world(
        np.asarray([1.05]),
        np.asarray([0.05]),
        2.0,
    )
    assert (
        incremental.transform_world(
            2.0,
            1.0,
            np.pi / 2.0,
        )
        == 1
    )
    scores, inside = incremental.sample_world(
        np.asarray([1.95]),
        np.asarray([2.05]),
    )
    assert inside[0]
    assert np.isclose(scores[0], 2.0)


def test_miss_updates_can_clear_stale_obstacle():
    mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=10.0,
        global_size_m=20.0,
        ray_angle_bins=72,
    )
    mapper._ensure_maps((0.0, 0.0, 0.0, 0.0))
    grid = mapper.local_grid
    grid.values[40, 60] = 1.0
    world_x = grid.origin_x + 60.5 * grid.resolution
    world_y = grid.origin_y + 40.5 * grid.resolution
    grid.update_world(
        np.asarray([world_x]),
        np.asarray([world_y]),
        mapper.miss_delta,
    )
    assert grid.values[40, 60] < 1.0


def test_global_probability_map_clears_removed_obstacle_with_free_ray():
    mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=10.0,
        global_resolution=0.1,
        global_size_m=20.0,
        ray_angle_bins=72,
    )
    obstacle_scan = np.zeros((40, 3), dtype=np.float64)
    obstacle_scan[:20, 0] = 3.0
    obstacle_scan[:20, 2] = 0.0
    obstacle_scan[20:, 0] = 2.0
    obstacle_scan[20:, 2] = 0.5
    assert mapper.insert_scan(obstacle_scan, (0.0, 0.0, 0.1, 0.0))

    clear_scan = np.zeros((40, 3), dtype=np.float64)
    clear_scan[:, 0] = 3.0
    clear_scan[:, 2] = 0.0
    assert mapper.insert_scan(clear_scan, (0.0, 0.0, 0.1, 0.0))
    scores, inside = mapper.sample_global(
        np.asarray([2.05, 3.05]),
        np.asarray([0.05, 0.05]),
    )
    assert inside.all()
    assert scores[0] < mapper.occupied_threshold
    assert scores[1] <= mapper.free_threshold


def test_global_composite_preserves_history_and_new_submap_updates_overlap():
    mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=6.0,
        global_resolution=0.1,
        global_size_m=20.0,
        ray_angle_bins=72,
    )
    obstacle_scan = np.zeros((40, 3), dtype=np.float64)
    obstacle_scan[:20, 0] = 3.0
    obstacle_scan[:20, 2] = 0.0
    obstacle_scan[20:, 0] = 2.0
    obstacle_scan[20:, 2] = 0.5
    assert mapper.insert_scan(obstacle_scan, (0.0, 0.0, 0.1, 0.0))
    before, inside = mapper.sample_global(
        np.asarray([2.05]),
        np.asarray([0.05]),
    )
    assert inside[0]
    assert before[0] >= mapper.occupied_threshold

    mapper._maybe_recenter_local(4.0, 0.0)
    assert len(mapper.finished_submaps) == 1
    retained, inside = mapper.sample_global(
        np.asarray([2.05]),
        np.asarray([0.05]),
    )
    assert inside[0]
    assert retained[0] == before[0]

    clear_scan = np.zeros((40, 3), dtype=np.float64)
    clear_scan[:, 0] = -2.0
    clear_scan[:, 2] = 0.0
    assert mapper.insert_scan(clear_scan, (4.0, 0.0, 0.1, 0.0))
    weak_update, inside = mapper.sample_global(
        np.asarray([2.05]),
        np.asarray([0.05]),
    )
    assert inside[0]
    assert weak_update[0] == retained[0]

    for _ in range(3):
        assert mapper.insert_scan(clear_scan, (4.0, 0.0, 0.1, 0.0))
    confirmed_update, inside = mapper.sample_global(
        np.asarray([2.05]),
        np.asarray([0.05]),
    )
    assert inside[0]
    assert confirmed_update[0] <= mapper.free_threshold


def test_confirmed_new_obstacle_overrides_historical_free_space():
    mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=6.0,
        global_size_m=20.0,
        ray_angle_bins=72,
    )
    mapper._ensure_maps((0.0, 0.0, 0.0, 0.0))
    old = mapper.local_grid
    old_ix = int((2.05 - old.origin_x) / old.resolution)
    old_iy = int((0.05 - old.origin_y) / old.resolution)
    old.values[old_iy, old_ix] = -2.0
    mapper._maybe_recenter_local(4.0, 0.0)
    new = mapper.local_grid
    new_ix = int((2.05 - new.origin_x) / new.resolution)
    new_iy = int((0.05 - new.origin_y) / new.resolution)
    new.values[new_iy, new_ix] = mapper.hit_delta
    scores, inside = mapper.sample_global(
        np.asarray([2.05]),
        np.asarray([0.05]),
    )
    assert inside[0]
    assert scores[0] >= mapper.occupied_threshold


def test_incremental_global_bev_expands_and_preserves_previous_local_region():
    store = IncrementalGlobalBEV(
        resolution=0.1,
        hit_probability=0.78,
        miss_probability=0.38,
    )
    road = np.zeros((20, 20), dtype=np.uint8)
    obstacle = np.zeros_like(road)
    road[5:15, 5:15] = 255

    store.update_masks(
        road,
        obstacle,
        origin_x=0.0,
        origin_y=0.0,
        view_range_m=2.0,
    )
    first_bounds = store.active_bounds()
    assert first_bounds is not None

    store.update_masks(
        road,
        obstacle,
        origin_x=4.0,
        origin_y=0.0,
        view_range_m=2.0,
    )
    expanded_bounds = store.active_bounds()
    assert expanded_bounds is not None
    assert expanded_bounds[0] == first_bounds[0]
    assert expanded_bounds[1] > first_bounds[1]

    scores, inside = store.sample_world(
        np.asarray([1.0, 5.0]),
        np.asarray([1.0, 1.0]),
    )
    assert inside.all()
    assert np.all(scores <= -0.15)
    assert store.revision == 2
    assert store.commit_count == 2
