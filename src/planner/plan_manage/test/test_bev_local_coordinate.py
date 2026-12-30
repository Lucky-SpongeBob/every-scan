from pathlib import Path
import math
import sys
import threading
from collections import deque
from types import SimpleNamespace

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from bev_map_node import (  # noqa: E402
    BevMapNode,
    build_global_safety_image,
    clean_geometric_bev_masks,
    estimate_corridor_yaw,
    focus_geometric_bev_on_corridor,
    transform_xyz_points,
)
from cartographer_bev_map import (  # noqa: E402
    CartographerBEVMapper,
    IncrementalGlobalBEV,
)


def _pointcloud(points, frame_id="body", stamp_ns=None):
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=frame_id,
            stamp=(
                None
                if stamp_ns is None
                else SimpleNamespace(
                    sec=int(stamp_ns // 1_000_000_000),
                    nanosec=int(stamp_ns % 1_000_000_000),
                )
            ),
        ),
        fields=[
            SimpleNamespace(name="x", offset=0, datatype=7),
            SimpleNamespace(name="y", offset=4, datatype=7),
            SimpleNamespace(name="z", offset=8, datatype=7),
        ],
        width=len(points),
        height=1,
        point_step=12,
        data=np.asarray(points, dtype="<f4").tobytes(),
    )


def _odom(x, y):
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        )
    )


def _stamped_odom(stamp_ns, x=0.0, y=0.0):
    message = _odom(x, y)
    message.header = SimpleNamespace(
        stamp=SimpleNamespace(
            sec=int(stamp_ns // 1_000_000_000),
            nanosec=int(stamp_ns % 1_000_000_000),
        )
    )
    return message


def test_global_safety_image_preserves_occupancy_before_annotation():
    road = np.zeros((40, 50), dtype=np.uint8)
    obstacle = np.zeros_like(road)
    unknown = np.zeros_like(road)
    road[14:35, 8:45] = 255
    obstacle[5:10, 20:25] = 255
    unknown[:, :4] = 255
    road[7, 22] = 255

    image = build_global_safety_image(road, obstacle, unknown)

    assert image.shape == (40, 50, 3)
    assert tuple(image[7, 22]) == (48, 48, 92)
    assert tuple(image[7, 2]) == (24, 24, 26)
    assert tuple(image[20, 30]) == (120, 170, 105)


def test_local_bev_does_not_shift_body_points_by_world_odom():
    grid_y, grid_x = np.mgrid[:6, :6]
    ground = np.column_stack(
        (
            1.0 + grid_x.ravel() * 0.08,
            -0.2 + grid_y.ravel() * 0.08,
            np.zeros(36),
        )
    )
    obstacle = np.asarray([[2.5, 0.0, 0.8]] * 8)
    cloud = _pointcloud(np.vstack((ground, obstacle)), frame_id="body")
    node = BevMapNode.__new__(BevMapNode)

    layers = node._local_layers(
        cloud,
        _odom(10.0, -5.0),
        size=200,
        range_m=10.0,
    )

    assert layers is not None
    road, obstacle_mask = layers
    center = 100
    pixels_per_m = 20.0
    ground_v = center - int(round(1.0 * pixels_per_m))
    ground_u = center
    obstacle_v = center - int(round(2.5 * pixels_per_m))
    assert road[ground_v, ground_u] > 0
    assert obstacle_mask[obstacle_v, center] > 0


def test_world_pointcloud_still_uses_odom_pose_for_local_bev():
    grid_y, grid_x = np.mgrid[:6, :6]
    ground_world = np.column_stack(
        (
            11.0 + (grid_x.ravel() - 2.5) * 0.08,
            -5.0 + (grid_y.ravel() - 2.5) * 0.08,
            np.zeros(36),
        )
    )
    cloud = _pointcloud(ground_world, frame_id="world")
    node = BevMapNode.__new__(BevMapNode)

    layers = node._local_layers(
        cloud,
        _odom(10.0, -5.0),
        size=200,
        range_m=10.0,
    )

    assert layers is not None
    road, _ = layers
    center = 100
    pixels_per_m = 20.0
    ground_v = center - int(round(1.0 * pixels_per_m))
    assert road[ground_v, center] > 0


def test_body_cloud_is_transformed_through_body_to_base_tf():
    grid_y, grid_x = np.mgrid[:8, :8]
    ground_body = np.column_stack(
        (
            1.0 + grid_x.ravel() * 0.03,
            -0.1 + grid_y.ravel() * 0.03,
            np.zeros(64),
        )
    )
    obstacle_body = np.asarray([[2.0, 0.0, 0.8]] * 12)
    cloud = _pointcloud(
        np.vstack((ground_body, obstacle_body)),
        frame_id="body",
    )
    node = BevMapNode.__new__(BevMapNode)
    quaternion = SimpleNamespace(
        x=0.0,
        y=0.0,
        z=np.sqrt(0.5),
        w=np.sqrt(0.5),
    )
    translation = SimpleNamespace(x=0.0, y=0.0, z=0.0)

    class FakeBuffer:
        @staticmethod
        def lookup_transform(*_args, **_kwargs):
            return SimpleNamespace(
                transform=SimpleNamespace(
                    rotation=quaternion,
                    translation=translation,
                )
            )

    node.tf_buffer = FakeBuffer()
    layers = node._local_layers(
        cloud,
        _odom(10.0, -5.0),
        size=200,
        range_m=10.0,
    )

    assert layers is not None
    road, obstacle_mask = layers
    center = 100
    pixels_per_m = 20.0
    # Body +X rotates to base +Y (image left) through the 90-degree TF.
    ground_u = int(round(center - 1.0 * pixels_per_m))
    obstacle_u = int(round(center - 2.0 * pixels_per_m))
    assert road[center, ground_u] > 0
    assert obstacle_mask[center, obstacle_u] > 0


def test_transform_xyz_points_applies_rotation_and_translation():
    transform = SimpleNamespace(
        rotation=SimpleNamespace(
            x=0.0,
            y=0.0,
            z=np.sqrt(0.5),
            w=np.sqrt(0.5),
        ),
        translation=SimpleNamespace(x=1.0, y=2.0, z=3.0),
    )

    transformed = transform_xyz_points([[1.0, 0.0, 0.0]], transform)

    assert np.allclose(transformed[0], [1.0, 3.0, 3.0])


def _global_node(
    *,
    map_size=30.0,
    local_size=10.0,
    occupied_threshold=1.05,
):
    node = BevMapNode.__new__(BevMapNode)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        global_map_size_m=map_size,
        global_local_map_size_m=local_size,
        global_resolution_m=0.1,
        global_lidar_min_range_m=0.25,
        global_lidar_max_range_m=8.0,
        global_lidar_max_height_m=1.6,
        global_ray_angle_bins=360,
        global_update_interval_s=0.0,
        global_pose_max_skew_s=0.5,
        global_focus_range_m=12.0,
        global_corridor_half_width_m=0.95,
        global_corridor_obstacle_margin_m=0.30,
        global_corridor_directional_length_m=1.20,
        global_obstacle_support_cell_m=0.12,
        global_min_support_points=2,
        map_robot_clearance_m=0.42,
    )
    node.global_mapper = CartographerBEVMapper(
        local_resolution=0.1,
        local_size_m=local_size,
        global_resolution=0.1,
        global_size_m=map_size,
        occupied_threshold=occupied_threshold,
        free_threshold=-0.15,
        confirmed_free_threshold=-1.0,
        max_scan_range=8.0,
        min_scan_range=0.25,
        obstacle_height=0.18,
        ground_tolerance=0.14,
        max_height=1.6,
        ray_angle_bins=360,
    )
    node.incremental_global = IncrementalGlobalBEV(
        resolution=0.1,
        hit_probability=0.78,
        miss_probability=0.38,
    )
    node.tf_buffer = None
    node.latest_odom = None
    node.odom_history_limit = 10
    node.odom_history = deque()
    node.global_last_update_monotonic = None
    node.global_last_cloud_stamp = None
    node.global_last_update_result = {}
    node.global_incremental_status = {}
    node.mapping_epoch = 0
    node.mapping_layers = {
        0: (
            node.global_mapper,
            node.incremental_global,
        )
    }
    node.pending_mapping_corrections = deque()
    node.applied_pose_correction_stamps = set()
    node.applied_pose_correction_stamp_order = deque()
    node.pose_reset_epoch = None
    node.pose_reset_count = 0
    node.pose_reset_pending = False
    node.pose_reset_min_cloud_stamp_ns = None
    node.pose_reset_status = {}
    node.pose_correction_pending = False
    node.pose_correction_min_cloud_stamp_ns = None
    node.pose_correction_count = 0
    node.pose_correction_status = {}
    return node


def test_odom_callback_handles_out_of_order_sample_when_history_is_full():
    node = _global_node()
    node.odom_history_limit = 4
    second = 1_000_000_000

    for factor in (1, 2, 3, 4):
        node.odom_callback(_stamped_odom(factor * second))

    node.odom_callback(_stamped_odom(int(2.5 * second)))
    assert [item[0] for item in node.odom_history] == [
        2 * second,
        int(2.5 * second),
        3 * second,
        4 * second,
    ]

    node.odom_callback(_stamped_odom(3 * second, x=7.0))
    assert [item[0] for item in node.odom_history] == [
        2 * second,
        int(2.5 * second),
        3 * second,
        4 * second,
    ]
    assert node.odom_history[2][1] == 7.0

    node.odom_callback(_stamped_odom(second // 2))
    assert len(node.odom_history) == 4
    node.odom_callback(_stamped_odom(5 * second))
    assert [item[0] for item in node.odom_history] == [
        int(2.5 * second),
        3 * second,
        4 * second,
        5 * second,
    ]


def _ground_scan(obstacle=None):
    grid_y, grid_x = np.mgrid[-4:5, -5:6]
    ground = np.column_stack(
        (
            grid_x.ravel() * 0.45,
            grid_y.ravel() * 0.45,
            np.zeros(grid_x.size),
        )
    )
    if obstacle is None:
        return ground
    return np.vstack(
        (
            ground,
            np.tile(np.asarray([obstacle[0], obstacle[1], 0.65]), (12, 1)),
        )
    )


def test_geometry_cleanup_removes_spurs_and_preserves_main_structures():
    road = np.zeros((100, 100), dtype=np.uint8)
    obstacle = np.zeros_like(road)
    road[18:82, 15:85] = 255
    obstacle[35:47, 62:72] = 255
    obstacle[10, 10] = 255
    obstacle[80:83, 20] = 255
    obstacle[20, 20:25] = 255

    cleaned_road, cleaned_obstacle, cleaned_unknown = (
        clean_geometric_bev_masks(road, obstacle, 0.1)
    )

    assert cleaned_road[50, 30] == 255
    assert cleaned_obstacle[38:44, 65:69].all()
    assert cleaned_obstacle[10, 10] == 0
    assert cleaned_obstacle[80:83, 20].sum() == 0
    assert cleaned_obstacle[20, 20:25].sum() == 0
    assert cleaned_unknown[10, 10] == 255


def test_global_bev_requires_confirmation_and_free_rays_clear_stale_back_obstacle():
    node = _global_node()
    behind = (-2.0, 0.0)
    scan = _ground_scan(behind)

    assert node._update_global_map(
        _pointcloud(scan, frame_id="base", stamp_ns=1),
        (0.0, 0.0, 0.0),
    )
    scores, inside = node.global_mapper.sample_global(
        np.asarray([behind[0] + 0.05]),
        np.asarray([behind[1] + 0.05]),
    )
    assert inside[0]
    assert scores[0] < node.global_mapper.occupied_threshold

    assert node._update_global_map(
        _pointcloud(scan, frame_id="base", stamp_ns=2),
        (0.0, 0.0, 0.0),
    )
    confirmed, inside = node.global_mapper.sample_global(
        np.asarray([behind[0] + 0.05]),
        np.asarray([behind[1] + 0.05]),
    )
    assert inside[0]
    assert confirmed[0] >= node.global_mapper.occupied_threshold

    for stamp_ns in range(3, 8):
        assert node._update_global_map(
            _pointcloud(
                _ground_scan(None),
                frame_id="base",
                stamp_ns=stamp_ns,
            ),
            (0.0, 0.0, 0.0),
        )
    cleared, inside = node.global_mapper.sample_global(
        np.asarray([behind[0] + 0.05]),
        np.asarray([behind[1] + 0.05]),
    )
    assert inside[0]
    assert cleared[0] <= node.global_mapper.free_threshold


def test_pose_reset_archives_active_submap_and_rejects_cross_epoch_cloud():
    node = _global_node()
    node.pose_reset_callback(SimpleNamespace(data=1))
    scan = _ground_scan((2.0, 0.0))
    assert node.global_mapper.insert_scan(scan, (0.0, 0.0, 0.0, 0.0))
    node.odom_history.append((5_000_000_000, 0.0, 0.0, 0.0, 0.0))
    messages = []
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda message: messages.append(message)
    )

    node.pose_reset_callback(SimpleNamespace(data=2))

    assert node.pose_reset_epoch == 2
    assert node.mapping_epoch == 2
    assert node.pose_reset_count == 1
    assert node.pose_reset_pending is True
    assert not node.odom_history
    assert node.global_mapper.local_grid is None
    assert len(node.mapping_layers) == 2
    assert (
        node.mapping_layers[1][0].local_grid
        is not None
    )
    assert messages

    node.pose_reset_pending = False
    node.pose_reset_min_cloud_stamp_ns = 6_000_000_000
    node.odom_history.append((6_000_000_000, 0.0, 0.0, 0.0, 0.0))
    stale = _pointcloud(scan, frame_id="base", stamp_ns=5_500_000_000)
    current = _pointcloud(scan, frame_id="base", stamp_ns=6_100_000_000)
    assert node._pose_for_cloud(stale, (0.0, 0.0, 0.0)) is None
    assert node._pose_for_cloud(current, (0.0, 0.0, 0.0)) is not None


def test_pose_correction_moves_only_its_tagged_bev_epoch():
    node = _global_node()
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda message: None,
        error=lambda message: None,
    )
    node.pose_reset_callback(SimpleNamespace(data=1))
    node.incremental_global.update_world(
        np.asarray([1.05]),
        np.asarray([0.05]),
        2.0,
    )
    node.pose_reset_callback(SimpleNamespace(data=2))
    assert node.mapping_epoch == 2
    node.incremental_global.update_world(
        np.asarray([1.05]),
        np.asarray([0.05]),
        2.0,
    )
    node.pose_correction_pending = False
    correction = SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=10, nanosec=0),
            frame_id="world",
        ),
        child_frame_id="epoch:1",
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=1.0, y=0.0),
            rotation=SimpleNamespace(
                x=0.0,
                y=0.0,
                z=0.0,
                w=1.0,
            ),
        ),
    )

    node.pose_correction_callback(correction)

    first_scores, first_inside = (
        node.mapping_layers[1][1].sample_world(
            np.asarray([2.05]),
            np.asarray([0.05]),
        )
    )
    second_scores, second_inside = (
        node.mapping_layers[2][1].sample_world(
            np.asarray([1.05]),
            np.asarray([0.05]),
        )
    )
    assert first_inside[0]
    assert first_scores[0] > 1.0
    assert second_inside[0]
    assert second_scores[0] > 1.0
    assert node.pose_correction_count == 1
    assert node.pose_correction_pending is False


def test_global_layers_render_finished_history_with_clean_metric_masks():
    node = _global_node(
        map_size=30.0,
        local_size=6.0,
    )
    node.global_mapper._ensure_maps(
        (0.0, 0.0, 0.0, 0.0)
    )
    old = node.global_mapper.local_grid
    old_ix = int(
        ((0.05 - old.origin_x) / old.resolution)
    )
    old_iy = int(
        ((0.05 - old.origin_y) / old.resolution)
    )
    old.values[
        old_iy:old_iy + 4,
        old_ix:old_ix + 4,
    ] = 2.0
    node.global_mapper._maybe_recenter_local(4.0, 0.0)
    assert node.global_mapper.finished_submaps

    cloud = _pointcloud(
        _ground_scan(None) + np.asarray([4.0, 0.0, 0.0]),
        frame_id="base",
        stamp_ns=10,
    )
    layers = node._global_layers(
        cloud,
        (4.0, 0.0, 0.0),
        size=300,
    )

    assert layers is not None
    road, obstacle, unknown, center_x, center_y, view_range = layers
    assert road.shape == (300, 300)
    assert np.any(road > 0)
    assert np.any(unknown > 0)
    assert abs(4.0 - center_x) <= view_range / 2.0
    assert abs(0.0 - center_y) <= view_range / 2.0
    assert view_range >= 12.0
    assert node.incremental_global.commit_count == 1
    retained, inside = node.global_mapper.sample_global(
        np.asarray([0.25]),
        np.asarray([0.25]),
    )
    assert inside[0]
    assert retained[0] == 2.0
    safety = build_global_safety_image(
        road,
        obstacle,
        unknown,
    )
    assert np.any(np.all(safety == (120, 170, 105), axis=2))


def test_global_layers_keep_world_y_up_matching_robot_marker():
    node = _global_node(
        map_size=30.0,
        local_size=10.0,
    )
    node.global_mapper._ensure_maps(
        (0.0, 0.0, 0.0, 0.0)
    )
    grid = node.global_mapper.local_grid
    obstacle_ix = int(
        ((0.05 - grid.origin_x) / grid.resolution)
    )
    obstacle_iy = int(
        ((2.05 - grid.origin_y) / grid.resolution)
    )
    grid.values[
        obstacle_iy:obstacle_iy + 4,
        obstacle_ix:obstacle_ix + 4,
    ] = 2.0
    center_ix = int(
        ((0.05 - grid.origin_x) / grid.resolution)
    )
    center_iy = int(
        ((0.05 - grid.origin_y) / grid.resolution)
    )
    grid.values[
        center_iy:center_iy + 24,
        center_ix - 4:center_ix + 5,
    ] = -2.0
    grid.values[
        obstacle_iy:obstacle_iy + 4,
        obstacle_ix:obstacle_ix + 4,
    ] = 2.0
    node.global_mapper._active_bounds = (
        node.global_mapper._grid_active_bounds(grid)
    )
    stamp_ns = 99
    node.global_last_cloud_stamp = ("stamp", stamp_ns)
    cloud = _pointcloud(
        _ground_scan(None),
        frame_id="base",
        stamp_ns=stamp_ns,
    )

    layers = node._global_layers(
        cloud,
        (0.0, 0.0, np.pi / 2.0),
        size=400,
    )

    assert layers is not None
    _, obstacle, _, center_x, center_y, view_range = layers
    obstacle_v, obstacle_u = np.nonzero(obstacle > 0)
    assert obstacle_v.size > 0
    pixels_per_m = 400.0 / view_range
    robot_v = 200.0 + (
        center_y - 0.0
    ) * pixels_per_m
    # The obstacle is north (+Y) of the robot, so it must be above the robot
    # (smaller image row), matching the arrow's image coordinate convention.
    assert float(np.median(obstacle_v)) < robot_v


def test_corridor_filter_removes_side_branches_and_unrelated_obstacles():
    road = np.zeros((120, 120), dtype=np.uint8)
    obstacle = np.zeros_like(road)
    road[56:65, 10:111] = 255
    road[20:101, 56:65] = 255
    obstacle[52:56, 10:111] = 255
    obstacle[20:31, 20:31] = 255

    filtered_road, filtered_obstacle = (
        focus_geometric_bev_on_corridor(
            road,
            obstacle,
            0.1,
            robot_pixel=(60, 60),
            robot_yaw=0.0,
            corridor_mask=np.ones_like(road, dtype=bool),
            obstacle_margin_m=0.40,
            directional_length_m=1.20,
        )
    )

    # The horizontal main corridor remains; the perpendicular side branch
    # and the unrelated obstacle cluster do not spread away from the corridor.
    assert filtered_road[60, 80] == 255
    assert filtered_road[20, 60] == 0
    assert filtered_obstacle[54, 60] == 255
    assert filtered_obstacle[25, 25] == 0


def test_corridor_orientation_comes_from_dominant_road_axis():
    road = np.zeros((160, 160), dtype=np.uint8)
    road[72:88, 10:151] = 255
    road[35:126, 76:84] = 255

    yaw = estimate_corridor_yaw(
        road,
        0.1,
        robot_pixel=(80, 80),
        fallback_yaw=np.pi / 2.0,
    )

    # The long horizontal corridor wins even if the robot heading currently
    # points across it.
    assert abs(math.sin(yaw)) < 0.12


def test_global_cloud_conversion_uses_body_to_base_for_dual_lidar():
    node = _global_node()
    quaternion = SimpleNamespace(
        x=0.0,
        y=0.0,
        z=np.sqrt(0.5),
        w=np.sqrt(0.5),
    )
    translation = SimpleNamespace(x=0.0, y=0.0, z=0.0)

    class FakeBuffer:
        @staticmethod
        def lookup_transform(*_args, **_kwargs):
            return SimpleNamespace(
                transform=SimpleNamespace(
                    rotation=quaternion,
                    translation=translation,
                )
            )

    node.tf_buffer = FakeBuffer()
    cloud = _pointcloud([[1.0, 0.0, 0.3]])
    converted = node._cloud_points_in_robot_frame(
        cloud,
        np.asarray([[1.0, 0.0, 0.3]]),
        (0.0, 0.0, 0.0, 0.0),
    )
    assert np.allclose(converted[0], [0.0, 1.0, 0.3])


def test_global_pose_is_interpolated_at_dual_lidar_cloud_time():
    node = _global_node()
    second = 1_000_000_000
    node.odom_history.extend(
        [
            (second, 0.0, 0.0, 0.0, 0.0),
            (
                2 * second,
                2.0,
                0.0,
                0.2,
                np.pi / 2.0,
            ),
        ]
    )
    cloud = _pointcloud(
        _ground_scan(None),
        frame_id="base",
        stamp_ns=int(1.5 * second),
    )

    pose = node._pose_for_cloud(
        cloud,
        (9.0, 9.0, 9.0, 9.0),
    )

    assert np.allclose(pose, [1.0, 0.0, np.pi / 4.0, 0.1])
