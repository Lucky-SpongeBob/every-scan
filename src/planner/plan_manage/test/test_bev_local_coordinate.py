from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from bev_map_node import (  # noqa: E402
    BevMapNode,
    build_global_safety_image,
    transform_xyz_points,
)


def _pointcloud(points, frame_id="body"):
    return SimpleNamespace(
        header=SimpleNamespace(frame_id=frame_id),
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


def test_global_safety_image_preserves_occupancy_before_annotation():
    road = np.zeros((40, 50), dtype=np.uint8)
    obstacle = np.zeros_like(road)
    unknown = np.zeros_like(road)
    road[14:35, 8:45] = 255
    obstacle[5:10, 20:25] = 255
    unknown[:, :4] = 255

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


def test_scan_occupancy_projects_floor_and_obstacles_to_global_cells():
    floor = np.tile(np.asarray([[1.0, 0.0, -0.2]]), (30, 1))
    obstacle = np.tile(np.asarray([[2.0, 0.0, 0.4]]), (30, 1))
    cloud = _pointcloud(
        np.vstack((floor, obstacle)),
        frame_id="world",
    )
    node = BevMapNode.__new__(BevMapNode)
    node.global_ground = np.zeros((30, 30), dtype=np.float32)
    node.global_obstacle = np.zeros_like(node.global_ground)
    node.global_origin = (0.0, 0.0)
    node.global_last_update_pose = None
    node.args = SimpleNamespace(
        global_map_size_m=30.0,
        global_resolution_m=0.1,
        global_update_distance_m=0.12,
        global_update_yaw_deg=2.0,
    )

    node._update_global_map(cloud, (0.0, 0.0, 0.0))

    assert node.global_ground[0, 10] == 1.0
    assert np.isclose(node.global_obstacle[0, 10], -0.4)
    assert node.global_obstacle[0, 20] == 1.0
    assert np.isclose(node.global_ground[0, 20], -0.4)


def test_global_map_uses_remote_update_distance_gate():
    node = BevMapNode.__new__(BevMapNode)
    node.global_ground = np.zeros((60, 60), dtype=np.float32)
    node.global_obstacle = np.zeros_like(node.global_ground)
    node.global_origin = (0.0, 0.0)
    node.global_last_update_pose = None
    node.args = SimpleNamespace(
        global_map_size_m=60.0,
        global_resolution_m=0.1,
        global_update_distance_m=0.12,
        global_update_yaw_deg=2.0,
    )
    cloud = _pointcloud(
        np.vstack(
            (
                np.tile(np.asarray([[1.0, 0.0, 0.0]]), (30, 1)),
                np.tile(np.asarray([[2.0, 0.0, 0.8]]), (30, 1)),
            )
        ),
        frame_id="world",
    )
    node._update_global_map(cloud, (30.0, 30.0, 0.0))
    assert node.global_ground[0, 10] == 1.0

    node._update_global_map(cloud, (30.05, 30.0, 0.0))
    assert node.global_ground[0, 10] == 1.0

    node._update_global_map(cloud, (30.13, 30.0, 0.0))
    assert node.global_ground[0, 10] == 2.0


def test_global_layers_use_accumulated_scores_and_geometric_view_bounds():
    node = BevMapNode.__new__(BevMapNode)
    node.global_ground = np.zeros((1200, 1200), dtype=np.float32)
    node.global_obstacle = np.zeros_like(node.global_ground)
    node.global_origin = (-60.0, -60.0)
    node.global_last_update_pose = (0.0, 0.0, 0.0)
    node.args = SimpleNamespace(
        global_map_size_m=120.0,
        global_resolution_m=0.1,
        global_update_distance_m=0.12,
        global_update_yaw_deg=2.0,
        global_ground_threshold=1.0,
        global_obstacle_threshold=1.0,
    )
    node.global_ground[600:700, 600:700] = 1.0
    node.global_obstacle[650:660, 650:660] = 1.0
    cloud = _pointcloud(
        np.tile([0.0, 0.0, 0.0], (30, 1)),
        frame_id="world",
    )

    layers = node._global_layers(
        cloud,
        (0.0, 0.0, 0.0),
        size=300,
    )

    assert layers is not None
    road, obstacle, unknown, center_x, center_y, view_range = layers
    assert np.any(road > 0)
    assert np.any(obstacle > 0)
    assert np.any(unknown > 0)
    assert 4.0 < center_x < 6.0
    assert 4.0 < center_y < 6.0
    assert view_range == 15.0
