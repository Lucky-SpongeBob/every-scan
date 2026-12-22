from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from bev_map_node import (  # noqa: E402
    BevMapNode,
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
