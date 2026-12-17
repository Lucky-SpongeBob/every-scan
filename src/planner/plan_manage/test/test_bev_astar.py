from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from bev_astar import plan_bev_path  # noqa: E402


def test_bev_astar_guides_path_toward_corridor_center():
    height, width = 40, 12
    ground = np.zeros((height, width), dtype=np.float32)
    ground[1:39, 1:11] = 1.0
    obstacle = np.zeros_like(ground)
    points, _, message = plan_bev_path(
        ground,
        obstacle,
        0.5,
        0.5,
        0.1,
        (0.0, 0.0),
        (0.25, 0.25),
        (0.25, 3.75),
        robot_radius_m=0.1,
    )
    assert points is not None, message
    # Without a clearance cost this is a straight x=0.25 m line near the wall.
    # The guided route should bow toward the corridor center and return to goal.
    assert max(point[0] for point in points) > 0.45
    assert points[0] == (0.25, 0.25)
    assert points[-1] == (0.25, 3.75)


def test_bev_astar_prefers_wider_opening_over_short_narrow_gap():
    height, width = 20, 25
    ground = np.ones((height, width), dtype=np.float32)
    for row in (0, height - 1):
        ground[row, :] = 0.0
    ground[:, 0] = 0.0
    ground[:, -1] = 0.0
    ground[:, 12] = 0.0
    ground[2:5, 12] = 1.0
    ground[9:16, 12] = 1.0
    points, _, message = plan_bev_path(
        ground,
        np.zeros_like(ground),
        0.5,
        0.5,
        0.1,
        (0.0, 0.0),
        (0.55, 0.25),
        (1.95, 0.25),
        robot_radius_m=0.1,
    )
    assert points is not None, message
    # The narrow opening is shorter, but the wider opening has much more
    # clearance and is therefore the safer route.
    assert max(point[1] for point in points) >= 1.0
