import math
from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from local_bev_fusion import (  # noqa: E402
    AstraCandidateStabilizer,
    LOCAL_BEV_FREE_BGR,
    LOCAL_BEV_OBSTACLE_BGR,
    FUSION_CANDIDATE_FILL_BGR,
    build_fused_local_bev,
    estimate_lidar_ground_plane,
    ground_height_at,
    rasterize_lidar_evidence,
    rasterize_panorama_road_points_to_local_mask,
    rasterize_panorama_evidence,
    world_xyz_to_robot_local,
)
from panorama_candidates import (  # noqa: E402
    PanoramaCalibration,
    project_body_points_to_panorama,
    project_panorama_candidates,
)


FLOOR_BGR = (185, 190, 190)
WALL_BGR = (35, 45, 80)
UNKNOWN_BGR = (24, 24, 26)


def _open_panorama(reach_m=4.5, width=480, height=240):
    image = np.full((height, width, 3), WALL_BGR, dtype=np.uint8)
    horizon = 0.5
    v = horizon + math.atan(0.45 / reach_m) / math.pi
    first_y = min(height - 1, int(v * (height - 1)))
    image[first_y:, :] = FLOOR_BGR
    return image


def _closed_panorama(width=480, height=240):
    return np.full((height, width, 3), WALL_BGR, dtype=np.uint8)


def _local_bev(size, *, corridor=True, obstacle=False, island=False):
    image = np.full((size, size, 3), UNKNOWN_BGR, dtype=np.uint8)
    center = size // 2
    if corridor:
        image[
            int(size * 0.08) : center + 2,
            center - int(size * 0.13) : center + int(size * 0.13),
        ] = LOCAL_BEV_FREE_BGR
    if island:
        y = int(size * 0.18)
        x = int(size * 0.18)
        image[y - 8 : y + 8, x - 8 : x + 8] = LOCAL_BEV_FREE_BGR
    if obstacle:
        y = center - int(round(2.0 * size / 9.0))
        x = center
        image[y - 3 : y + 4, x - 3 : x + 4] = LOCAL_BEV_OBSTACLE_BGR
    return image


def _near_ground_points():
    grid_y, grid_x = np.mgrid[:6, :6]
    return np.column_stack(
        (
            (grid_x.ravel() - 2.5) * 0.06,
            (grid_y.ravel() - 2.5) * 0.06,
            np.zeros(36),
        )
    )


def _forward_pixel(size, range_m, forward_m, left_m=0.0):
    pixels_per_m = float(size) / float(range_m)
    center = size // 2
    return (
        int(round(center - left_m * pixels_per_m)),
        int(round(center - forward_m * pixels_per_m)),
    )


def _calibrated_panorama():
    rotation = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = [0.050, -0.060, 0.450]
    return PanoramaCalibration(
        width=1920,
        height=960,
        forward_column=960.0,
        horizon_row=480.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=matrix,
    )


def _astra_candidate(candidate_id, forward_m, left_m, col, row):
    return {
        "id": candidate_id,
        "label": "g%d" % candidate_id,
        "forward_m": forward_m,
        "left_m": left_m,
        "radius_m": math.hypot(forward_m, left_m),
        "bearing_deg": math.degrees(math.atan2(left_m, forward_m)),
        "fused_bev_pixel": [col, row],
        "fusion_confidence": 0.9,
        "candidate_source": "astra_kmeans",
    }


def test_panorama_road_points_create_local_candidate_support_mask():
    points = np.asarray(
        [
            [2.0, 0.0, -0.45],
            [2.1, 0.1, -0.45],
            [0.0, 2.0, -0.45],
            [20.0, 0.0, -0.45],
        ],
        dtype=np.float64,
    )

    mask, summary = rasterize_panorama_road_points_to_local_mask(
        points,
        size=120,
        range_m=6.0,
    )

    assert mask.shape == (120, 120)
    assert mask[20, 60]
    assert mask[60, 20]
    assert not mask[0, 0]
    assert summary["input_points"] == 4
    assert summary["points_in_grid"] == 3
    assert summary["support_pixels"] > 0
    assert summary["reason"] == ""


def test_astra_candidate_stabilizer_keeps_anchor_and_id():
    stabilizer = AstraCandidateStabilizer(
        hold_seconds=1.5,
        confirm_frames=2,
        match_radius_m=0.45,
    )
    result = {"size": 120}
    allowed = np.ones((120, 120), dtype=bool)
    first = [
        _astra_candidate(1, 2.0, 0.0, 60, 20),
        _astra_candidate(2, 1.0, 1.0, 40, 40),
    ]

    seeded = stabilizer.update(result, first, allowed, 10.0)
    matched = stabilizer.update(
        result,
        [
            _astra_candidate(1, 2.08, -0.04, 61, 19),
            _astra_candidate(2, 1.04, 1.05, 39, 39),
        ],
        allowed,
        10.2,
    )

    assert [item["id"] for item in seeded] == [1, 2]
    assert [item["id"] for item in matched] == [1, 2]
    assert [item["fused_bev_pixel"] for item in matched] == [
        [60, 20],
        [40, 40],
    ]
    assert all(
        item["stability_state"] == "matched_anchor"
        for item in matched
    )
    assert result["candidate_stability"]["held_count"] == 0


def test_astra_candidate_stabilizer_holds_only_while_anchor_is_safe():
    stabilizer = AstraCandidateStabilizer(
        hold_seconds=1.5,
        confirm_frames=2,
    )
    result = {"size": 120}
    allowed = np.ones((120, 120), dtype=bool)
    current = [_astra_candidate(1, 2.0, 0.0, 60, 20)]
    original = stabilizer.update(result, current, allowed, 20.0)

    held = stabilizer.update(result, [], allowed, 20.5)
    expired = stabilizer.update(result, [], allowed, 22.0)

    blocked_stabilizer = AstraCandidateStabilizer(
        hold_seconds=1.5,
        confirm_frames=2,
    )
    blocked_stabilizer.update(result, current, allowed, 23.0)
    allowed[20, 60] = False
    blocked_grace = blocked_stabilizer.update(
        result,
        [],
        allowed,
        23.1,
    )
    blocked = blocked_stabilizer.update(result, [], allowed, 23.2)

    assert original[0]["fused_bev_pixel"] == [60, 20]
    assert held[0]["held"] is True
    assert held[0]["held_age_s"] == 0.5
    assert held[0]["fused_bev_pixel"] == [60, 20]
    assert expired == []
    assert blocked_grace[0]["stability_state"] == (
        "held_safety_grace"
    )
    assert blocked == []


def test_astra_candidate_stabilizer_holds_stationary_anchor_across_long_gap():
    stabilizer = AstraCandidateStabilizer(
        hold_seconds=8.0,
        confirm_frames=2,
    )
    result = {"size": 120}
    allowed = np.ones((120, 120), dtype=bool)
    candidate = _astra_candidate(1, 2.0, 0.0, 60, 20)
    stabilized = stabilizer.update(
        result,
        [candidate],
        allowed,
        50.0,
    )

    held = stabilizer.update(result, [], allowed, 55.0)
    expired = stabilizer.update(result, [], allowed, 58.1)

    assert stabilized[0]["fused_bev_pixel"] == [60, 20]
    assert held[0]["id"] == stabilized[0]["id"]
    assert held[0]["fused_bev_pixel"] == [60, 20]
    assert held[0]["held"] is True
    assert expired == []


def test_astra_candidate_stabilizer_grace_safety_but_requires_road_mask():
    stabilizer = AstraCandidateStabilizer(
        hold_seconds=8.0,
        confirm_frames=2,
    )
    result = {"size": 120}
    allowed = np.ones((120, 120), dtype=bool)
    road = np.ones((120, 120), dtype=bool)
    candidate = _astra_candidate(1, 2.0, 0.0, 60, 20)
    stabilizer.update(
        result,
        [candidate],
        allowed,
        60.0,
        required_mask=road,
    )

    allowed[20, 60] = False
    grace = stabilizer.update(
        result,
        [],
        allowed,
        60.2,
        required_mask=road,
        safety_grace_frames=2,
    )
    grace_count = result["candidate_stability"][
        "safety_grace_count"
    ]
    dropped = stabilizer.update(
        result,
        [],
        allowed,
        60.4,
        required_mask=road,
        safety_grace_frames=2,
    )

    assert grace[0]["stability_state"] == "held_safety_grace"
    assert grace_count == 1
    assert dropped == []

    required_stabilizer = AstraCandidateStabilizer(
        hold_seconds=8.0,
    )
    allowed[:] = True
    required_stabilizer.update(
        result,
        [candidate],
        allowed,
        61.0,
        required_mask=road,
    )
    road[20, 60] = False
    assert required_stabilizer.update(
        result,
        [],
        allowed,
        61.1,
        required_mask=road,
    ) == []

    longer_grace = AstraCandidateStabilizer(
        hold_seconds=8.0,
        confirm_frames=2,
    )
    allowed[:] = True
    road[:] = True
    longer_grace.update(
        result,
        [candidate],
        allowed,
        62.0,
        required_mask=road,
    )
    allowed[20, 60] = False
    for index in range(3):
        assert longer_grace.update(
            result,
            [],
            allowed,
            62.2 + index * 0.2,
            required_mask=road,
            safety_grace_frames=4,
        )
    assert longer_grace.update(
        result,
        [],
        allowed,
        63.0,
        required_mask=road,
        safety_grace_frames=4,
    ) == []


def test_astra_candidate_stabilizer_holds_across_transient_raw_lidar_hazard():
    stabilizer = AstraCandidateStabilizer(
        hold_seconds=8.0,
        confirm_frames=2,
    )
    result = {"size": 120}
    allowed = np.ones((120, 120), dtype=bool)
    stable = np.ones((120, 120), dtype=bool)
    road = np.ones((120, 120), dtype=bool)
    candidate = _astra_candidate(1, 2.0, 0.0, 60, 20)
    seeded = stabilizer.update(
        result,
        [candidate],
        allowed,
        70.0,
        required_mask=road,
        stability_mask=stable,
    )

    # A transient raw-LiDAR return closes the strict candidate gate.  The
    # cleaned current road/obstacle model still supports the stationary
    # anchor, so its position and ID must not be dropped or renumbered.
    allowed[20, 60] = False
    held = []
    for index in range(4):
        held = stabilizer.update(
            result,
            [],
            allowed,
            70.2 + index * 0.2,
            required_mask=road,
            stability_mask=stable,
            safety_grace_frames=2,
        )

    assert seeded[0]["id"] == held[0]["id"] == 1
    assert held[0]["fused_bev_pixel"] == [60, 20]
    assert held[0]["stability_state"] == "held_stable_evidence"
    assert result["candidate_stability"][
        "stable_safety_hold_count"
    ] == 1

    # Once the cleaned road/obstacle model also rejects the anchor, the
    # transient grace expires and no stale candidate remains.
    stable[20, 60] = False
    stabilizer.update(
        result,
        [],
        allowed,
        71.1,
        required_mask=road,
        stability_mask=stable,
        safety_grace_frames=2,
    )
    assert stabilizer.update(
        result,
        [],
        allowed,
        71.3,
        required_mask=road,
        stability_mask=stable,
        safety_grace_frames=2,
    ) == []


def test_astra_candidate_stabilizer_snaps_road_edge_without_replacing_id():
    stabilizer = AstraCandidateStabilizer(
        hold_seconds=8.0,
        confirm_frames=2,
        match_radius_m=0.45,
    )
    result = {
        "size": 120,
        "range_m": 6.0,
    }
    allowed = np.ones((120, 120), dtype=bool)
    road = np.ones((120, 120), dtype=bool)
    candidate = _astra_candidate(1, 2.0, 0.0, 60, 20)
    stabilizer.update(
        result,
        [candidate],
        allowed,
        80.0,
        required_mask=road,
        stability_mask=allowed,
    )

    road[20, 60] = False
    snapped = stabilizer.update(
        result,
        [],
        allowed,
        80.2,
        required_mask=road,
        stability_mask=allowed,
    )

    assert len(snapped) == 1
    assert snapped[0]["id"] == 1
    assert snapped[0]["stability_state"] == "road_snapped"
    assert snapped[0]["road_snapped"] is True
    column, row = snapped[0]["fused_bev_pixel"]
    assert road[row, column]
    assert result["candidate_stability"]["road_snapped_count"] == 1
    assert result["candidate_stability"][
        "removed_off_road_count"
    ] == 0


def test_astra_candidate_stabilizer_confirms_new_points_and_keeps_ids():
    stabilizer = AstraCandidateStabilizer(
        hold_seconds=1.5,
        confirm_frames=2,
        match_radius_m=0.45,
    )
    result = {"size": 120}
    allowed = np.ones((120, 120), dtype=bool)
    stabilizer.update(
        result,
        [
            _astra_candidate(1, 2.0, 0.0, 60, 20),
            _astra_candidate(2, 2.0, 1.2, 36, 20),
        ],
        allowed,
        30.0,
    )
    with_new_left_point = [
        _astra_candidate(1, 2.0, -1.2, 84, 20),
        _astra_candidate(2, 2.02, 0.02, 60, 20),
        _astra_candidate(3, 2.03, 1.18, 36, 20),
    ]

    pending = stabilizer.update(
        result,
        with_new_left_point,
        allowed,
        30.1,
    )
    confirmed = stabilizer.update(
        result,
        with_new_left_point,
        allowed,
        30.2,
    )

    assert [item["id"] for item in pending] == [1, 2]
    assert [item["id"] for item in confirmed] == [1, 2, 3]
    by_id = {item["id"]: item for item in confirmed}
    assert by_id[1]["fused_bev_pixel"] == [60, 20]
    assert by_id[2]["fused_bev_pixel"] == [36, 20]
    assert by_id[3]["stability_state"] == "confirmed_new"
    assert result["candidate_stability"]["pending_count"] == 0


def test_astra_candidate_stabilizer_resets_current_points_while_moving():
    stabilizer = AstraCandidateStabilizer()
    result = {"size": 120}
    allowed = np.ones((120, 120), dtype=bool)
    stabilizer.update(
        result,
        [_astra_candidate(1, 2.0, 0.0, 60, 20)],
        allowed,
        40.0,
    )

    moved = stabilizer.update(
        result,
        [_astra_candidate(4, 1.8, -0.3, 66, 24)],
        allowed,
        40.1,
        moving=True,
    )

    assert len(moved) == 1
    assert moved[0]["id"] == 1
    assert moved[0]["label"] == "g1"
    assert moved[0]["fused_bev_pixel"] == [66, 24]
    assert moved[0]["held"] is False
    assert result["candidate_stability"]["mode"] == "reset_while_moving"


def test_panorama_and_local_bev_fill_a_sparse_lidar_corridor():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )

    u, v = _forward_pixel(size, 9.0, 2.8)
    assert result["ready"] is True
    assert result["source_masks"]["local_bev"][v, u]
    assert result["source_masks"]["panorama_visual"][v, u]
    assert not result["source_masks"]["lidar_ground"][v, u]
    assert result["free_mask"][v, u]
    assert result["candidates"]
    assert all(
        item["candidate_source"] == "astra_kmeans"
        for item in result["candidates"]
    )
    assert all(
        item["panorama_visual_support"] > 0.0
        for item in result["candidates"]
    )
    assert any(
        item["radius_m"] >= 1.2
        for item in result["candidates"]
    )


def test_current_lidar_obstacle_overrides_map_and_visual_free_evidence():
    size = 256
    points = _near_ground_points()
    obstacle = np.asarray([[2.0, 0.0, 0.8]] * 40)
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size, obstacle=True),
        np.vstack((points, obstacle)),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )

    u, v = _forward_pixel(size, 9.0, 2.0)
    assert result["source_masks"]["local_bev_obstacle"][v, u]
    assert not result["source_masks"]["local_bev"][v, u]
    assert result["source_masks"]["lidar_obstacle"][v, u]
    assert result["obstacle_mask"][v, u]
    assert not result["free_mask"][v, u]
    assert all(
        math.hypot(item["forward_m"] - 2.0, item["left_m"])
        > 0.25
        for item in result["candidates"]
    )


def test_sparse_lidar_without_map_or_visual_floor_does_not_create_road():
    size = 256
    result = build_fused_local_bev(
        _closed_panorama(),
        _local_bev(size, corridor=False),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )

    u, v = _forward_pixel(size, 9.0, 2.8)
    assert not result["source_masks"]["local_bev"][v, u]
    assert not result["source_masks"]["panorama_visual"][v, u]
    assert not result["source_masks"]["lidar_ground"][v, u]
    assert not result["free_mask"][v, u]
    assert result["candidates"] == []


def test_fusion_can_degrade_without_panorama_visual_ground():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        panorama_evidence=None,
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )

    assert result["ready"] is True
    assert result["missing_sources"] == []
    assert result["missing_optional_evidence"] == [
        "panorama_visual_ground"
    ]
    assert result["panorama_visual_available"] is False
    assert not result["source_masks"]["panorama_visual"].any()


def test_each_fusion_call_forgets_the_previous_obstacle():
    size = 256
    base_points = _near_ground_points()
    with_obstacle = np.vstack(
        (base_points, np.asarray([[2.1, 0.0, 0.7]] * 40))
    )
    first = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size, obstacle=True),
        with_obstacle,
        size=size,
        range_m=9.0,
    )
    second = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        base_points,
        size=size,
        range_m=9.0,
    )

    u, v = _forward_pixel(size, 9.0, 2.1)
    assert first["obstacle_mask"][v, u]
    assert not second["obstacle_mask"][v, u]
    assert second["free_mask"][v, u]


def test_panorama_fills_the_rear_when_local_sources_are_blind():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size, corridor=False),
        _near_ground_points(),
        size=size,
        range_m=9.0,
    )

    u, v = _forward_pixel(size, 9.0, -2.8)
    assert result["source_masks"]["panorama_visual"].any()
    assert result["source_masks"]["panorama_visual"][v, u]
    assert not result["source_masks"]["local_bev"][v, u]
    assert not result["source_masks"]["lidar_ground"][v, u]
    assert result["free_mask"][v, u]
    assert any(
        abs(float(item["bearing_deg"])) >= 120.0
        for item in result["candidates"]
    )


def test_supported_rear_floor_patch_survives_near_body_occlusion():
    size = 256
    radii = np.linspace(0.5, 4.65, 96, dtype=np.float32)
    evidence = {
        "reachable": np.zeros(180, dtype=np.float32),
        "radii": radii,
        "support": np.ones((len(radii), 180), dtype=np.float32),
    }

    mask = rasterize_panorama_evidence(
        evidence,
        size=size,
        range_m=9.0,
    )

    u, v = _forward_pixel(size, 9.0, -2.5)
    assert mask[v, u]


def test_isolated_map_island_is_not_a_reachable_candidate():
    size = 256
    result = build_fused_local_bev(
        _closed_panorama(),
        _local_bev(size, corridor=False, island=True),
        _near_ground_points(),
        size=size,
        range_m=9.0,
    )

    assert result["source_masks"]["local_bev"].any()
    assert result["candidates"] == []


def test_single_lidar_return_is_safety_hazard_but_not_flashing_obstacle_core():
    points = np.vstack(
        (
            _near_ground_points(),
            np.asarray([[2.0, 0.0, 0.8]]),
        )
    )
    evidence = rasterize_lidar_evidence(
        points,
        size=256,
        range_m=9.0,
    )
    u, v = _forward_pixel(256, 9.0, 2.0)

    assert evidence["obstacle_hazard"][v, u]
    assert not evidence["obstacle_cluster"][v, u]
    assert not evidence["obstacle"][v, u]

    clustered = np.vstack(
        (
            points,
            np.asarray([[2.0, 0.0, 0.8]] * 40),
        )
    )
    clustered_evidence = rasterize_lidar_evidence(
        clustered,
        size=256,
        range_m=9.0,
    )
    assert clustered_evidence["obstacle_cluster"][v, u]
    assert clustered_evidence["obstacle"][v, u]


def test_ransac_ground_plane_tracks_body_tilt_and_ray_visibility():
    grid_y, grid_x = np.mgrid[-12:13, -12:13]
    x = grid_x.ravel() * 0.12
    y = grid_y.ravel() * 0.12
    z = -0.40 + 0.08 * x + 0.05 * y
    ground = np.column_stack((x, y, z))
    # A nearby self return must not become a path obstacle.
    self_returns = np.asarray([[0.08, 0.02, 0.20]] * 12)
    obstacle = np.asarray([[2.0, 0.0, 0.85]] * 40)
    points = np.vstack((ground, self_returns, obstacle))

    plane = estimate_lidar_ground_plane(points)
    evidence = rasterize_lidar_evidence(
        points,
        size=256,
        range_m=9.0,
    )

    assert plane["source"] == "ransac_plane"
    assert plane["normal"][0] < -0.02
    assert plane["normal"][1] < -0.01
    assert plane["normal"][2] > 0.95
    assert abs(
        ground_height_at(plane, 1.5, -0.5) - (-0.40 + 0.12 - 0.025)
    ) < 0.04
    assert evidence["available"] is True
    assert np.any(evidence["ground"])
    assert np.any(evidence["observed"])
    obstacle_u, obstacle_v = _forward_pixel(
        256,
        9.0,
        2.0,
    )
    assert evidence["obstacle_hazard"][
        obstacle_v,
        obstacle_u,
    ]
    center = 128
    assert not evidence["obstacle_hazard"][center, center]
    assert evidence["observed"][obstacle_v, obstacle_u]




def test_fused_candidate_grid_uses_astra_120_cell_6m_geometry():
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(320),
        _near_ground_points(),
        size=120,
        display_size=320,
        range_m=6.0,
        local_bev_range_m=9.0,
    )

    assert result["size"] == 120
    assert result["display_size"] == 320
    assert result["range_m"] == 6.0
    assert result["resolution_m"] == 0.05
    assert result["image"].shape == (320, 320, 3)
    assert result["candidate_algorithm"] == "astra_cluster_waypoints"
    assert 1 <= len(result["candidates"]) <= 10
    assert np.any(
        np.all(
            result["image"] == np.asarray(
                FUSION_CANDIDATE_FILL_BGR,
                dtype=np.uint8,
            ),
            axis=2,
        )
    )
    assert not np.any(
        np.all(
            result["image"] == np.asarray(
                [255, 190, 0],
                dtype=np.uint8,
            ),
            axis=2,
        )
    )
    assert all(
        item["candidate_source"] == "astra_kmeans"
        and item["id"] == index
        and item["label"] == "g%d" % index
        for index, item in enumerate(
            result["candidates"],
            1,
        )
    )


def test_single_return_rejects_candidates_without_flashing_display_obstacle():
    size = 256
    points = np.vstack(
        (
            _near_ground_points(),
            np.asarray([[2.0, 0.0, 0.8]]),
        )
    )
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        points,
        size=size,
        range_m=9.0,
    )
    u, v = _forward_pixel(size, 9.0, 2.0)

    assert result["free_mask"][v, u]
    assert not result["obstacle_mask"][v, u]
    assert result["safety_obstacle_mask"][v, u]
    assert not result["candidate_free_mask"][v, u]


def test_fused_candidates_project_back_to_the_calibrated_panorama():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
    )
    projected = project_panorama_candidates(
        result["candidates"],
        image_width=960,
        image_height=480,
        calibration=_calibrated_panorama(),
        ground_height_m=result["lidar_ground_z"],
    )

    assert projected
    assert [item["id"] for item in projected] == list(
        range(1, len(projected) + 1)
    )
    assert all(
        item["candidate_source"] == "astra_kmeans"
        for item in projected
    )
    assert all(0 <= item["panorama_pixel"][0] < 960 for item in projected)
    assert all(0 <= item["panorama_pixel"][1] < 480 for item in projected)


def test_fused_topdown_and_panorama_share_candidate_ids_and_points():
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(320),
        _near_ground_points(),
        size=120,
        display_size=320,
        range_m=6.0,
        local_bev_range_m=9.0,
    )
    assert result["candidates"]
    rotation = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = [0.050, -0.060, 0.450]
    calibration = PanoramaCalibration(
        width=1920,
        height=960,
        forward_column=960.0,
        horizon_row=480.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=matrix,
    )

    projected = project_panorama_candidates(
        result["candidates"],
        image_width=960,
        image_height=480,
        calibration=calibration,
        ground_height_m=result["lidar_ground_z"],
        preserve_ids=True,
    )

    assert {item["id"] for item in projected} == {
        item["id"] for item in result["candidates"]
    }
    by_id = {item["id"]: item for item in projected}
    for candidate in result["candidates"]:
        item = by_id[candidate["id"]]
        assert item["fused_bev_pixel"] == candidate[
            "fused_bev_pixel"
        ]
        assert item["label"] == candidate["label"]
        u, v, valid = project_body_points_to_panorama(
            calibration,
            [[
                candidate["forward_m"],
                candidate["left_m"],
                candidate["local_z_m"],
            ]],
            image_width=960,
            image_height=480,
        )
        assert valid[0]
        assert item["panorama_pixel"] == [
            int(round(float(u[0]))) % 960,
            int(round(float(v[0]))),
        ]






def test_fused_candidate_ids_and_positions_remain_stable_across_frames():
    size = 256
    kwargs = {
        "size": size,
        "range_m": 9.0,
        "max_range_m": 4.5,
    }
    first = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        **kwargs
    )
    second = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        **kwargs
    )

    assert first["candidates"]
    assert [
        item["id"] for item in second["candidates"]
    ] == [
        item["id"] for item in first["candidates"]
    ]
    assert all(
        math.hypot(
            current["forward_m"] - previous["forward_m"],
            current["left_m"] - previous["left_m"],
        )
        < 0.08
        for current, previous in zip(
            second["candidates"],
            first["candidates"],
        )
    )




























def test_global_sampling_mask_preserves_left_and_right_fork_branches():
    size = 256
    center = size // 2
    allowed = np.zeros((size, size), dtype=bool)
    allowed[
        center - 28:center + 29,
        max(0, center - 96):min(size, center + 97),
    ] = True

    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=3.0,
        sampling_allowed_mask=allowed,
    )

    bearings = [float(item["bearing_deg"]) for item in result["candidates"]]
    assert any(60.0 <= bearing <= 120.0 for bearing in bearings)
    assert any(-120.0 <= bearing <= -60.0 for bearing in bearings)
    assert all(
        allowed[
            int(item["fused_bev_pixel"][1]),
            int(item["fused_bev_pixel"][0]),
        ]
        for item in result["candidates"]
    )






def _annulus_branch_component(size, range_m, branches):
    center = size // 2
    pixels_per_m = float(size) / float(range_m)
    yy, xx = np.indices((size, size), dtype=np.float32)
    radius_m = np.hypot(
        xx - center,
        yy - center,
    ) / pixels_per_m
    angle = (
        np.degrees(
            np.arctan2(
                center - xx,
                center - yy,
            )
        )
        % 360.0
    )
    annulus = (radius_m >= 0.84) & (radius_m <= 1.10)
    component = np.zeros((size, size), dtype=bool)
    for center_deg, width_deg in branches:
        difference = (
            (angle - float(center_deg) + 180.0) % 360.0
            - 180.0
        )
        component |= annulus & (
            np.abs(difference) <= float(width_deg) / 2.0
        )
    return component


def _candidate_at_bearing(
    size,
    range_m,
    candidate_id,
    bearing_deg,
    sector,
    radius_m=2.2,
):
    center = size // 2
    pixels_per_m = float(size) / float(range_m)
    bearing = math.radians(float(bearing_deg))
    forward = float(radius_m) * math.cos(bearing)
    left = float(radius_m) * math.sin(bearing)
    return {
        "id": int(candidate_id),
        "forward_m": forward,
        "left_m": left,
        "radius_m": float(radius_m),
        "bearing_deg": float(bearing_deg),
        "sampling_sector": int(sector),
        "fused_bev_pixel": [
            int(round(center - left * pixels_per_m)),
            int(round(center - forward * pixels_per_m)),
        ],
        "candidate_source": "fused_local_bev",
        "clearance_m": 0.8,
    }








def test_world_cloud_points_convert_to_robot_forward_and_left():
    points = np.asarray(
        [
            [3.0, 2.0, 0.4],
            [9.0, 2.0, 0.4],
            [8.0, 0.0, 0.4],
        ]
    )

    local = world_xyz_to_robot_local(
        points,
        robot_x=8.0,
        robot_y=0.0,
        robot_yaw=math.pi / 2.0,
    )

    assert np.allclose(local[0], [2.0, 5.0, 0.4], atol=1e-9)
    assert np.allclose(local[1], [2.0, -1.0, 0.4], atol=1e-9)
    assert np.allclose(local[2], [0.0, 0.0, 0.4])
