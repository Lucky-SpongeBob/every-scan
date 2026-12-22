import math
from pathlib import Path
import sys

import cv2
import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from local_bev_fusion import (  # noqa: E402
    FusedBranchStabilizer,
    FusedCandidateStabilizer,
    LOCAL_BEV_FREE_BGR,
    LOCAL_BEV_OBSTACLE_BGR,
    aggregate_candidates_by_branch,
    build_local_bev_candidates,
    build_fused_local_bev,
    estimate_lidar_ground_plane,
    ground_height_at,
    rasterize_lidar_evidence,
    rasterize_panorama_evidence,
    world_xyz_to_robot_local,
)
from panorama_candidates import project_panorama_candidates  # noqa: E402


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
        item["candidate_source"] == "fused_local_bev"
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


def test_kmeans_navigable_centers_guide_sector_radius_without_losing_directions():
    size = 256
    range_m = 9.0
    pixels_per_m = float(size) / range_m
    center = size // 2
    y_grid, x_grid = np.ogrid[:size, :size]
    component = (
        (x_grid - center) ** 2 + (y_grid - center) ** 2
        <= (3.4 * pixels_per_m) ** 2
    )
    clearance = (
        cv2.distanceTransform(
            component.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        / pixels_per_m
    )
    free_score = np.ones((size, size), dtype=np.float32)
    source_masks = {
        name: np.ones((size, size), dtype=bool)
        for name in (
            "local_bev",
            "lidar_ground",
            "panorama_visual",
        )
    }

    candidates = build_local_bev_candidates(
        component,
        clearance,
        free_score,
        source_masks,
        size=size,
        range_m=range_m,
        min_range_m=0.35,
        max_range_m=2.95,
        max_candidates=12,
        visual_margin_m=0.18,
        min_region_width_deg=8.0,
        max_region_width_deg=60.0,
        min_spacing_m=0.60,
        required_clearance_m=0.18,
        cluster_count=10,
        cluster_bonus=0.50,
    )
    repeated = build_local_bev_candidates(
        component,
        clearance,
        free_score,
        source_masks,
        size=size,
        range_m=range_m,
        min_range_m=0.35,
        max_range_m=2.95,
        max_candidates=12,
        visual_margin_m=0.18,
        min_region_width_deg=8.0,
        max_region_width_deg=60.0,
        min_spacing_m=0.60,
        required_clearance_m=0.18,
        cluster_count=10,
        cluster_bonus=0.50,
    )

    assert len(candidates) == 8
    assert {
        item["sampling_sector"] for item in candidates
    } == set(range(8))
    assert all(item["astra_kmeans_guided"] for item in candidates)
    assert all(
        item["astra_cluster_center_distance_m"] >= 0.0
        for item in candidates
    )
    assert [
        (item["sampling_sector"], item["fused_bev_pixel"])
        for item in candidates
    ] == [
        (item["sampling_sector"], item["fused_bev_pixel"])
        for item in repeated
    ]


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
    )

    assert projected
    assert [item["id"] for item in projected] == list(
        range(1, len(projected) + 1)
    )
    assert all(
        item["candidate_source"] == "fused_local_bev"
        for item in projected
    )
    assert all(0 <= item["panorama_pixel"][0] < 960 for item in projected)
    assert all(0 <= item["panorama_pixel"][1] < 480 for item in projected)


def test_fused_candidates_cover_all_reachable_surrounding_sectors():
    size = 256
    range_m = 9.0
    pixels_per_m = float(size) / range_m
    center = size // 2
    y_grid, x_grid = np.ogrid[:size, :size]
    component = (
        (x_grid - center) ** 2 + (y_grid - center) ** 2
        <= (3.5 * pixels_per_m) ** 2
    )
    clearance = (
        cv2.distanceTransform(
            component.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        / pixels_per_m
    )
    free_score = np.ones((size, size), dtype=np.float32)
    source_masks = {
        name: np.ones((size, size), dtype=bool)
        for name in (
            "local_bev",
            "lidar_ground",
            "panorama_visual",
        )
    }

    candidates = build_local_bev_candidates(
        component,
        clearance,
        free_score,
        source_masks,
        size=size,
        range_m=range_m,
        min_range_m=1.2,
        max_range_m=4.5,
        max_candidates=12,
        visual_margin_m=0.35,
        min_region_width_deg=8.0,
        max_region_width_deg=60.0,
        min_spacing_m=0.85,
        required_clearance_m=0.28,
    )

    assert len(candidates) == 8
    assert all(
        item["id"] == item["sampling_sector"] + 1
        for item in candidates
    )
    assert all(
        item["clearance_m"] >= 0.28
        and 1.2 <= item["radius_m"] <= 4.5
        for item in candidates
    )
    bearings = sorted(
        float(item["bearing_deg"]) for item in candidates
    )
    gaps = [
        bearings[index + 1] - bearings[index]
        for index in range(len(bearings) - 1)
    ]
    gaps.append(360.0 - bearings[-1] + bearings[0])
    # K-means radial guidance can shift a representative by one quantized
    # pixel while the fixed sector still owns its bearing.
    assert max(gaps) <= 47.0
    assert all(
        math.hypot(
            first["forward_m"] - second["forward_m"],
            first["left_m"] - second["left_m"],
        )
        >= 0.85
        for index, first in enumerate(candidates)
        for second in candidates[index + 1 :]
    )


def test_previous_sector_candidate_uses_safe_clearance_hysteresis():
    size = 256
    range_m = 9.0
    pixels_per_m = float(size) / range_m
    center = size // 2
    target_x = center
    target_y = int(round(center - 2.0 * pixels_per_m))
    component = np.zeros((size, size), dtype=np.uint8)
    cv2.line(
        component,
        (center, center),
        (target_x, target_y),
        1,
        3,
    )
    cv2.circle(
        component,
        (target_x, target_y),
        7,
        1,
        -1,
    )
    component = component.astype(bool)
    clearance = (
        cv2.distanceTransform(
            component.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        / pixels_per_m
    )
    free_score = np.ones((size, size), dtype=np.float32)
    source_masks = {
        name: np.ones((size, size), dtype=bool)
        for name in (
            "local_bev",
            "lidar_ground",
            "panorama_visual",
        )
    }
    options = {
        "size": size,
        "range_m": range_m,
        "min_range_m": 1.2,
        "max_range_m": 4.5,
        "max_candidates": 12,
        "visual_margin_m": 0.35,
        "min_region_width_deg": 8.0,
        "max_region_width_deg": 60.0,
        "min_spacing_m": 0.85,
        "required_clearance_m": 0.28,
        "retained_clearance_m": 0.24,
    }

    without_previous = build_local_bev_candidates(
        component,
        clearance,
        free_score,
        source_masks,
        **options
    )
    retained = build_local_bev_candidates(
        component,
        clearance,
        free_score,
        source_masks,
        previous_candidates=[
            {
                "sampling_sector": 4,
                "forward_m": 2.0,
                "left_m": 0.0,
            }
        ],
        **options
    )

    assert without_previous == []
    assert len(retained) == 1
    assert retained[0]["id"] == 5
    assert retained[0]["sampling_sector"] == 4
    assert 0.24 <= retained[0]["clearance_m"] < 0.28
    assert math.hypot(
        retained[0]["forward_m"] - 2.0,
        retained[0]["left_m"],
    ) < 0.1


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
        previous_candidates=first["candidates"],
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


def test_candidate_stabilizer_holds_noise_but_drops_current_obstacle():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )
    assert result["candidates"]
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=1.2,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.8,
        retained_clearance_m=0.20,
    )
    for index in range(3):
        assert stabilizer.update(
            result,
            result["candidates"],
            now_s=10.0 + index * 0.05,
        ) == []
    initial = stabilizer.update(
        result,
        result["candidates"],
        now_s=10.15,
    )
    assert initial
    assert not any(item["stabilized"] for item in initial)

    held = stabilizer.update(result, [], now_s=10.5)

    assert held
    assert all(item["stabilized"] for item in held)
    assert all(0.0 < item["hold_age_s"] < 1.2 for item in held)
    assert all(
        math.hypot(
            first["forward_m"] - second["forward_m"],
            first["left_m"] - second["left_m"],
        )
        >= 0.795
        for index, first in enumerate(held)
        for second in held[index + 1 :]
    )

    # Current-frame support is stronger than a timer: a safe sector does not
    # disappear just because the score-based sampler changes its mind.
    still_supported = stabilizer.update(
        result,
        [],
        now_s=12.0,
    )
    assert [
        item["id"] for item in still_supported
    ] == [
        item["id"] for item in held
    ]
    assert all(item["stabilized"] for item in still_supported)

    blocked_result = dict(result)
    blocked_result["candidate_obstacle_mask"] = result[
        "candidate_obstacle_mask"
    ].copy()
    u, v = still_supported[0]["fused_bev_pixel"]
    blocked_result["candidate_obstacle_mask"][v, u] = True
    first_hazard_frame = stabilizer.update(
        blocked_result,
        [],
        now_s=12.1,
    )
    second_hazard_frame = stabilizer.update(
        blocked_result,
        [],
        now_s=12.2,
    )
    third_quick_hazard = stabilizer.update(
        blocked_result,
        [],
        now_s=12.3,
    )
    fourth_hazard_frame = stabilizer.update(
        blocked_result,
        [],
        now_s=12.9,
    )
    assert still_supported[0]["id"] in {
        item["id"] for item in first_hazard_frame
    }
    assert still_supported[0]["id"] in {
        item["id"] for item in second_hazard_frame
    }
    assert all(
        next(
            item
            for item in frame
            if item["id"] == still_supported[0]["id"]
        )["support_grace"]
        for frame in (
            first_hazard_frame,
            second_hazard_frame,
        )
    )
    assert still_supported[0]["id"] in {
        item["id"] for item in third_quick_hazard
    }
    assert still_supported[0]["id"] in {
        item["id"] for item in fourth_hazard_frame
    }
    fifth_hazard_frame = stabilizer.update(
        blocked_result,
        [],
        now_s=15.0,
    )
    assert still_supported[0]["id"] not in {
        item["id"] for item in fifth_hazard_frame
    }


def test_candidate_stabilizer_drops_sustained_loss_of_reachability():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=3.0,
    )
    assert result["candidates"]
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=3.0,
        min_spacing_m=0.8,
        retained_clearance_m=0.41,
    )
    for index in range(3):
        assert stabilizer.update(
            result,
            result["candidates"],
            now_s=20.0 + index * 0.05,
        ) == []
    assert stabilizer.update(
        result,
        result["candidates"],
        now_s=20.15,
    )

    unreachable = dict(result)
    unreachable["robot_component_mask"] = np.zeros_like(
        result["robot_component_mask"]
    )
    unreachable["stable_robot_component_mask"] = np.zeros_like(
        result["stable_robot_component_mask"]
    )
    first_missing = stabilizer.update(
        unreachable,
        [],
        now_s=20.2,
    )
    held = stabilizer.update(unreachable, [], now_s=20.6)
    expired = stabilizer.update(unreachable, [], now_s=23.2)

    assert first_missing
    assert all(item["support_grace"] for item in first_missing)
    assert held
    assert expired == []


def test_candidate_stabilizer_confirms_a_new_candidate_for_four_frames():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.8,
        retained_clearance_m=0.20,
    )

    for index in range(3):
        assert stabilizer.update(
            result,
            result["candidates"],
            now_s=30.0 + index * 0.05,
        ) == []
    confirmed = stabilizer.update(
        result,
        result["candidates"],
        now_s=30.15,
    )

    assert confirmed
    assert all(
        item["stability_reason"] == "confirmed_proposal"
        for item in confirmed
    )


def test_candidate_stabilizer_allows_more_than_five_directions():
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
        "candidate_obstacle_mask": np.zeros(
            (100, 100),
            dtype=bool,
        ),
        "free_mask": np.ones((100, 100), dtype=bool),
        "stable_robot_component_mask": np.ones(
            (100, 100),
            dtype=bool,
        ),
        "stable_clearance_m": np.ones(
            (100, 100),
            dtype=np.float32,
        ),
    }
    candidates = []
    for sector, (forward, left) in {
        2: (2.0, -1.5),
        3: (2.0, -0.5),
        4: (2.0, 0.0),
        5: (1.5, 1.0),
        6: (1.0, 1.8),
        7: (-1.6, 1.0),
    }.items():
        candidates.append(
            {
                "id": sector + 1,
                "forward_m": forward,
                "left_m": left,
                "bearing_deg": math.degrees(math.atan2(left, forward)),
                "sampling_sector": sector,
                "fused_bev_pixel": [
                    int(round(50 - left * 5.0)),
                    int(round(50 - forward * 5.0)),
                ],
                "candidate_source": "fused_local_bev",
            }
        )
    # A duplicate proposal in sector 4 must not add a sixth visible point.
    candidates.append(
        {
            "id": 5,
            "forward_m": 1.8,
            "left_m": 0.1,
            "bearing_deg": 3.18,
            "sampling_sector": 4,
            "fused_bev_pixel": [49, 41],
            "candidate_source": "fused_local_bev",
        }
    )
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.5,
        retained_clearance_m=0.20,
        max_candidates=12,
    )

    for index in range(3):
        assert stabilizer.update(
            result,
            candidates,
            now_s=31.0 + index * 0.05,
        ) == []
    active = stabilizer.update(
        result,
        candidates,
        now_s=31.15,
    )

    assert len(active) == 6
    assert len(
        {int(item["sampling_sector"]) for item in active}
    ) == 6
    assert {
        int(item["sampling_sector"]) for item in active
    } == {2, 3, 4, 5, 6, 7}


def test_hsgm_fallback_keeps_current_free_point_through_short_unknown_gap():
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
        "candidate_obstacle_mask": np.zeros(
            (100, 100),
            dtype=bool,
        ),
        "free_mask": np.ones((100, 100), dtype=bool),
    }
    candidate = {
        "id": 5,
        "forward_m": 2.0,
        "left_m": 0.0,
        "bearing_deg": 0.0,
        "sampling_sector": 4,
        "fused_bev_pixel": [50, 40],
        "candidate_source": "hsgm_global_bev_fallback",
    }
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        retained_clearance_m=0.20,
    )
    for index in range(4):
        stabilizer.update(
            result,
            [candidate],
            now_s=32.0 + index * 0.1,
        )

    unknown_result = dict(result)
    unknown_result["free_mask"] = np.zeros(
        (100, 100),
        dtype=bool,
    )
    first_unknown = stabilizer.update(
        unknown_result,
        [],
        now_s=32.4,
    )
    still_held = stabilizer.update(
        unknown_result,
        [],
        now_s=33.8,
    )
    expired = stabilizer.update(
        unknown_result,
        [],
        now_s=35.5,
    )

    assert first_unknown
    assert first_unknown[0]["support_grace"] is True
    assert first_unknown[0]["stability_reason"] == (
        "outside_local_free_space"
    )
    assert still_held
    assert expired == []


def test_hsgm_fallback_does_not_confirm_from_alternating_support():
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
        "candidate_obstacle_mask": np.zeros(
            (100, 100),
            dtype=bool,
        ),
        "free_mask": np.ones((100, 100), dtype=bool),
    }
    candidate = {
        "id": 5,
        "forward_m": 2.0,
        "left_m": 0.0,
        "bearing_deg": 0.0,
        "sampling_sector": 4,
        "fused_bev_pixel": [50, 40],
        "candidate_source": "hsgm_global_bev_fallback",
    }
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        retained_clearance_m=0.20,
    )

    for index in range(12):
        frame_result = dict(result)
        if index % 2:
            frame_result["free_mask"] = np.zeros(
                (100, 100),
                dtype=bool,
            )
        assert stabilizer.update(
            frame_result,
            [candidate],
            now_s=37.0 + index * 0.1,
        ) == []


def test_candidate_stabilizer_holds_confirmed_points_across_source_gap():
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
        "candidate_obstacle_mask": np.zeros(
            (100, 100),
            dtype=bool,
        ),
        "stable_robot_component_mask": np.ones(
            (100, 100),
            dtype=bool,
        ),
        "stable_clearance_m": np.ones(
            (100, 100),
            dtype=np.float32,
        ),
        "free_mask": np.ones((100, 100), dtype=bool),
    }
    candidate = {
        "id": 5,
        "forward_m": 2.0,
        "left_m": 0.0,
        "bearing_deg": 0.0,
        "sampling_sector": 4,
        "fused_bev_pixel": [50, 40],
        "candidate_source": "fused_local_bev",
    }
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        retained_clearance_m=0.20,
    )
    for index in range(4):
        stabilizer.update(
            result,
            [candidate],
            now_s=39.0 + index * 0.1,
        )

    waiting = {"ready": False}
    held = stabilizer.hold(waiting, now_s=41.0, hold_seconds=3.0)
    held_count = waiting["candidate_stability"]["held_count"]
    expired = stabilizer.hold(
        waiting,
        now_s=42.6,
        hold_seconds=3.0,
    )

    assert len(held) == 1
    assert held[0]["fused_bev_pixel"] == candidate["fused_bev_pixel"]
    assert held[0]["support_grace"] is True
    assert held[0]["stability_reason"] == "fusion_source_hold"
    assert held_count == 1
    assert expired == []
    assert waiting["candidate_stability"]["held_count"] == 0


def test_candidate_stabilizer_does_not_reappear_after_a_single_safe_gap():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.8,
        retained_clearance_m=0.20,
    )
    blocked_result = dict(result)
    blocked_result["candidate_obstacle_mask"] = np.ones_like(
        result["candidate_obstacle_mask"],
        dtype=bool,
    )

    for index in range(8):
        assert stabilizer.update(
            blocked_result,
            result["candidates"],
            now_s=35.0 + index * 0.15,
        ) == []

    # One isolated safe scan after a long unsafe history is not enough to
    # make an uncertain point flash back onto the map.
    assert stabilizer.update(
        result,
        result["candidates"],
        now_s=36.2,
    ) == []
    recovered = []
    for index in range(1, 6):
        recovered = stabilizer.update(
            result,
            result["candidates"],
            now_s=36.2 + index * 0.15,
        )
    assert recovered


def test_candidate_stabilizer_locks_pixel_position_while_stationary():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.8,
        retained_clearance_m=0.20,
    )
    for index in range(3):
        stabilizer.update(
            result,
            result["candidates"],
            now_s=40.0 + index * 0.05,
        )
    established = stabilizer.update(
        result,
        result["candidates"],
        now_s=40.15,
    )
    target = established[0]
    shifted = dict(target)
    shifted["fused_bev_pixel"] = [
        target["fused_bev_pixel"][0] + 1,
        target["fused_bev_pixel"][1],
    ]
    shifted["left_m"] = round(
        float(target["left_m"])
        - float(result["range_m"]) / float(result["size"]),
        4,
    )

    locked = stabilizer.update(result, [shifted], now_s=40.2)
    locked_target = next(
        item
        for item in locked
        if item["sampling_sector"] == target["sampling_sector"]
    )

    assert locked_target["id"] == target["id"]
    assert locked_target["fused_bev_pixel"] == target[
        "fused_bev_pixel"
    ]
    assert locked_target["stabilized"] is True
    assert locked_target["position_locked"] is True
    assert locked_target["stability_reason"] == "position_locked"


def test_candidate_stabilizer_follows_the_current_proposal_while_moving():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.8,
        retained_clearance_m=0.20,
    )
    initial = stabilizer.update(
        result,
        result["candidates"],
        now_s=50.0,
        hold_seconds=0.0,
    )
    shifted = dict(initial[0])
    shifted["fused_bev_pixel"] = [
        shifted["fused_bev_pixel"][0] + 2,
        shifted["fused_bev_pixel"][1] + 1,
    ]

    moving = stabilizer.update(
        result,
        [shifted],
        now_s=50.1,
        hold_seconds=0.0,
    )

    assert len(moving) == 1
    assert moving[0]["fused_bev_pixel"] == shifted[
        "fused_bev_pixel"
    ]
    assert moving[0]["position_locked"] is False


def test_candidate_stabilizer_drops_a_stable_obstacle_immediately():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.8,
        retained_clearance_m=0.20,
    )
    for index in range(3):
        stabilizer.update(
            result,
            result["candidates"],
            now_s=60.0 + index * 0.05,
        )
    established = stabilizer.update(
        result,
        result["candidates"],
        now_s=60.15,
    )
    target = established[0]
    u, v = target["fused_bev_pixel"]
    blocked_result = dict(result)
    blocked_result["obstacle_mask"] = result[
        "obstacle_mask"
    ].copy()
    blocked_result["obstacle_mask"][v, u] = True

    after_obstacle = stabilizer.update(
        blocked_result,
        [],
        now_s=60.2,
    )

    assert target["id"] not in {
        item["id"] for item in after_obstacle
    }


def test_raw_lidar_safety_flicker_does_not_flash_the_candidate_overlay():
    size = 256
    result = build_fused_local_bev(
        _open_panorama(),
        _local_bev(size),
        _near_ground_points(),
        size=size,
        range_m=9.0,
        max_range_m=4.5,
    )
    stabilizer = FusedCandidateStabilizer(
        hold_seconds=3.0,
        min_range_m=1.2,
        max_range_m=4.5,
        min_spacing_m=0.8,
        retained_clearance_m=0.20,
    )
    for index in range(3):
        stabilizer.update(
            result,
            result["candidates"],
            now_s=70.0 + index * 0.05,
        )
    established = stabilizer.update(
        result,
        result["candidates"],
        now_s=70.15,
    )
    noisy = dict(result)
    noisy["safety_obstacle_mask"] = np.ones_like(
        result["safety_obstacle_mask"],
        dtype=bool,
    )
    noisy["robot_component_mask"] = np.zeros_like(
        result["robot_component_mask"],
        dtype=bool,
    )
    noisy["clearance_m"] = np.zeros_like(
        result["clearance_m"],
        dtype=np.float32,
    )

    held = stabilizer.update(
        noisy,
        result["candidates"],
        now_s=70.2,
    )

    assert [item["id"] for item in held] == [
        item["id"] for item in established
    ]
    assert all(item["support_grace"] is False for item in held)


def test_sector_alternatives_preserve_neighbouring_direction_coverage():
    size = 256
    range_m = 9.0
    component = np.zeros((size, size), dtype=bool)
    clearance = np.zeros((size, size), dtype=np.float32)

    def add_spot(forward_m, left_m, clearance_m):
        u, v = _forward_pixel(
            size,
            range_m,
            forward_m,
            left_m,
        )
        spot = np.zeros_like(component, dtype=np.uint8)
        cv2.circle(spot, (u, v), 2, 1, -1)
        selected = spot.astype(bool)
        component[selected] = True
        clearance[selected] = np.maximum(
            clearance[selected],
            clearance_m,
        )

    # Two neighbouring sectors have their highest-scoring points only
    # 0.23 m apart.  The second sector also has a farther, well-separated
    # alternative which must be used instead of dropping that direction.
    add_spot(1.30, -0.11, 1.0)
    add_spot(1.30, 0.11, 1.0)
    add_spot(2.60, 0.70, 0.45)

    free_score = np.ones((size, size), dtype=np.float32)
    source_masks = {
        name: np.ones((size, size), dtype=bool)
        for name in (
            "local_bev",
            "lidar_ground",
            "panorama_visual",
        )
    }
    candidates = build_local_bev_candidates(
        component,
        clearance,
        free_score,
        source_masks,
        size=size,
        range_m=range_m,
        min_range_m=1.2,
        max_range_m=4.5,
        max_candidates=12,
        visual_margin_m=0.35,
        min_region_width_deg=8.0,
        max_region_width_deg=60.0,
        min_spacing_m=0.8,
        required_clearance_m=0.24,
    )

    assert {item["sampling_sector"] for item in candidates} == {3, 4}
    assert all(
        math.hypot(
            first["forward_m"] - second["forward_m"],
            first["left_m"] - second["left_m"],
        )
        >= 0.8
        for index, first in enumerate(candidates)
        for second in candidates[index + 1 :]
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


def test_branch_aggregation_keeps_one_point_per_fork_branch():
    size = 200
    center = size // 2
    component = np.zeros((size, size), dtype=bool)
    component[center - 5:center + 6, 15:center + 1] = True
    component[center - 5:center + 6, center:186] = True
    candidates = [
        {
            "id": 8,
            "forward_m": 0.0,
            "left_m": 2.0,
            "radius_m": 2.0,
            "bearing_deg": 90.0,
            "sampling_sector": 7,
            "fused_bev_pixel": [60, center],
            "candidate_source": "fused_local_bev",
            "clearance_m": 0.8,
        },
        {
            "id": 9,
            "forward_m": 0.0,
            "left_m": 1.5,
            "radius_m": 1.5,
            "bearing_deg": 90.0,
            "sampling_sector": 8,
            "fused_bev_pixel": [70, center],
            "candidate_source": "hsgm_global_bev_fallback",
            "clearance_m": 0.9,
        },
        {
            "id": 4,
            "forward_m": 0.0,
            "left_m": -2.0,
            "radius_m": 2.0,
            "bearing_deg": -90.0,
            "sampling_sector": 3,
            "fused_bev_pixel": [140, center],
            "candidate_source": "fused_local_bev",
            "clearance_m": 0.8,
        },
    ]

    selected = aggregate_candidates_by_branch(
        component,
        candidates,
        size=size,
        range_m=10.0,
        robot_separation_radius_m=0.8,
    )

    assert [item["id"] for item in selected] == [4, 8]


def test_branch_aggregation_preserves_all_directions_in_open_space():
    size = 200
    center = size // 2
    yy, xx = np.ogrid[:size, :size]
    component = (xx - center) ** 2 + (yy - center) ** 2 <= 80 ** 2
    candidates = [
        {
            "id": 4,
            "forward_m": 0.0,
            "left_m": -3.0,
            "radius_m": 3.0,
            "bearing_deg": -90.0,
            "sampling_sector": 3,
            "fused_bev_pixel": [center + 60, center],
            "candidate_source": "fused_local_bev",
        },
        {
            "id": 6,
            "forward_m": 3.0,
            "left_m": 0.0,
            "radius_m": 3.0,
            "bearing_deg": 0.0,
            "sampling_sector": 5,
            "fused_bev_pixel": [center, center - 60],
            "candidate_source": "fused_local_bev",
        },
        {
            "id": 9,
            "forward_m": 0.0,
            "left_m": 3.0,
            "radius_m": 3.0,
            "bearing_deg": 90.0,
            "sampling_sector": 8,
            "fused_bev_pixel": [center - 60, center],
            "candidate_source": "fused_local_bev",
        },
    ]

    selected = aggregate_candidates_by_branch(
        component,
        candidates,
        size=size,
        range_m=10.0,
        robot_separation_radius_m=0.8,
    )

    assert [item["id"] for item in selected] == [4, 6, 9]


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


def test_branch_aggregation_merges_narrow_branch_but_keeps_open_directions():
    size = 256
    range_m = 10.0
    component = _annulus_branch_component(
        size,
        range_m,
        [
            (0.0, 140.0),
            (137.0, 35.0),
        ],
    )
    candidates = [
        _candidate_at_bearing(
            size,
            range_m,
            index + 1,
            bearing,
            sector,
        )
        for index, (bearing, sector) in enumerate(
            [
                (-60.0, 2),
                (-25.0, 3),
                (10.0, 4),
                (60.0, 5),
                (125.0, 6),
                (145.0, 7),
            ]
        )
    ]

    selected = aggregate_candidates_by_branch(
        component,
        candidates,
        size=size,
        range_m=range_m,
        robot_separation_radius_m=0.84,
        max_candidates=12,
    )

    assert len(selected) == 5
    assert {
        int(item["sampling_sector"]) for item in selected
    } == {2, 3, 4, 5, 6}


def test_branch_aggregation_allows_more_than_five_and_caps_at_twelve():
    size = 360
    range_m = 12.0
    branch_count = 13
    centers = np.linspace(
        0.0,
        360.0,
        branch_count,
        endpoint=False,
    )
    component = _annulus_branch_component(
        size,
        range_m,
        [(center, 10.0) for center in centers],
    )
    candidates = [
        _candidate_at_bearing(
            size,
            range_m,
            index + 1,
            float(center),
            index % 8,
        )
        for index, center in enumerate(centers)
    ]

    selected = aggregate_candidates_by_branch(
        component,
        candidates,
        size=size,
        range_m=range_m,
        max_candidates=12,
    )

    assert len(selected) == 12

    seven_branches = aggregate_candidates_by_branch(
        component,
        candidates[:7],
        size=size,
        range_m=range_m,
        max_candidates=12,
    )
    assert len(seven_branches) == 7


def test_branch_stabilizer_holds_merge_through_short_topology_change():
    candidates = [
        _candidate_at_bearing(
            256,
            10.0,
            6,
            125.0,
            6,
        ),
        _candidate_at_bearing(
            256,
            10.0,
            7,
            140.0,
            7,
        ),
    ]
    stabilizer = FusedBranchStabilizer(
        confirm_frames=1,
        release_frames=4,
    )

    first, _ = stabilizer.update(
        candidates,
        [candidates[0]],
        [[6, 7]],
        max_candidates=12,
    )
    assert [item["id"] for item in first] == [6]

    # A transient topology split does not flash the duplicate back.
    for _ in range(3):
        held, _ = stabilizer.update(
            candidates,
            candidates,
            [],
            max_candidates=12,
        )
        assert [item["id"] for item in held] == [6]

    released, details = stabilizer.update(
        candidates,
        candidates,
        [],
        max_candidates=12,
    )
    assert [item["id"] for item in released] == [6, 7]
    assert details["removed_ids"] == []

    remerged, _ = stabilizer.update(
        candidates,
        [candidates[0]],
        [[6, 7]],
        max_candidates=12,
    )
    assert [item["id"] for item in remerged] == [6]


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
