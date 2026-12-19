import math
from pathlib import Path
import sys

import cv2
import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from local_bev_fusion import (  # noqa: E402
    FusedCandidateStabilizer,
    LOCAL_BEV_FREE_BGR,
    LOCAL_BEV_OBSTACLE_BGR,
    build_local_bev_candidates,
    build_fused_local_bev,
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
    assert clustered_evidence["obstacle"][v, u]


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

    assert len(candidates) == 12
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
    assert max(gaps) <= 35.0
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
                "sampling_sector": 6,
                "forward_m": 2.0,
                "left_m": 0.0,
            }
        ],
        **options
    )

    assert without_previous == []
    assert len(retained) == 1
    assert retained[0]["id"] == 7
    assert retained[0]["sampling_sector"] == 6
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
    initial = stabilizer.update(
        result,
        result["candidates"],
        now_s=10.0,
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
    blocked_result["safety_obstacle_mask"] = result[
        "safety_obstacle_mask"
    ].copy()
    u, v = still_supported[0]["fused_bev_pixel"]
    blocked_result["safety_obstacle_mask"][v, u] = True
    after_obstacle = stabilizer.update(
        blocked_result,
        [],
        now_s=12.1,
    )
    assert still_supported[0]["id"] not in {
        item["id"] for item in after_obstacle
    }

    unsupported_result = dict(result)
    unsupported_result["robot_component_mask"] = np.zeros_like(
        result["robot_component_mask"]
    )
    expired = stabilizer.update(
        unsupported_result,
        [],
        now_s=13.4,
    )
    assert expired == []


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

    assert {item["sampling_sector"] for item in candidates} == {5, 6}
    assert all(
        math.hypot(
            first["forward_m"] - second["forward_m"],
            first["left_m"] - second["left_m"],
        )
        >= 0.8
        for index, first in enumerate(candidates)
        for second in candidates[index + 1 :]
    )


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
