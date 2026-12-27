import math
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from panorama_candidates import (  # noqa: E402
    PanoramaCalibration,
    align_panorama_ground_point_with_candidates,
    align_panorama_to_body_forward,
    annotate_panorama_candidates,
    build_panorama_candidates,
    estimate_panorama_bbox_lidar_range,
    load_panorama_calibration,
    panorama_bbox_to_local_at_range,
    panorama_bbox_to_local_ground,
    panorama_ground_evidence,
    panorama_point_to_local_ground,
    panorama_road_mask_to_local_points,
    project_panorama_candidates,
    project_body_points_to_panorama,
    rasterize_panorama_road_points_to_geometric_mask,
    transform_panorama_calibration,
)


def _anchor_test_calibration():
    rotation = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return PanoramaCalibration(
        width=1024,
        height=512,
        forward_column=512.0,
        horizon_row=256.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=np.block(
            [
                [rotation, np.array([[0.050], [-0.060], [0.450]])],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ]
        ),
    )


def _test_panorama_pixel(calibration, local_xyz):
    u, v, valid = project_body_points_to_panorama(
        calibration,
        np.asarray(local_xyz, dtype=np.float64).reshape(1, 3),
        calibration.width,
        calibration.height,
    )
    assert bool(valid[0])
    return float(u[0] / calibration.width), float(
        v[0] / (calibration.height - 1)
    )


def test_panorama_road_point_round_trips_through_ground_projection():
    rotation = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    calibration = PanoramaCalibration(
        width=1024,
        height=512,
        forward_column=512.0,
        horizon_row=256.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=np.block(
            [
                [rotation, np.array([[0.050], [-0.060], [0.450]])],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ]
        ),
    )
    body_point = np.array([2.35, -0.72, -0.45])
    u, v, valid = project_body_points_to_panorama(
        calibration,
        body_point.reshape(1, 3),
        calibration.width,
        calibration.height,
    )
    assert bool(valid[0])
    mapped = panorama_point_to_local_ground(
        calibration,
        float(u[0] / calibration.width),
        float(v[0] / (calibration.height - 1)),
        -0.45,
        min_range_m=0.25,
        max_range_m=6.0,
    )
    assert mapped is not None
    assert np.linalg.norm(mapped[:2] - body_point[:2]) < 0.02


def test_panorama_ground_point_alignment_uses_fused_candidate_anchors():
    calibration = _anchor_test_calibration()
    true_ground_z = -0.45
    selected_xy = np.array([2.40, -0.70], dtype=np.float64)
    selected_u, selected_v = _test_panorama_pixel(
        calibration,
        [selected_xy[0], selected_xy[1], true_ground_z],
    )
    raw_point = panorama_point_to_local_ground(
        calibration,
        selected_u,
        selected_v,
        -0.35,
        min_range_m=0.35,
        max_range_m=5.5,
    )
    assert raw_point is not None
    raw_xy = raw_point[:2]
    assert np.linalg.norm(raw_xy - selected_xy) > 0.15

    candidates = []
    for candidate_id, point in enumerate(
        (
            (2.15, -0.20),
            (2.05, -1.10),
            (1.15, 0.25),
            (3.25, 0.45),
        ),
        start=1,
    ):
        u, v = _test_panorama_pixel(
            calibration,
            [point[0], point[1], true_ground_z],
        )
        candidates.append(
            {
                "id": candidate_id,
                "candidate_source": "astra_kmeans",
                "fusion_confidence": 0.92,
                "forward_m": point[0],
                "left_m": point[1],
                "panorama_x": u,
                "panorama_y": v,
            }
        )

    aligned_xy, debug = align_panorama_ground_point_with_candidates(
        calibration,
        selected_u,
        selected_v,
        -0.35,
        raw_point,
        candidates,
        min_range_m=0.35,
        max_range_m=5.5,
    )

    assert debug["used_anchor_count"] == 4
    assert debug["reason"] == "aligned_with_fused_candidates"
    assert np.linalg.norm(aligned_xy - selected_xy) < np.linalg.norm(
        raw_xy - selected_xy
    ) * 0.35
    assert np.linalg.norm(aligned_xy - selected_xy) < 0.08


def test_panorama_ground_alignment_rejects_non_metric_and_outlier_anchors():
    calibration = _anchor_test_calibration()
    selected_u, selected_v = _test_panorama_pixel(
        calibration,
        [2.40, -0.70, -0.45],
    )
    raw_point = panorama_point_to_local_ground(
        calibration,
        selected_u,
        selected_v,
        -0.45,
        min_range_m=0.35,
        max_range_m=5.5,
    )
    assert raw_point is not None
    candidates = [
        {
            "id": 1,
            "candidate_source": "panorama_ground_fallback",
            "forward_m": 2.4,
            "left_m": -0.7,
            "panorama_x": selected_u,
            "panorama_y": selected_v,
        },
        {
            "id": 2,
            "candidate_source": "astra_kmeans",
            "forward_m": 4.0,
            "left_m": 1.0,
            "panorama_x": selected_u,
            "panorama_y": selected_v,
        },
    ]

    aligned_xy, debug = align_panorama_ground_point_with_candidates(
        calibration,
        selected_u,
        selected_v,
        -0.45,
        raw_point,
        candidates,
        max_anchor_residual_m=0.5,
    )

    assert np.allclose(aligned_xy, raw_point[:2])
    assert debug["used_anchor_count"] == 0
    assert debug["rejected_anchor_count"] == 2
    assert debug["reason"] == "insufficient_fused_candidate_anchors"


def test_panorama_ground_alignment_bounds_candidate_correction():
    calibration = _anchor_test_calibration()
    selected_u, selected_v = _test_panorama_pixel(
        calibration,
        [2.40, -0.70, -0.45],
    )
    raw_point = panorama_point_to_local_ground(
        calibration,
        selected_u,
        selected_v,
        -0.35,
        min_range_m=0.35,
        max_range_m=5.5,
    )
    assert raw_point is not None
    anchor_u, anchor_v = _test_panorama_pixel(
        calibration,
        [2.15, -0.20, -0.45],
    )
    aligned_xy, debug = align_panorama_ground_point_with_candidates(
        calibration,
        selected_u,
        selected_v,
        -0.35,
        raw_point,
        [
            {
                "id": 3,
                "candidate_source": "astra_kmeans",
                "fusion_confidence": 1.0,
                "forward_m": 2.15,
                "left_m": -0.20,
                "panorama_x": anchor_u,
                "panorama_y": anchor_v,
            }
        ],
        max_correction_m=0.05,
    )

    assert debug["correction_clamped"] is True
    assert debug["correction_m"] == pytest.approx(0.05, abs=1e-4)
    assert np.linalg.norm(aligned_xy - raw_point[:2]) == pytest.approx(
        0.05,
        abs=1e-4,
    )


FLOOR_BGR = (185, 190, 190)
WALL_BGR = (35, 45, 80)
GLASS_BGR = (150, 171, 154)


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _bearing_in_arcs(bearing, arcs):
    for start, end in arcs:
        if end - start >= 359.0:
            return True
        if start <= end:
            if start <= bearing <= end:
                return True
        elif bearing >= start or bearing <= end:
            return True
    return False


def _paint_ground(
    image,
    bearing,
    reach_m,
    color,
    camera_height_m=0.45,
    horizon_fraction=0.5,
):
    height, width = image.shape[:2]
    if reach_m <= 0.55:
        return
    u_norm = (
        0.5 - math.radians(bearing) / (2.0 * math.pi)
    ) % 1.0
    x = min(
        width - 1,
        max(0, int(round(u_norm * float(width - 1)))),
    )
    reach_v = (
        horizon_fraction
        + math.atan(camera_height_m / reach_m) / math.pi
    )
    first_y = min(
        height,
        max(
            0,
            int(math.floor(reach_v * float(height - 1))),
        ),
    )
    image[first_y:, x] = color


def _make_panorama(
    floor_arcs,
    reach_m=4.0,
    glass_arcs=None,
    width=360,
    height=180,
):
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:, :] = WALL_BGR
    glass_arcs = glass_arcs or []
    for x in range(width):
        bearing = 360.0 * (
            0.5 - float(x) / float(width - 1)
        )
        if _bearing_in_arcs(bearing, floor_arcs):
            _paint_ground(image, bearing, reach_m, FLOOR_BGR)
        elif _bearing_in_arcs(bearing, glass_arcs):
            _paint_ground(image, bearing, reach_m, GLASS_BGR)
    return image


def _same_bearing(actual, expected, tolerance=12.0):
    return abs(_wrap_deg(actual - expected)) <= tolerance


def _aligned_test_calibration():
    # Shared Go2 axis convention: x right, y down, z forward.
    body_from_panorama = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = body_from_panorama
    matrix[:3, 3] = [0.0, 0.0, 0.45]
    return PanoramaCalibration(
        width=360,
        height=180,
        forward_column=180.0,
        horizon_row=90.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=matrix,
    )


def test_open_rgb_ground_creates_one_candidate_per_broad_region():
    image = _make_panorama([(-180.0, 180.0)])

    candidates = build_panorama_candidates(
        image,
        max_candidates=12,
        max_region_width_deg=60.0,
        visual_margin_m=0.35,
        min_spacing_m=0.8,
    )

    assert len(candidates) == 6
    assert all(
        item["candidate_source"] == "panorama_rgb"
        for item in candidates
    )
    assert all(1.2 <= item["radius_m"] <= 4.5 for item in candidates)
    assert all(
        item["region_width_deg"] >= 50.0
        for item in candidates
    )
    assert all(
        math.hypot(
            left["forward_m"] - right["forward_m"],
            left["left_m"] - right["left_m"],
        )
        >= 0.8
        for index, left in enumerate(candidates)
        for right in candidates[index + 1 :]
    )
    for candidate in candidates:
        x, y = candidate["panorama_pixel"]
        pixel = image[y, x].astype(int)
        assert np.linalg.norm(pixel - np.asarray(FLOOR_BGR)) < 20


def test_separate_visible_corridors_are_all_represented():
    arcs = [(-115.0, -55.0), (20.0, 80.0), (145.0, 175.0)]
    image = _make_panorama(arcs, reach_m=3.3)

    candidates = build_panorama_candidates(
        image,
        min_region_width_deg=8.0,
        max_region_width_deg=60.0,
        visual_margin_m=0.35,
    )

    assert len(candidates) == len(arcs)
    for start, end in arcs:
        center = _wrap_deg((start + end) * 0.5)
        assert any(
            _same_bearing(item["bearing_deg"], center)
            for item in candidates
        )


def test_smooth_tinted_glass_is_not_used_as_rgb_ground():
    image = _make_panorama(
        [(30.0, 110.0)],
        glass_arcs=[(-145.0, -35.0)],
        reach_m=4.0,
    )

    candidates = build_panorama_candidates(
        image,
        max_region_width_deg=60.0,
        visual_margin_m=0.35,
    )

    assert len(candidates) >= 1
    assert all(
        _same_bearing(item["bearing_deg"], 70.0, 55.0)
        for item in candidates
    )
    assert not any(-145.0 <= item["bearing_deg"] <= -35.0 for item in candidates)


def test_lighting_shifted_floor_modes_are_both_covered():
    arcs = [(-110.0, -50.0), (25.0, 85.0)]
    image = _make_panorama(arcs, reach_m=3.5)
    warm_floor = (175, 190, 190)
    width = image.shape[1]
    for x in range(width):
        bearing = 360.0 * (0.5 - float(x) / float(width - 1))
        if _bearing_in_arcs(bearing, [arcs[1]]):
            _paint_ground(image, bearing, 3.5, warm_floor)

    candidates = build_panorama_candidates(
        image,
        max_region_width_deg=60.0,
        visual_margin_m=0.35,
    )

    assert any(
        _same_bearing(item["bearing_deg"], -80.0, 20.0)
        for item in candidates
    )
    assert any(
        _same_bearing(item["bearing_deg"], 55.0, 20.0)
        for item in candidates
    )


def test_uniform_vertical_column_is_not_treated_as_floor():
    arcs = [(-110.0, -40.0), (75.0, 145.0)]
    image = _make_panorama(arcs, reach_m=3.8)
    width = image.shape[1]
    column_arc = [(25.0, 45.0)]
    for x in range(width):
        bearing = 360.0 * (0.5 - float(x) / float(width - 1))
        if _bearing_in_arcs(bearing, column_arc):
            image[:, x] = (184, 189, 189)

    candidates = build_panorama_candidates(
        image,
        max_region_width_deg=60.0,
        visual_margin_m=0.35,
    )

    assert not any(
        _same_bearing(item["bearing_deg"], 35.0, 14.0)
        for item in candidates
    )


def test_near_obstacle_prevents_unjustified_far_candidate():
    image = _make_panorama(
        [(-180.0, 180.0)],
        reach_m=1.45,
    )

    candidates = build_panorama_candidates(
        image,
        min_range_m=1.2,
        visual_margin_m=0.35,
    )

    assert candidates == []


def test_panorama_projection_maps_directions_and_numbers():
    local = [
        {
            "forward_m": 3.0,
            "left_m": 0.0,
            "radius_m": 3.0,
        },
        {
            "forward_m": 0.0,
            "left_m": 3.0,
            "radius_m": 3.0,
        },
        {
            "forward_m": 0.0,
            "left_m": -3.0,
            "radius_m": 3.0,
        },
        {
            "forward_m": -3.0,
            "left_m": 0.0,
            "radius_m": 3.0,
        },
    ]
    projected = project_panorama_candidates(
        local,
        image_width=360,
        image_height=180,
        calibration=_aligned_test_calibration(),
        ground_height_m=-0.45,
    )

    by_x = {
        round(item["panorama_x"], 3): item
        for item in projected
    }
    assert by_x[0.0]["forward_m"] == -3.0
    assert by_x[0.25]["left_m"] == 3.0
    assert by_x[0.5]["forward_m"] == 3.0
    assert by_x[0.75]["left_m"] == -3.0
    assert [item["id"] for item in projected] == [1, 2, 3, 4]
    assert all(item["panorama_y"] > 0.5 for item in projected)


def test_panorama_annotation_preserves_shape():
    image = np.zeros((120, 240, 3), dtype=np.uint8)
    candidates = project_panorama_candidates(
        [
            {
                "forward_m": 3.0,
                "left_m": 0.0,
                "radius_m": 3.0,
            }
        ],
        image_width=240,
        image_height=120,
        calibration=_aligned_test_calibration(),
    )

    annotated = annotate_panorama_candidates(image, candidates)

    assert annotated.shape == image.shape
    assert np.any(annotated != image)
    assert np.any(
        np.all(
            annotated == np.asarray(
                [255, 225, 30],
                dtype=np.uint8,
            ),
            axis=2,
        )
    )


def test_projection_preserves_fused_bev_candidate_ids():
    candidates = [
        {
            "id": 7,
            "forward_m": 3.0,
            "left_m": -1.0,
            "radius_m": 3.16,
        },
        {
            "id": 3,
            "forward_m": 3.0,
            "left_m": 1.0,
            "radius_m": 3.16,
        },
    ]

    projected = project_panorama_candidates(
        candidates,
        image_width=360,
        image_height=180,
        calibration=_aligned_test_calibration(),
        preserve_ids=True,
    )

    # The panorama is sorted left-to-right while every number stays bound
    # to the candidate from the fused BEV.
    assert [item["id"] for item in projected] == [3, 7]


def test_selected_candidate_gets_distinct_panorama_marker():
    image = np.zeros((160, 480, 3), dtype=np.uint8)
    candidates = project_panorama_candidates(
        [
            {
                "id": 3,
                "forward_m": 3.0,
                "left_m": 0.0,
                "radius_m": 3.0,
            }
        ],
        image_width=480,
        image_height=160,
        calibration=_aligned_test_calibration(),
        preserve_ids=True,
    )

    annotated = annotate_panorama_candidates(
        image,
        candidates,
        selected_candidate=candidates[0],
    )

    assert annotated.shape == image.shape
    orange = np.asarray([0, 140, 255], dtype=np.uint8)
    assert np.any(np.all(annotated == orange, axis=2))


def test_panorama_marker_style_stays_identical_to_geometric_map():
    image = np.zeros((160, 480, 3), dtype=np.uint8)
    candidates = project_panorama_candidates(
        [
            {
                "id": 5,
                "forward_m": 3.0,
                "left_m": 0.5,
                "radius_m": 3.04,
            }
        ],
        image_width=480,
        image_height=160,
        calibration=_aligned_test_calibration(),
        preserve_ids=True,
    )

    plain = annotate_panorama_candidates(image, candidates)
    prefixed = annotate_panorama_candidates(
        image,
        candidates,
        label_prefix="P",
    )

    assert [item["id"] for item in candidates] == [5]
    assert prefixed.shape == plain.shape
    assert np.array_equal(prefixed, plain)


def test_calibrated_ground_projection_uses_body_extrinsics():
    calibration = _aligned_test_calibration()
    points = np.asarray(
        [
            [3.0, 0.0, -0.45],
            [0.0, 3.0, -0.45],
            [-3.0, 0.0, -0.45],
            [0.0, -3.0, -0.45],
        ],
        dtype=np.float64,
    )

    u, v, valid = project_body_points_to_panorama(
        calibration,
        points,
    )

    assert valid.all()
    assert np.allclose(
        [u[0], u[1], u[2], u[3]],
        [180.0, 90.0, 0.0, 270.0],
        atol=1e-6,
    )
    assert np.all(v > calibration.horizon_row)
    assert v[0] == np.min(v)


def test_panorama_image_is_aligned_with_candidate_projection_coordinates():
    matrix = np.eye(4, dtype=np.float64)
    calibration = PanoramaCalibration(
        width=360,
        height=180,
        forward_column=180.0,
        horizon_row=90.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=matrix,
    )
    image = np.zeros((180, 360, 3), dtype=np.uint8)
    image[40:50, 268:273] = 255

    aligned, alignment = align_panorama_to_body_forward(
        image,
        calibration,
    )

    assert alignment["shift_px"] == pytest.approx(-90.0)
    assert not np.any(aligned[40:50, 268:273])
    assert np.all(aligned[40:50, 178:183] == 255)


def test_calibrated_candidate_projection_preserves_ids_and_metadata():
    calibration = _aligned_test_calibration()
    projected = project_panorama_candidates(
        [
            {
                "id": 7,
                "forward_m": 3.0,
                "left_m": -1.0,
                "radius_m": math.hypot(3.0, 1.0),
                "local_z_m": -0.45,
            },
            {
                "id": 3,
                "forward_m": 3.0,
                "left_m": 1.0,
                "radius_m": math.hypot(3.0, 1.0),
                "local_z_m": -0.45,
            },
        ],
        image_width=720,
        image_height=360,
        calibration=calibration,
        preserve_ids=True,
    )

    assert [item["id"] for item in projected] == [3, 7]
    assert all(
        item["panorama_projection_model"]
        == "calibrated_equirectangular"
        for item in projected
    )
    assert all(
        "panorama_alignment_shift_px" in item
        for item in projected
    )
    assert all(
        item["panorama_y"] > 0.5
        for item in projected
    )


def test_panorama_target_box_bottom_inverts_ground_projection():
    calibration = _aligned_test_calibration()
    point = np.asarray([2.0, 1.5, -0.45], dtype=np.float64)
    u, v, valid = project_body_points_to_panorama(
        calibration,
        [point],
    )
    assert valid[0]
    u_norm = float(u[0]) / float(calibration.width)
    v_norm = float(v[0]) / float(calibration.height - 1)

    recovered = panorama_bbox_to_local_ground(
        calibration,
        [u_norm - 0.02, v_norm - 0.12, u_norm + 0.02, v_norm],
        ground_height_m=-0.45,
    )

    assert recovered is not None
    assert np.allclose(recovered, point, atol=1e-6)


def test_panorama_target_ray_rejects_non_floor_intersection():
    calibration = _aligned_test_calibration()
    # Looking above the horizon can never justify a floor target position.
    assert (
        panorama_bbox_to_local_ground(
            calibration,
            [0.48, 0.10, 0.52, 0.25],
            ground_height_m=-0.45,
        )
        is None
    )


def test_panorama_target_range_uses_lidar_points_inside_box():
    calibration = _aligned_test_calibration()
    close_points = np.asarray(
        [
            [0.48 + 0.01 * index, -0.04 + 0.01 * index, -0.10]
            for index in range(12)
        ],
        dtype=np.float64,
    )
    u, v, valid = project_body_points_to_panorama(
        calibration,
        close_points,
    )
    assert valid.all()
    u_norm = u / float(calibration.width)
    v_norm = v / float(calibration.height)
    bbox = [
        float(np.min(u_norm)) - 0.02,
        float(np.min(v_norm)) - 0.04,
        float(np.max(u_norm)) + 0.02,
        float(np.max(v_norm)) + 0.04,
    ]

    estimate = estimate_panorama_bbox_lidar_range(
        calibration,
        bbox,
        close_points,
        calibration.width,
        calibration.height,
    )

    assert estimate is not None
    assert estimate["source"] == "lidar_panorama_bbox"
    assert 0.48 <= estimate["distance_m"] <= 0.60
    assert estimate["point_count"] == len(close_points)


def test_elevated_target_uses_measured_range_not_floor_intersection():
    calibration = _aligned_test_calibration()
    elevated_point = np.asarray([0.52, 0.0, -0.10], dtype=np.float64)
    u, v, valid = project_body_points_to_panorama(
        calibration,
        [elevated_point],
    )
    assert valid[0]
    u_norm = float(u[0]) / float(calibration.width)
    v_norm = float(v[0]) / float(calibration.height)

    recovered = panorama_bbox_to_local_at_range(
        calibration,
        [u_norm - 0.02, v_norm - 0.08, u_norm + 0.02, v_norm],
        horizontal_range_m=0.52,
        ground_height_m=-0.45,
    )

    assert recovered is not None
    assert math.hypot(recovered[0], recovered[1]) == pytest.approx(
        0.52,
        abs=1e-6,
    )
    assert recovered[2] == pytest.approx(-0.45)


def test_transform_calibration_uses_base_from_body_matrix():
    calibration = _aligned_test_calibration()
    base_from_body = np.eye(4, dtype=np.float64)
    base_from_body[:3, 3] = [0.2, -0.1, 0.3]

    transformed = transform_panorama_calibration(
        calibration,
        base_from_body,
    )

    assert np.allclose(
        transformed.translation,
        [0.2, -0.1, 0.75],
    )
    assert np.allclose(
        transformed.rotation,
        calibration.rotation,
    )


def test_load_shared_astra_calibration_yaml(tmp_path):
    calibration = _aligned_test_calibration()
    path = tmp_path / "panorama.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "projection": {
                    "image_width": calibration.width,
                    "image_height": calibration.height,
                    "forward_column_px": calibration.forward_column,
                    "horizon_row_px": calibration.horizon_row,
                    "horizontal_fov_deg": calibration.horizontal_fov_deg,
                    "vertical_fov_deg": calibration.vertical_fov_deg,
                },
                "extrinsic": {
                    "matrix": calibration.body_from_panorama.tolist(),
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = load_panorama_calibration(path)

    assert loaded.width == 360
    assert loaded.height == 180
    assert np.allclose(
        loaded.body_from_panorama,
        calibration.body_from_panorama,
    )


def test_panorama_marker_wraps_across_horizontal_seam():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    candidates = [
        {
            "id": 4,
            "panorama_pixel": [118, 55],
            "panorama_x": 118.0 / 119.0,
            "panorama_y": 55.0 / 79.0,
        }
    ]

    annotated = annotate_panorama_candidates(
        image,
        candidates,
    )

    # The right-edge circle also draws its wrapped part at the left edge.
    assert np.any(annotated[:, :8] != 0)


def test_panorama_road_mask_projects_to_global_geometric_grid():
    calibration = _aligned_test_calibration()
    expected_local = np.asarray(
        [2.0, 0.0, -0.45],
        dtype=np.float64,
    )
    u, v, valid = project_body_points_to_panorama(
        calibration,
        [expected_local],
    )
    assert valid[0]
    road_mask = np.zeros(
        (calibration.height, calibration.width),
        dtype=bool,
    )
    center_u = int(round(float(u[0])))
    center_v = int(round(float(v[0])))
    road_mask[
        center_v - 2:center_v + 3,
        center_u - 2:center_u + 3,
    ] = True

    points, projection = panorama_road_mask_to_local_points(
        road_mask,
        calibration,
        -0.45,
        max_range_m=8.0,
        sample_width=320,
    )

    assert projection["mapped_points"] == len(points)
    assert len(points) > 0
    assert np.allclose(points[:, 2], -0.45)
    nearest = np.argmin(
        np.hypot(
            points[:, 0] - expected_local[0],
            points[:, 1] - expected_local[1],
        )
    )
    assert math.hypot(
        points[nearest, 0] - expected_local[0],
        points[nearest, 1] - expected_local[1],
    ) < 0.25

    geometric_meta = {
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": 0.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    geometric_mask, raster = (
        rasterize_panorama_road_points_to_geometric_mask(
            points,
            geometric_meta,
            grid_size=101,
        )
    )

    assert raster["points_in_map"] > 0
    assert geometric_mask[50, 70]
    assert raster["coverage_ratio"] > 0.0


def test_panorama_road_projection_rejects_upward_ray_pixels():
    calibration = _aligned_test_calibration()
    road_mask = np.zeros(
        (calibration.height, calibration.width),
        dtype=bool,
    )
    # The top rows look above the horizon and cannot intersect the floor.
    road_mask[0:20, :] = True

    points, projection = panorama_road_mask_to_local_points(
        road_mask,
        calibration,
        -0.45,
    )

    assert len(points) == 0
    assert projection["mapped_points"] == 0
    assert projection["rejected_out_of_range"] + (
        projection["rejected_upward"]
    ) > 0
    assert projection["reason"]


def test_ground_reference_skips_vertical_colour_mode():
    image = np.full(
        (480, 960, 3),
        190,
        dtype=np.uint8,
    )
    # The dominant grey also fills the area above the horizon and is rejected
    # as a wall.  A smaller lower-only floor colour mode must remain eligible.
    image[240:, :330] = (134, 141, 145)

    evidence = panorama_ground_evidence(
        image,
        max_range_m=3.0,
        camera_height_m=0.45,
        horizon_fraction=0.5,
    )

    assert evidence is not None
    assert np.count_nonzero(evidence["reachable"]) > 0
