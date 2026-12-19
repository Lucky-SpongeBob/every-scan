import math
from pathlib import Path
import sys

import cv2
import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from panorama_candidates import (  # noqa: E402
    annotate_panorama_candidates,
    build_panorama_candidates,
    project_panorama_candidates,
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
        camera_height_m=0.3,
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
    )

    annotated = annotate_panorama_candidates(image, candidates)

    assert annotated.shape == image.shape
    assert np.any(annotated != image)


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


def test_panorama_agent_alias_prefix_changes_only_vlm_label():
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
    assert np.count_nonzero(
        np.any(prefixed != plain, axis=2)
    ) > 0
