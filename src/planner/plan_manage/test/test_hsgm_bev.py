from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from hsgm_bev import (  # noqa: E402
    GEOMETRIC_FRONTIER_BGR,
    HSGM_CANDIDATE_OUTLINE_RADIUS,
    HSGM_CANDIDATE_OUTLINE_THICKNESS,
    HSGM_OBSTACLE_BGR,
    HSGM_WALKABLE_BGR,
    annotate_hsgm,
    build_geometric_frontier_candidates,
    build_hsgm_candidates,
    global_bev_reachable_mask,
    hsgm_pixel_to_world,
    refine_geometric_point_to_road_center,
    render_hsgm_base,
    render_hsgm_bev,
    validate_hsgm_free_point,
    world_to_hsgm_pixel,
)


def _synthetic_global_bev():
    image = np.full((200, 200, 3), (24, 24, 26), dtype=np.uint8)
    image[30:170, 40:160] = (120, 170, 105)
    image[70:130, 85:115] = (48, 48, 92)
    image[69:131, 84] = (0, 225, 255)
    image[69:131, 115] = (0, 225, 255)
    meta = {
        "size": 200,
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 20.0,
        "robot_x": -5.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    return image, meta


def test_hsgm_renderer_separates_geometry_and_unknown():
    image, meta = _synthetic_global_bev()
    canvas, layout, masks = render_hsgm_base(
        image,
        meta,
        output_size=768,
    )
    assert canvas is not None
    assert canvas.shape == (768, 768, 3)
    assert layout["map_rect"] == [84, 40, 600, 600]
    assert np.any(masks["walkable"] > 0)
    assert np.any(masks["obstacle"] > 0)
    assert np.any(masks["unknown"] > 0)
    assert np.any(
        np.all(canvas == np.asarray(HSGM_WALKABLE_BGR), axis=2)
    )
    assert np.any(
        np.all(canvas == np.asarray(HSGM_OBSTACLE_BGR), axis=2)
    )


def test_panorama_road_overlay_is_visual_and_preserves_safety_masks():
    image, meta = _synthetic_global_bev()
    without, _, masks_without = render_hsgm_bev(
        image,
        meta,
        output_size=768,
        candidates=[],
        build_candidates=False,
    )
    road_mask = np.zeros((600, 600), dtype=bool)
    road_mask[70:190, 130:250] = True
    rendered, output_meta, masks_with = render_hsgm_bev(
        image,
        meta,
        output_size=768,
        candidates=[],
        build_candidates=False,
        panorama_road_mask=road_mask,
        panorama_road_opacity=0.38,
    )

    assert np.array_equal(
        masks_with["walkable"],
        masks_without["walkable"],
    )
    assert np.array_equal(
        masks_with["obstacle"],
        masks_without["obstacle"],
    )
    assert np.array_equal(
        masks_with["unknown"],
        masks_without["unknown"],
    )
    supported_overlay = (
        (road_mask > 0) & (masks_without["walkable"] > 0)
    )
    assert output_meta["panorama_road_overlay"] == {
        "available": True,
        "map_pixels": int(np.count_nonzero(supported_overlay)),
        "opacity": 0.38,
        "visual_overlay_only": True,
    }
    # The overlay changes the map pixels but not the underlying safety masks.
    map_left, map_top, map_size, _ = output_meta["map_rect"]
    sample_v_local, sample_u_local = np.argwhere(
        supported_overlay
    )[0]
    sample_v = map_top + int(sample_v_local)
    sample_u = map_left + int(sample_u_local)
    sample = rendered[sample_v, sample_u]
    baseline = without[sample_v, sample_u]
    assert not np.array_equal(sample, baseline)
    obstacle_u = map_left + map_size // 2
    obstacle_v = map_top + map_size // 2
    assert np.array_equal(
        rendered[obstacle_v, obstacle_u],
        without[obstacle_v, obstacle_u],
    )
    obstacle_only = np.zeros((600, 600), dtype=bool)
    obstacle_only[300, 300] = True
    obstacle_rendered, obstacle_meta, _ = render_hsgm_bev(
        image,
        meta,
        output_size=768,
        candidates=[],
        build_candidates=False,
        panorama_road_mask=obstacle_only,
    )
    assert np.array_equal(obstacle_rendered, without)
    assert obstacle_meta["panorama_road_overlay"]["available"] is False
    assert obstacle_meta["panorama_road_overlay"]["map_pixels"] == 0


def test_hsgm_safety_masks_ignore_robot_annotations_on_display_image():
    safety_image, meta = _synthetic_global_bev()
    display_image = safety_image.copy()
    # The display image contains a robot marker over confirmed road.  The
    # safety mask must continue to see the road underneath it.
    display_image[94:106, 44:56] = (255, 0, 255)

    _, layout, expected_masks = render_hsgm_base(
        safety_image,
        meta,
        output_size=768,
    )
    _, _, annotated_masks = render_hsgm_base(
        display_image,
        meta,
        output_size=768,
    )
    rendered, output_meta, safety_masks = render_hsgm_bev(
        display_image,
        meta,
        output_size=768,
        build_candidates=False,
        safety_image=safety_image,
    )
    robot_u, robot_v = world_to_hsgm_pixel(
        meta["robot_x"],
        meta["robot_y"],
        layout,
    )
    map_left, map_top, map_size, _ = layout["map_rect"]
    robot_x = int(round(robot_u - map_left))
    robot_y = int(round(robot_v - map_top))
    robot_x = max(0, min(map_size - 1, robot_x))
    robot_y = max(0, min(map_size - 1, robot_y))

    assert expected_masks["walkable"][robot_y, robot_x] > 0
    assert annotated_masks["walkable"][robot_y, robot_x] == 0
    assert rendered is not None
    assert output_meta["safety_mask_source"] == "global_safety_image"
    assert np.array_equal(
        safety_masks["walkable"],
        expected_masks["walkable"],
    )
    assert np.array_equal(
        safety_masks["obstacle"],
        expected_masks["obstacle"],
    )
    assert np.array_equal(
        safety_masks["unknown"],
        expected_masks["unknown"],
    )


def test_global_reachability_excludes_branch_behind_narrow_gap():
    masks = {
        "walkable": np.full((100, 100), 255, dtype=np.uint8),
        "obstacle": np.zeros((100, 100), dtype=np.uint8),
        "unknown": np.zeros((100, 100), dtype=np.uint8),
    }
    masks["walkable"][:, 50] = 0
    masks["obstacle"][:, 50] = 255
    masks["walkable"][49:51, 50] = 255
    masks["obstacle"][49:51, 50] = 0
    layout = {
        "map_rect": [0, 0, 100, 100],
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": -4.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }

    reachable, reason = global_bev_reachable_mask(
        masks,
        layout,
        robot_radius_m=0.12,
    )

    assert reason == ""
    assert reachable[50, 20]
    assert not reachable[50, 80]


def test_vlm_road_refinement_rejects_unknown_and_moves_to_center():
    masks = {
        "walkable": np.zeros((101, 101), dtype=np.uint8),
        "obstacle": np.zeros((101, 101), dtype=np.uint8),
        "unknown": np.full((101, 101), 255, dtype=np.uint8),
    }
    masks["walkable"][:, 40:61] = 255
    masks["unknown"][:, 40:61] = 0
    masks["obstacle"][:, :40] = 255
    masks["obstacle"][:, 61:] = 255
    layout = {
        "map_rect": [0, 0, 101, 101],
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": 0.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    panorama_road = np.zeros((101, 101), dtype=bool)
    panorama_road[:, 44:57] = True

    refined, reason = refine_geometric_point_to_road_center(
        masks,
        layout,
        0.39,
        0.50,
        panorama_road_mask=panorama_road,
        snap_max_distance_m=1.25,
        min_clearance_m=0.28,
    )

    assert reason == ""
    assert refined is not None
    assert refined["bev_x"] == 0.50
    assert refined["bev_y"] == 0.50
    assert refined["panorama_road_aligned"] is True
    assert refined["candidate_source"] == "panorama_road_centerline"
    assert refined["clearance_m"] >= 0.6
    assert refined["correction_distance_m"] > 1.0


def test_hsgm_world_roundtrip_and_clearance_candidates():
    image, meta = _synthetic_global_bev()
    canvas, layout, masks = render_hsgm_base(image, meta)
    semantic_objects = [
        {
            "global_id": 1,
            "label": "chair",
            "confidence": 0.9,
            "world_xyz": [-2.5, 1.0, 0.0],
        }
    ]
    candidates = build_hsgm_candidates(
        masks,
        layout,
        semantic_objects,
    )
    assert candidates
    for candidate in candidates:
        assert (
            np.hypot(
                candidate["world_x"] + 2.5,
                candidate["world_y"] - 1.0,
            )
            >= 0.5
        )
    pixel = world_to_hsgm_pixel(-2.5, 1.0, layout)
    world = hsgm_pixel_to_world(pixel[0], pixel[1], layout)
    assert np.allclose(world, [-2.5, 1.0], atol=0.05)

    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=candidates,
        build_candidates=False,
    )
    assert rendered.shape == (768, 768, 3)
    assert output_meta["candidates"] == candidates
    assert "semantic_objects" not in output_meta


def test_hsgm_free_point_accepts_connected_road_and_rejects_unsafe_cells():
    image, meta = _synthetic_global_bev()
    _, layout, masks = render_hsgm_base(image, meta)

    selected, reason = validate_hsgm_free_point(
        masks,
        layout,
        0.35,
        0.40,
        min_range_m=0.35,
        max_range_m=5.5,
        clearance_m=0.28,
    )
    assert reason == ""
    assert selected["geometric_clicked"] is True
    assert selected["robot_connected"] is True
    assert selected["radius_m"] > 2.0
    assert selected["clearance_m"] >= 0.28

    selected, reason = validate_hsgm_free_point(
        masks,
        layout,
        0.50,
        0.50,
    )
    assert selected is None
    assert reason == "clicked_geometric_obstacle"

    selected, reason = validate_hsgm_free_point(
        masks,
        layout,
        0.20,
        0.50,
    )
    assert selected is None
    assert reason == "geometric_point_clearance_too_small"

    selected, reason = validate_hsgm_free_point(
        masks,
        layout,
        0.35,
        0.40,
        semantic_objects=[
            {
                "label": "chair",
                "world_xyz": [-3.0, 2.0, 0.0],
            }
        ],
    )
    assert selected is None
    assert reason == "geometric_point_too_close_to_semantic_object"


def test_hsgm_free_point_snaps_edge_click_along_connected_road():
    image, meta = _synthetic_global_bev()
    _, layout, masks = render_hsgm_base(image, meta)

    selected, reason = validate_hsgm_free_point(
        masks,
        layout,
        0.20,
        0.50,
        clearance_m=0.28,
        snap_max_distance_m=1.5,
    )

    assert reason == ""
    assert selected is not None
    assert selected["geometric_clearance_snapped"] is True
    assert selected["geometric_clearance_snap_distance_m"] > 0.0
    assert selected["clearance_m"] >= 0.28
    assert selected["requested_bev_x"] == 0.2
    assert selected["requested_bev_y"] == 0.5
    assert selected["bev_x"] != selected["requested_bev_x"]
    assert selected["robot_connected"] is True


def test_hsgm_free_point_rejects_disconnected_road_component():
    image = np.full((200, 200, 3), (24, 24, 26), dtype=np.uint8)
    image[75:125, 20:65] = (120, 170, 105)
    image[75:125, 135:180] = (120, 170, 105)
    meta = {
        "size": 200,
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 20.0,
        "robot_x": -5.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    _, layout, masks = render_hsgm_base(image, meta)

    selected, reason = validate_hsgm_free_point(
        masks,
        layout,
        0.72,
        0.50,
    )

    assert selected is None
    assert reason == "clicked_point_disconnected_from_robot"


def test_hsgm_candidates_ignore_person_for_clearance():
    image, meta = _synthetic_global_bev()
    _, layout, masks = render_hsgm_base(image, meta)
    person = {
        "global_id": 1,
        "label": " Person ",
        "confidence": 0.95,
        "world_xyz": [-2.5, 1.0, 0.0],
    }
    chair = {
        "global_id": 2,
        "label": "chair",
        "confidence": 0.9,
        "world_xyz": [2.0, -1.0, 0.0],
    }

    with_person_candidates = build_hsgm_candidates(
        masks,
        layout,
        [person, chair],
    )
    without_person_candidates = build_hsgm_candidates(
        masks,
        layout,
        [chair],
    )
    assert with_person_candidates == without_person_candidates

    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=without_person_candidates,
        build_candidates=False,
    )
    assert rendered.shape == (768, 768, 3)
    assert "semantic_objects" not in output_meta


def test_geometric_frontier_candidates_are_distinct_from_fused_candidates():
    image, meta = _synthetic_global_bev()
    _, layout, masks = render_hsgm_base(image, meta)
    frontier_candidates = build_geometric_frontier_candidates(
        masks,
        layout,
        max_range_m=12.0,
        max_candidates=12,
    )
    assert frontier_candidates
    assert all(
        item["candidate_source"] == "geometric_frontier"
        and item["frontier"] is True
        for item in frontier_candidates
    )
    fused_candidates = [
        {
            "id": 1,
            "world_x": -4.0,
            "world_y": 0.0,
            "candidate_source": "fused_local_bev",
        }
    ]
    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=fused_candidates,
        frontier_candidates=frontier_candidates,
        build_candidates=False,
    )
    assert output_meta["candidates"] == fused_candidates
    assert output_meta["frontier_candidates"] == frontier_candidates
    assert "semantic_objects" not in output_meta
    pixel_colors = rendered.reshape(-1, 3)
    assert np.any(
        np.all(
            pixel_colors == np.asarray(GEOMETRIC_FRONTIER_BGR),
            axis=1,
        )
    )


def test_geometry_render_uses_only_supplied_fused_candidates():
    image, meta = _synthetic_global_bev()
    fused_candidates = [
        {
            "id": 7,
            "world_x": -5.0,
            "world_y": 1.2,
            "candidate_source": "fused_local_bev",
        },
        {
            "id": 2,
            "world_x": -3.5,
            "world_y": -1.0,
            "candidate_source": "fused_local_bev",
        },
    ]

    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=fused_candidates,
        build_candidates=False,
    )
    empty, empty_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
    )

    assert [item["id"] for item in output_meta["candidates"]] == [7, 2]
    assert all(
        item["candidate_source"] == "fused_local_bev"
        for item in output_meta["candidates"]
    )
    assert empty_meta["candidates"] == []
    assert not np.array_equal(rendered, empty)


def test_geometry_render_marks_detected_target_and_safe_observation():
    image, meta = _synthetic_global_bev()
    detected_target = {
        "label": "饮水机",
        "confidence": 0.95,
        "world_xyz": [-2.5, 0.0, 0.0],
        "bbox_norm": [0.62, 0.32, 0.66, 0.65],
    }
    observation_world = [-3.6, 0.0]

    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        target_world=observation_world,
        build_candidates=False,
        detected_target=detected_target,
        target_label="OBSERVE",
    )
    empty, empty_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
    )

    assert not np.array_equal(rendered, empty)
    assert output_meta["detected_target"]["label"] == "饮水机"
    assert output_meta["detected_target"]["world_xyz"] == [-2.5, 0.0, 0.0]
    assert output_meta["target_world_xyz"] == [-3.6, 0.0]
    assert output_meta["target_label"] == "OBSERVE"
    assert "detected_target" not in empty_meta


def test_geometry_render_marks_vlm_point_without_detected_object():
    image, meta = _synthetic_global_bev()
    target_world = [-3.2, 1.4]

    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        target_world=target_world,
        build_candidates=False,
        target_label="VLM TARGET",
    )
    empty, _, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
    )

    assert not np.array_equal(rendered, empty)
    assert output_meta["target_world_xyz"] == target_world
    assert output_meta["target_label"] == "VLM TARGET"
    assert "detected_target" not in output_meta


def test_global_candidate_markers_are_compact_numbered_points():
    image, meta = _synthetic_global_bev()
    canvas, layout, _ = render_hsgm_base(
        image,
        meta,
        output_size=768,
    )
    pixel = world_to_hsgm_pixel(-3.0, -3.0, layout)
    assert pixel is not None
    candidate = {
        "id": 12,
        "canvas_u": pixel[0],
        "canvas_v": pixel[1],
    }

    annotated = annotate_hsgm(
        canvas,
        layout,
        candidates=[candidate],
        trajectory=[],
    )

    u = int(round(pixel[0]))
    v = int(round(pixel[1]))
    margin = 18
    y0 = max(0, v - margin)
    y1 = min(annotated.shape[0], v + margin + 1)
    x0 = max(0, u - margin)
    x1 = min(annotated.shape[1], u + margin + 1)
    changed = np.any(
        annotated[y0:y1, x0:x1] != canvas[y0:y1, x0:x1],
        axis=2,
    )
    changed_y, changed_x = np.nonzero(changed)
    radii = np.hypot(
        changed_x + x0 - u,
        changed_y + y0 - v,
    )

    assert changed_y.size > 0
    assert (
        float(radii.max())
        <= HSGM_CANDIDATE_OUTLINE_RADIUS
        + HSGM_CANDIDATE_OUTLINE_THICKNESS
        + 2.0
    )
    assert changed_y.size < 300


def test_geometry_render_draws_approved_goal_history():
    image, meta = _synthetic_global_bev()
    trajectory = [
        {
            "sequence": 1,
            "world_x": -7.0,
            "world_y": -2.0,
        },
        {
            "sequence": 2,
            "world_x": -5.0,
            "world_y": 0.0,
        },
        {
            "sequence": 3,
            "world_x": -3.0,
            "world_y": 1.0,
        },
    ]

    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
        trajectory=trajectory,
    )
    without_history, empty_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
        trajectory=[],
    )
    legacy, legacy_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
    )

    assert not np.array_equal(rendered, without_history)
    assert output_meta["trajectory"] == trajectory
    assert output_meta["trajectory_count"] == 3
    assert output_meta["trajectory_in_view_count"] == 3
    assert output_meta["trajectory_length_m"] > 4.0
    assert output_meta["trajectory_segment_count"] == 1
    assert empty_meta["trajectory"] == []
    assert empty_meta["trajectory_count"] == 0
    assert empty_meta["trajectory_in_view_count"] == 0
    assert "trajectory" not in legacy_meta
    assert not np.array_equal(legacy, without_history)


def test_geometry_trajectory_does_not_join_across_odometry_gap():
    image, meta = _synthetic_global_bev()
    trajectory = [
        {
            "sequence": 1,
            "segment_id": 1,
            "connected_from_previous": False,
            "draw_marker": False,
            "world_x": -7.0,
            "world_y": -2.0,
        },
        {
            "sequence": 2,
            "segment_id": 1,
            "connected_from_previous": True,
            "draw_marker": False,
            "world_x": -6.0,
            "world_y": -2.0,
        },
        {
            "sequence": 3,
            "segment_id": 2,
            "connected_from_previous": False,
            "draw_marker": False,
            "world_x": 3.0,
            "world_y": 2.0,
        },
    ]

    rendered, output_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
        trajectory=trajectory,
    )
    joined = [dict(item) for item in trajectory]
    joined[2]["connected_from_previous"] = True
    joined[2]["segment_id"] = 1
    joined_image, joined_meta, _ = render_hsgm_bev(
        image,
        meta,
        candidates=[],
        build_candidates=False,
        trajectory=joined,
    )

    assert output_meta["trajectory_segment_count"] == 2
    assert output_meta["trajectory_length_m"] == 1.0
    assert joined_meta["trajectory_segment_count"] == 1
    assert joined_meta["trajectory_length_m"] > 10.0
    assert not np.array_equal(rendered, joined_image)
