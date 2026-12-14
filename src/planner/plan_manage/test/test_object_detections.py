from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from vlm_pixel_shadow import (  # noqa: E402
    draw_semantic_objects_on_bev,
    draw_object_detections,
    parse_object_detections,
    resize_display_image,
    world_target_to_bev,
)


def test_parse_object_detections_keeps_class_confidence_and_bbox():
    detections = parse_object_detections(
        {
            "objects": [
                {
                    "class": "chair",
                    "confidence": 0.82,
                    "bbox": [100, 120, 64, 96],
                },
                {
                    "class": "",
                    "confidence": 0.5,
                    "bbox": [0, 0, 10, 10],
                },
                {
                    "class": "trash can",
                    "confidence": 0.4,
                    "bbox": [1, 2, 0, 30],
                },
            ]
        }
    )

    assert detections == [
        {
            "label": "chair",
            "confidence": 0.82,
            "bbox": (100, 120, 64, 96),
        }
    ]


def test_draw_object_detections_marks_the_rgb_frame():
    image = np.zeros((180, 240, 3), dtype=np.uint8)
    detections = [
        {
            "label": "chair",
            "confidence": 0.82,
            "bbox": (100, 40, 80, 100),
        }
    ]

    result = draw_object_detections(image, detections)

    assert result is image
    assert np.count_nonzero(image[40, 100:181]) > 0
    assert np.count_nonzero(image[140, 100:181]) > 0
    assert np.count_nonzero(image[40:141, 100]) > 0
    assert np.count_nonzero(image[40:141, 180]) > 0


def test_world_target_projects_into_robot_centered_bev():
    bev_x, bev_y, forward, left = world_target_to_bev(
        [1.8, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        0.0,
        9.0,
    )

    assert round(bev_x, 4) == 0.5
    assert round(bev_y, 4) == 0.3
    assert round(forward, 4) == 1.8
    assert round(left, 4) == 0.0


def test_semantic_bev_marker_draws_instance_label_at_projected_position():
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    result = draw_semantic_objects_on_bev(
        image,
        [
            {
                "label": "chair",
                "confidence": 0.82,
                "bev_x": 0.5,
                "bev_y": 0.3,
            }
        ],
    )

    assert result is image
    assert np.count_nonzero(image[30:48, 52:69]) > 0
    assert np.count_nonzero(image[-60:, -110:]) > 0


def test_display_image_resize_limits_camera_overlay_bandwidth():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)

    resized = resize_display_image(image, 960)

    assert resized.shape == (540, 960, 3)
    assert resize_display_image(resized, 960) is resized
