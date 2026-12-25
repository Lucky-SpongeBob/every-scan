import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from builtin_interfaces.msg import Time
from std_msgs.msg import Header


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import vlm_pixel_shadow as vlm_module  # noqa: E402

from panorama_candidates import PanoramaCalibration  # noqa: E402
from panorama_road_segmentation import (  # noqa: E402
    LatestPanoramaRoadSegmenter,
    RoadMaskResult,
    ROAD_CLASS_IDS,
    ROAD_OVERLAY_BGR,
    SegformerRoadSegmenter,
    apply_road_mask_overlay,
    prepare_segformer_input,
    restrict_road_mask_to_min_ground_range,
    road_mask_from_probability,
    road_probability_from_logits,
    segformer_input_dimensions,
    stabilize_road_mask_for_static_scene,
)
from vlm_pixel_shadow import (  # noqa: E402
    PANORAMA_ROAD_PAINT_PROMPT_RULE,
    VlmPixelShadow,
    annotate_panorama_for_vlm,
    prompt_with_panorama_road_paint_rule,
    reproject_fused_candidates_to_robot_frame,
)


def test_segformer_preprocessing_matches_image_processor_contract():
    image = np.zeros((90, 180, 3), dtype=np.uint8)
    image[:, :, 0] = 255

    tensor = prepare_segformer_input(image, input_size=64)

    assert tensor.shape == (1, 3, 32, 64)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor[0, 0], -0.485 / 0.229)
    assert np.allclose(tensor[0, 1], -0.456 / 0.224)
    assert np.allclose(tensor[0, 2], (1.0 - 0.406) / 0.225)


def test_segformer_input_preserves_panorama_aspect_ratio():
    assert segformer_input_dimensions(960, 1920, 384) == (192, 384)
    assert segformer_input_dimensions(480, 960, 384) == (192, 384)
    assert segformer_input_dimensions(1080, 3840, 384) == (96, 384)
    assert segformer_input_dimensions(1920, 960, 384) == (384, 192)


def test_road_probability_combines_only_floor_road_sidewalk_and_path():
    logits = np.zeros((1, 150, 2, 2), dtype=np.float32)
    logits[0, 3, 0, 0] = 10.0
    logits[0, 6, 0, 1] = 10.0
    logits[0, 11, 1, 0] = 10.0
    logits[0, 52, 1, 1] = 10.0
    class19 = np.zeros((1, 150, 1, 1), dtype=np.float32)
    class19[0, 19, 0, 0] = 10.0

    probability = road_probability_from_logits(logits)
    non_road_probability = road_probability_from_logits(class19)

    assert ROAD_CLASS_IDS == (3, 6, 11, 52)
    assert np.all(probability > 0.95)
    assert np.all(non_road_probability < 0.001)


def test_road_mask_thresholds_and_resizes_without_inventing_pixels():
    present = np.ones((4, 4), dtype=np.float32)
    absent = np.zeros((4, 4), dtype=np.float32)

    present_mask = road_mask_from_probability(
        present,
        120,
        60,
        threshold=0.55,
    )
    absent_mask = road_mask_from_probability(
        absent,
        120,
        60,
        threshold=0.55,
    )

    assert present_mask.shape == (60, 120)
    assert present_mask.dtype == np.bool_
    assert np.all(present_mask)
    assert not np.any(absent_mask)


def test_road_mask_discards_small_disconnected_false_positives():
    probability = np.zeros((32, 48), dtype=np.float32)
    probability[5:13, 5:13] = 1.0
    probability[20:23, 35:38] = 1.0

    mask = road_mask_from_probability(
        probability,
        240,
        160,
        threshold=0.65,
        min_component_cells=32,
    )

    assert np.any(mask[25:65, 25:65])
    assert not np.any(mask[100:115, 175:190])


def test_road_mask_hides_self_occluded_near_ground():
    mask = np.ones((100, 20), dtype=bool)

    filtered = restrict_road_mask_to_min_ground_range(
        mask,
        camera_height_m=0.45,
        horizon_fraction=0.5,
        min_range_m=0.35,
    )

    assert not np.any(filtered[:50])
    assert np.all(filtered[50:78])
    assert not np.any(filtered[80:])


def test_road_mask_can_preserve_ground_to_image_bottom_for_display():
    mask = np.ones((100, 20), dtype=bool)

    filtered = restrict_road_mask_to_min_ground_range(
        mask,
        camera_height_m=0.45,
        horizon_fraction=0.5,
        min_range_m=None,
    )

    assert not np.any(filtered[:50])
    assert np.all(filtered[50:])


def test_static_road_mask_fills_one_frame_boundary_notch_only():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    previous = np.zeros((100, 200), dtype=bool)
    previous[40:80, 50:150] = True
    current = previous.copy()
    current[:, 149] = False

    baseline, small = stabilize_road_mask_for_static_scene(
        current,
        image,
        previous,
        None,
    )
    stabilized, _ = stabilize_road_mask_for_static_scene(
        current,
        image,
        previous,
        small,
    )

    assert np.array_equal(baseline, current)
    assert not np.array_equal(stabilized, current)
    assert np.array_equal(stabilized, previous)


def test_static_road_mask_resets_when_scene_or_mask_really_changes():
    previous_image = np.zeros((100, 200, 3), dtype=np.uint8)
    moved_image = np.full((100, 200, 3), 255, dtype=np.uint8)
    previous = np.zeros((100, 200), dtype=bool)
    previous[20:50, 20:60] = True
    current = previous.copy()
    current[:, 59] = False
    previous_small = cv2.resize(
        cv2.cvtColor(previous_image, cv2.COLOR_BGR2GRAY),
        (160, 80),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)

    moved, _ = stabilize_road_mask_for_static_scene(
        current,
        moved_image,
        previous,
        previous_small,
    )
    changed_mask = np.zeros_like(previous)
    changed_mask[70:90, 150:190] = True
    changed, _ = stabilize_road_mask_for_static_scene(
        changed_mask,
        previous_image,
        previous,
        previous_small,
    )

    assert np.array_equal(moved, current)
    assert np.array_equal(changed, changed_mask)


def test_segformer_defaults_use_native_panorama_refinement():
    segmenter = SegformerRoadSegmenter()

    assert segmenter.input_size == 512
    assert segmenter.threshold == 0.65
    assert segmenter.min_component_cells == 32


def test_road_overlay_only_changes_selected_pixels():
    image = np.full((40, 80, 3), 10, dtype=np.uint8)
    mask = np.zeros((40, 80), dtype=bool)
    mask[10:30, 20:60] = True

    annotated = apply_road_mask_overlay(
        image,
        mask,
        color_bgr=ROAD_OVERLAY_BGR,
        opacity=0.40,
        draw_contours=False,
    )

    assert annotated.shape == image.shape
    assert np.array_equal(annotated[:10], image[:10])
    assert not np.array_equal(annotated[15:25, 25:55], image[15:25, 25:55])
    expected = (
        image[20, 40].astype(np.float32) * 0.6
        + np.asarray(ROAD_OVERLAY_BGR, dtype=np.float32) * 0.4
    )
    assert np.allclose(annotated[20, 40], expected, atol=1)


def test_candidates_and_target_boxes_stay_above_road_color():
    image = np.zeros((120, 240, 3), dtype=np.uint8)
    road_mask = np.ones((120, 240), dtype=bool)
    stamp = SimpleNamespace(sec=1_700_000_000, nanosec=0)

    annotated = annotate_panorama_for_vlm(
        image,
        stamp,
        0.0,
        candidates=[
            {
                "id": 1,
                "panorama_pixel": [120, 70],
            }
        ],
        road_mask=road_mask,
        road_overlay_opacity=0.38,
    )

    road_color = (
        np.asarray(ROAD_OVERLAY_BGR, dtype=np.float32) * 0.38
    ).astype(np.uint8)
    background = annotated[85:100, 70:100]
    assert np.all(
        np.linalg.norm(
            background.astype(np.float32) - road_color,
            axis=2,
        )
        < 4.0
    )
    assert not np.array_equal(annotated[70, 120], road_color)


def test_confirmed_candidates_reproject_into_new_robot_pose():
    candidates = [
        {
            "id": 4,
            "forward_m": 2.0,
            "left_m": 0.5,
            "local_z_m": -0.4,
            "panorama_frame_stamp_ns": 100,
        }
    ]
    world_candidates = [
        {
            "id": 4,
            "world_x": 2.0,
            "world_y": 0.5,
        }
    ]

    carried = reproject_fused_candidates_to_robot_frame(
        candidates,
        world_candidates,
        (0.5, 0.0, np.pi / 2.0),
        max_range_m=2.0,
    )

    assert len(carried) == 1
    assert carried[0]["id"] == 4
    assert carried[0]["forward_m"] == 0.5
    assert carried[0]["left_m"] == -1.5
    assert carried[0]["radius_m"] == 1.581
    assert carried[0]["local_z_m"] == -0.4
    assert carried[0]["panorama_candidate_carried"] is True
    assert (
        reproject_fused_candidates_to_robot_frame(
            candidates,
            world_candidates,
            (0.5, 0.0, np.pi / 2.0),
            max_range_m=1.0,
        )
        == []
    )


def test_road_paint_prompt_rule_is_added_only_to_marked_panorama():
    marked_images = [
        {
            "label": (
                "IMAGE 4 PANORAMA; PANORAMA ROAD PAINT "
                "(visual overlay only)"
            ),
            "jpeg": b"jpeg",
        }
    ]

    prompt = prompt_with_panorama_road_paint_rule(
        "请选择下一步。",
        marked_images,
    )

    assert prompt.startswith("请选择下一步。")
    assert PANORAMA_ROAD_PAINT_PROMPT_RULE in prompt
    assert "全景相机当前画面中视觉识别到的可见路面区域" in prompt
    assert "相机当前确实看到并判断为路面外观的区域" in prompt
    assert "不是真实物体" in prompt
    assert "不要让绿色覆盖改变" in prompt
    assert "SCAN 安全约束" in prompt
    assert (
        prompt_with_panorama_road_paint_rule(prompt, marked_images)
        == prompt
    )
    assert (
        prompt_with_panorama_road_paint_rule(
            "普通前置相机请求",
            [{"label": "IMAGE 1 CURRENT_FRONT", "jpeg": b"jpeg"}],
        )
        == "普通前置相机请求"
    )


def test_query_json_applies_road_paint_rule_before_sending(monkeypatch):
    captured = {}

    def settle(args, prompt, images, **kwargs):
        captured["prompt"] = prompt
        captured["images"] = images
        captured["kwargs"] = kwargs
        return {"ok": True}

    monkeypatch.setattr(vlm_module, "_query_vlm_json", settle)
    images = [
        {
            "label": "IMAGE 4 PANORAMA; PANORAMA ROAD PAINT",
            "jpeg": b"jpeg",
        }
    ]

    result = vlm_module.query_json(
        SimpleNamespace(),
        "请根据三种观测选择路线。",
        images,
        max_tokens=640,
    )

    assert result == {"ok": True}
    assert PANORAMA_ROAD_PAINT_PROMPT_RULE in captured["prompt"]
    assert captured["images"] is images
    assert captured["kwargs"]["max_tokens"] == 640


class StaticRoadWorker:
    def __init__(self, mask):
        self.mask = mask
        self.submitted = []

    def latest_result(self, **_kwargs):
        return RoadMaskResult(
            mask=self.mask,
            source_stamp_ns=100_000_000_000,
            source_monotonic=time.monotonic(),
            completed_monotonic=time.monotonic(),
            sequence=1,
            inference_ms=100.0,
        )

    def submit(self, image, frame_stamp_ns):
        self.submitted.append((image.shape, frame_stamp_ns))
        return len(self.submitted)


def _stable_panorama_calibration():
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
    matrix[:3, 3] = [0.05, -0.06, 0.45]
    return PanoramaCalibration(
        width=360,
        height=180,
        forward_column=180.0,
        horizon_row=90.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=matrix,
    )


def test_road_paint_publishes_new_frames_without_stale_candidates():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_candidate_overlay_width=320,
        panorama_camera_height_m=0.45,
        panorama_horizon_fraction=0.5,
        panorama_forward_offset_deg=0.0,
        panorama_road_max_mask_age=0.75,
        panorama_road_overlay_opacity=0.38,
    )
    source = np.zeros((160, 320, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = Header(
        stamp=Time(sec=101, nanosec=0)
    )
    node.latest_panorama_candidates = [
        {
            "id": 1,
            "panorama_frame_stamp_ns": 100_000_000_000,
        }
    ]
    node.panorama_candidate_revision = ("test", 1)
    node.panorama_overlay_last_frame_stamp_ns = None
    node.panorama_overlay_last_candidate_revision = None
    node.panorama_overlay_last_target_revision = None
    node.panorama_overlay_last_selected_key = None
    node.panorama_overlay_last_road_revision = None
    node.panorama_road_segmenter = StaticRoadWorker(
        np.ones((160, 320), dtype=bool)
    )
    published = []
    node.panorama_candidate_overlay_pub = SimpleNamespace(
        publish=published.append
    )

    assert node.publish_panorama_candidate_overlay() is True

    assert len(published) == 1
    assert node.panorama_road_segmenter.submitted == [
        ((160, 320, 3), 101_000_000_000)
    ]
    image = np.frombuffer(
        published[0].data,
        dtype=np.uint8,
    ).reshape(published[0].height, published[0].width, 3)
    assert image.shape == (160, 320, 3)
    road_color = (
        np.asarray(ROAD_OVERLAY_BGR, dtype=np.float32) * 0.38
    )
    top = image[:60]
    top_road = (
        np.linalg.norm(
            top.astype(np.float32) - road_color,
            axis=2,
        )
        < 6.0
    )
    assert not np.any(top_road)
    # Exclude the contour, direction grid and label pixels while sampling
    # the near-ground area immediately above the image's bottom edge.
    bottom = image[120:150, 90:150]
    bottom_road = (
        np.linalg.norm(
            bottom.astype(np.float32) - road_color,
            axis=2,
        )
        < 6.0
    )
    assert np.all(bottom_road)


def test_road_paint_does_not_carry_stale_astra_candidates():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_candidate_overlay_width=320,
        panorama_camera_height_m=0.45,
        panorama_horizon_fraction=0.5,
        panorama_forward_offset_deg=0.0,
        panorama_road_max_mask_age=0.75,
        panorama_road_overlay_opacity=0.38,
        panorama_candidate_max_range_m=2.95,
        panorama_candidate_visual_hold_seconds=2.0,
    )
    source = np.zeros((160, 320, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = Header(
        stamp=Time(sec=101, nanosec=0)
    )
    node.latest_panorama_candidates = [
        {
            "id": 3,
            "forward_m": 2.0,
            "left_m": 0.2,
            "radius_m": 2.01,
            "local_z_m": -0.4,
            "panorama_frame_stamp_ns": 100_000_000_000,
            "fusion_source_stamps_ns": {"panorama": 100_000_000_000},
        }
    ]
    node.latest_fused_global_candidates = [
        {
            "id": 3,
            "world_x": 2.0,
            "world_y": 0.2,
        }
    ]
    node.latest_fused_candidate_monotonic = time.monotonic()
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        )
    )
    node.panorama_candidate_revision = ("test", 1)
    node.panorama_overlay_last_frame_stamp_ns = None
    node.panorama_overlay_last_candidate_revision = None
    node.panorama_overlay_last_target_revision = None
    node.panorama_overlay_last_selected_key = None
    node.panorama_overlay_last_road_revision = None
    node.panorama_road_segmenter = StaticRoadWorker(
        np.ones((160, 320), dtype=bool)
    )
    published = []
    node.panorama_candidate_overlay_pub = SimpleNamespace(
        publish=published.append
    )

    assert node.publish_panorama_candidate_overlay() is True

    image = np.frombuffer(
        published[0].data,
        dtype=np.uint8,
    ).reshape(published[0].height, published[0].width, 3)
    candidate_color = (
        (image[:, :, 0] == 255)
        & (image[:, :, 1] == 225)
        & (image[:, :, 2] == 30)
    )
    assert not np.any(candidate_color)


def test_stationary_stable_candidate_reprojects_without_vanishing():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_candidate_overlay_width=320,
        panorama_road_max_mask_age=0.75,
        panorama_road_overlay_opacity=0.38,
        fused_source_max_age=0.85,
    )
    node.panorama_calibration = _stable_panorama_calibration()
    node.panorama_calibration_error = ""
    node.motion_ready = True
    node.is_moving = False
    node.latest_fused_ground_height_m = -0.45
    node.latest_fused_candidate_monotonic = time.monotonic()
    source = np.zeros((160, 320, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = Header(
        stamp=Time(sec=101, nanosec=0)
    )
    node.latest_panorama_candidates = [
        {
            "id": 3,
            "forward_m": 1.0,
            "left_m": 0.0,
            "radius_m": 1.0,
            "local_z_m": -0.45,
            "panorama_frame_stamp_ns": 100_000_000_000,
        }
    ]
    node.panorama_candidate_revision = ("stationary", 1)
    node.panorama_overlay_last_frame_stamp_ns = None
    node.panorama_overlay_last_candidate_revision = None
    node.panorama_overlay_last_target_revision = None
    node.panorama_overlay_last_selected_key = None
    node.panorama_overlay_last_road_revision = None
    node.selected_panorama_target = None
    node.panorama_road_segmenter = None
    node.detected_target_boxes_for_panorama = lambda *args, **kwargs: []
    published = []
    node.panorama_candidate_overlay_pub = SimpleNamespace(
        publish=published.append
    )

    assert node.publish_panorama_candidate_overlay() is True

    image = np.frombuffer(
        published[0].data,
        dtype=np.uint8,
    ).reshape(published[0].height, published[0].width, 3)
    cyan = (
        (image[:, :, 0] == 255)
        & (image[:, :, 1] == 225)
        & (image[:, :, 2] == 30)
    )
    assert int(cyan.sum()) > 0


class FakeSegmenter:
    input_size = 64

    def __init__(self):
        self.calls = []
        self.first_started = threading.Event()
        self.release_first = threading.Event()

    def predict(self, image):
        marker = int(image[0, 0, 0])
        self.calls.append(marker)
        if len(self.calls) == 1:
            self.first_started.set()
            if not self.release_first.wait(timeout=2.0):
                raise RuntimeError("test worker was not released")
        return np.full(
            image.shape[:2],
            marker > 0,
            dtype=bool,
        )


def test_async_segmenter_keeps_only_the_newest_waiting_frame():
    segmenter = FakeSegmenter()
    worker = LatestPanoramaRoadSegmenter(
        segmenter,
        minimum_interval_s=0.0,
    )
    worker.start()
    try:
        first = np.ones((24, 48, 3), dtype=np.uint8)
        worker.submit(first, 100)
        assert segmenter.first_started.wait(timeout=2.0)

        for marker, stamp in ((2, 200), (3, 300), (4, 400)):
            frame = np.full(
                (24, 48, 3),
                marker,
                dtype=np.uint8,
            )
            worker.submit(frame, stamp)

        segmenter.release_first.set()
        deadline = time.monotonic() + 2.0
        result = None
        while time.monotonic() < deadline:
            result = worker.latest_result(
                max_age_s=10.0,
                frame_stamp_ns=400,
            )
            if result is not None and result.sequence == 4:
                break
            time.sleep(0.01)

        assert result is not None
        assert result.sequence == 4
        assert result.source_stamp_ns == 400
        assert np.all(result.mask)
        assert segmenter.calls == [1, 4]
    finally:
        worker.stop()


def test_road_mask_becomes_unavailable_when_stale_or_from_a_newer_frame():
    segmenter = FakeSegmenter()
    segmenter.release_first.set()
    worker = LatestPanoramaRoadSegmenter(
        segmenter,
        minimum_interval_s=0.0,
    )
    worker.start()
    try:
        image = np.ones((24, 48, 3), dtype=np.uint8)
        worker.submit(image, 500)
        deadline = time.monotonic() + 2.0
        result = None
        while time.monotonic() < deadline:
            result = worker.latest_result(
                max_age_s=10.0,
                frame_stamp_ns=500,
            )
            if result is not None:
                break
            time.sleep(0.01)

        assert result is not None
        assert (
            worker.latest_result(
                max_age_s=0.01,
                frame_stamp_ns=500,
                now=result.source_monotonic + 0.02,
            )
            is None
        )
        assert (
            worker.latest_result(
                max_age_s=10.0,
                frame_stamp_ns=499,
            )
            is None
        )
    finally:
        worker.stop()


class FailingSegmenter:
    input_size = 64

    def predict(self, _image):
        raise FileNotFoundError("model unavailable")


def test_async_segmenter_reports_failure_and_remains_alive():
    statuses = []
    worker = LatestPanoramaRoadSegmenter(
        FailingSegmenter(),
        minimum_interval_s=0.0,
        status_callback=lambda message, error=False: statuses.append(
            (message, error)
        ),
    )
    worker.start()
    try:
        worker.submit(
            np.zeros((24, 48, 3), dtype=np.uint8),
            100,
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not worker.last_error:
            time.sleep(0.01)

        assert worker.last_error == "model unavailable"
        assert worker._thread is not None
        assert worker._thread.is_alive()
        assert statuses
        assert statuses[0][1] is True
    finally:
        worker.stop()
