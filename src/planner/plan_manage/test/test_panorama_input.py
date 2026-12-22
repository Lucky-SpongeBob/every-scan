from pathlib import Path
import io
import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from builtin_interfaces.msg import Time
from std_msgs.msg import Header


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WORKSPACE = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(WORKSPACE / "tools"))

from panorama_camera_relay import (  # noqa: E402
    CODEC_JPEG,
    CODEC_RAW_RGBA,
    HEADER_V2,
    LEGACY_VERSION,
    MAGIC,
    PanoramaCameraRelay,
    PREFIX,
    TIMING_FIELDS,
    TimedPanoramaClient,
    VERSION,
    panorama_endpoints,
    panorama_source_age_s,
)
from vlm_pixel_shadow import (  # noqa: E402
    VlmPixelShadow,
    apply_transform_to_xyz,
    annotate_hsgm_candidate_prefixes,
    annotate_panorama_for_vlm,
    append_odometry_trajectory,
    append_spatial_goal,
    filter_agent_candidates_with_spatial_memory,
    filter_fused_candidates_with_global_bev,
    format_spatial_memory_prompt,
    fused_candidates_to_world,
    global_bev_local_sampling_mask,
    merge_hsgm_fallback_candidates,
    merge_panorama_ground_fallback_candidates,
    odometry_motion_active,
    parse_agent_candidate_choice,
    parse_instruction_decomposition,
)
from vlm_common import query_json  # noqa: E402


class MemorySocket:
    def __init__(self, payload):
        self.payload = payload
        self.offset = 0

    def recv(self, size):
        end = min(len(self.payload), self.offset + size)
        chunk = self.payload[self.offset : end]
        self.offset = end
        return chunk

    def close(self):
        pass


def test_odometry_motion_gate_ignores_stationary_drift_with_hysteresis():
    # The live stationary robot exhibits about 3--4 cm/s localization drift.
    # It must not disable the fused-candidate temporal stabilizer.
    assert not odometry_motion_active(
        distance_m=0.042,
        yaw_change_rad=0.02,
        span_s=1.0,
    )
    assert not odometry_motion_active(
        distance_m=0.035,
        yaw_change_rad=0.02,
        span_s=1.0,
        currently_moving=True,
    )
    # A real navigation command still enters and leaves the moving state.
    assert odometry_motion_active(
        distance_m=0.18,
        yaw_change_rad=0.02,
        span_s=1.0,
    )
    assert odometry_motion_active(
        distance_m=0.07,
        yaw_change_rad=0.02,
        span_s=1.0,
        currently_moving=True,
    )


def test_cloud_frame_transform_preserves_scale():
    transform = SimpleNamespace(
        rotation=SimpleNamespace(
            x=0.0,
            y=0.0,
            z=np.sqrt(0.5),
            w=np.sqrt(0.5),
        ),
        translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )

    transformed = apply_transform_to_xyz(
        [[1.0, 0.0, 0.3], [1.0, 1.0, 0.3]],
        transform,
    )

    assert np.allclose(
        transformed,
        [[0.0, 1.0, 0.3], [-1.0, 1.0, 0.3]],
    )


def test_panorama_client_decodes_v2_jpeg_frame():
    source = np.zeros((24, 48, 3), dtype=np.uint8)
    source[:, :, 1] = 170
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    payload = encoded.tobytes()
    header = HEADER_V2.pack(
        MAGIC,
        VERSION,
        CODEC_JPEG,
        48,
        24,
        123,
        1_700_000_000_123_456_789,
        1_700_000_000_100_000_000,
        8,
        2_000_000,
        1_000_000,
        len(payload),
        0,
    )
    client = TimedPanoramaClient("127.0.0.1", 9997, 0.1)
    client.socket = MemorySocket(header + payload)

    image, timing = client.read()

    assert image.shape == (24, 48, 3)
    assert timing["codec"] == "jpeg"
    assert timing["width"] == 48
    assert timing["height"] == 24
    assert timing["host_ns"] == 1_700_000_000_123_456_789
    assert timing["payload_size"] == len(payload)


def test_panorama_client_decodes_legacy_rgba_frame():
    bgr = np.zeros((5, 7, 3), dtype=np.uint8)
    bgr[:, :, 0] = 20
    bgr[:, :, 1] = 120
    bgr[:, :, 2] = 220
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    timing_fields = (
        7,
        5,
        321,
        1_700_000_000_000_000_000,
        1_699_999_999_000_000_000,
        9,
        3_000_000,
        2_000_000,
    )
    frame = (
        PREFIX.pack(MAGIC, LEGACY_VERSION, CODEC_RAW_RGBA)
        + TIMING_FIELDS.pack(*timing_fields)
        + rgba.tobytes()
    )
    client = TimedPanoramaClient("127.0.0.1", 9997, 0.1)
    client.socket = MemorySocket(frame)

    image, timing = client.read()

    assert np.array_equal(image, bgr)
    assert timing["codec"] == "rgba"
    assert timing["payload_size"] == 7 * 5 * 4


def test_panorama_annotation_preserves_shape_and_adds_direction_guides():
    image = np.zeros((90, 360, 3), dtype=np.uint8)
    stamp = SimpleNamespace(sec=1_700_000_000, nanosec=0)

    annotated = annotate_panorama_for_vlm(image, stamp, 0.25)

    assert annotated.shape == image.shape
    assert not np.array_equal(annotated, image)
    assert np.count_nonzero(annotated[:20]) > 0
    assert np.count_nonzero(annotated[:, 89]) > 0
    assert np.count_nonzero(annotated[:, 179]) > 0
    assert np.count_nonzero(annotated[:, 269]) > 0


def test_panorama_source_age_rejects_missing_and_stale_timestamps():
    now = 1_700_000_100.0
    fresh = {"host_ns": 1_700_000_099_500_000_000}
    stale = {"host_ns": 1_699_999_000_000_000_000}

    assert panorama_source_age_s(fresh, now=now) == 0.5
    assert panorama_source_age_s(stale, now=now) > 1000.0
    assert panorama_source_age_s({}, now=now) == float("inf")
    assert panorama_source_age_s(
        {"host_ns": 0},
        now=now,
    ) == float("inf")


def test_panorama_endpoints_deduplicate_primary_and_fallback():
    assert panorama_endpoints(
        "10.126.56.7",
        9997,
        "127.0.0.1",
        19997,
    ) == [
        ("10.126.56.7", 9997),
        ("127.0.0.1", 19997),
    ]
    assert panorama_endpoints(
        "127.0.0.1",
        19997,
        "127.0.0.1",
        19997,
    ) == [("127.0.0.1", 19997)]
    assert panorama_endpoints(
        "10.126.56.7",
        9997,
        "",
        0,
    ) == [("10.126.56.7", 9997)]


def test_panorama_relay_publishes_pending_frame_on_ros_timer():
    relay = PanoramaCameraRelay.__new__(PanoramaCameraRelay)
    relay.frame_lock = threading.Lock()
    relay.compressed_passthrough = False
    relay.published_frames = 0
    relay.last_publish_log_at = time.monotonic()
    image = np.zeros((12, 24, 3), dtype=np.uint8)
    timing = {"host_ns": 1_700_000_000_000_000_000}
    relay.pending_frame = (image, timing)
    published = []
    relay.publish_frame = lambda frame, metadata: published.append(
        (frame, metadata)
    )

    relay._publish_pending()
    relay._publish_pending()

    assert published == [(image, timing)]
    assert relay.pending_frame is None


def test_vlm_appends_fresh_panorama_as_third_image():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_max_age=3.0,
        panorama_vlm_image_width=256,
        vlm_jpeg_quality=70,
    )
    node.latest_panorama_image = np.zeros((60, 120, 3), dtype=np.uint8)
    node.latest_panorama_header = SimpleNamespace(
        stamp=SimpleNamespace(sec=100, nanosec=0)
    )
    query_images = [
        {"label": "IMAGE 1 CURRENT_FRONT", "jpeg": b"front"},
        {"label": "IMAGE 2 BEV", "jpeg": b"bev"},
    ]

    rule, candidates = node.append_vlm_panorama(
        query_images,
        SimpleNamespace(sec=101, nanosec=0),
    )

    assert len(query_images) == 3
    assert query_images[2]["label"].startswith("IMAGE 3 PANORAMA")
    assert "25%=left" in query_images[2]["label"]
    assert "360" in rule
    assert "不能替代 CURRENT_FRONT" in rule
    assert candidates == []


def test_vlm_marks_walkable_candidates_on_panorama():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_max_age=3.0,
        panorama_vlm_image_width=256,
        vlm_jpeg_quality=70,
    )
    node.latest_panorama_image = np.zeros((60, 120, 3), dtype=np.uint8)
    node.latest_panorama_header = SimpleNamespace(
        stamp=SimpleNamespace(sec=100, nanosec=0)
    )
    query_images = [
        {"label": "IMAGE 1 CURRENT_FRONT", "jpeg": b"front"},
        {"label": "IMAGE 2 BEV", "jpeg": b"bev"},
    ]

    rule, candidates = node.append_vlm_panorama(
        query_images,
        SimpleNamespace(sec=101, nanosec=0),
        [
            {
                "bev_x": 0.5,
                "bev_y": 0.2,
                "forward_m": 3.0,
                "left_m": 0.0,
                "radius_m": 3.0,
                "clearance_m": 0.5,
                "bearing_deg": 0.0,
            }
        ],
    )

    assert len(candidates) == 1
    assert candidates[0]["id"] == 1
    assert "青色" in rule
    assert "candidate_id" in rule
    assert "cyan numbered circles" in query_images[2]["label"]


def test_live_panorama_overlay_publishes_cached_candidates_without_query():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_candidate_overlay_width=256,
        panorama_camera_height_m=0.45,
        panorama_horizon_fraction=0.5,
        panorama_forward_offset_deg=0.0,
    )
    source = np.zeros((160, 320, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = Header(
        frame_id="go2_panorama_optical_frame",
        stamp=Time(sec=100, nanosec=0),
    )
    node.latest_panorama_candidates = [
        {
            "forward_m": 3.0,
            "left_m": 0.0,
            "radius_m": 3.0,
            "clearance_m": 0.5,
            "bearing_deg": 0.0,
        }
    ]
    node.panorama_candidate_revision = ("test", 1)
    node.panorama_overlay_last_frame_stamp_ns = None
    node.panorama_overlay_last_candidate_revision = None
    published = []
    node.panorama_candidate_overlay_pub = SimpleNamespace(
        publish=published.append
    )

    assert node.publish_panorama_candidate_overlay() is True
    assert node.publish_panorama_candidate_overlay() is False

    assert len(published) == 1
    assert published[0].width == 256
    assert published[0].height == 128
    assert published[0].data


def test_live_overlay_marks_selected_fused_candidate_in_panorama():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_candidate_overlay_width=480,
        panorama_camera_height_m=0.45,
        panorama_horizon_fraction=0.5,
        panorama_forward_offset_deg=0.0,
    )
    source = np.zeros((160, 320, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = Header(
        frame_id="go2_panorama_optical_frame",
        stamp=Time(sec=100, nanosec=0),
    )
    node.latest_panorama_candidates = [
        {
            "id": 3,
            "forward_m": 3.0,
            "left_m": 0.0,
            "radius_m": 3.0,
            "panorama_frame_stamp_ns": 100_000_000_000,
        }
    ]
    node.panorama_candidate_revision = ("test", 1)
    node.panorama_overlay_last_frame_stamp_ns = None
    node.panorama_overlay_last_candidate_revision = None
    node.selected_panorama_target = None
    published = []
    node.panorama_candidate_overlay_pub = SimpleNamespace(
        publish=published.append
    )

    assert node.publish_panorama_candidate_overlay() is True
    node.selected_panorama_target = {
        "candidate_id": 7,
        "forward_m": 3.0,
        "left_m": 1.0,
        "panorama_frame_stamp_ns": 99_000_000_000,
        "target_xyz": None,
    }

    # Selection creates a new visual revision even when the panorama frame
    # itself has not changed.
    assert node.publish_panorama_candidate_overlay() is True
    assert len(published) == 2
    before = np.frombuffer(published[0].data, dtype=np.uint8).reshape(
        published[0].height,
        published[0].width,
        3,
    )
    after = np.frombuffer(published[1].data, dtype=np.uint8).reshape(
        published[1].height,
        published[1].width,
        3,
    )
    selected_bgr = np.asarray([0, 140, 255], dtype=np.uint8)
    assert not np.any(np.all(before == selected_bgr, axis=2))
    assert np.any(np.all(after == selected_bgr, axis=2))


def test_fusion_candidates_are_cleared_instead_of_reusing_stale_cache():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace()
    header = Header(stamp=Time(sec=100, nanosec=0))
    node.latest_panorama_candidates = []
    node.panorama_candidate_source = ""
    node.panorama_candidate_revision = None
    node.latest_fused_local_bev_image = None
    node.latest_fused_local_bev_header = None
    node.latest_fused_local_bev_meta = None
    node.fused_local_bev_revision = None
    calls = []

    node.snapshot_live_fusion_sources = lambda: {
        "ready": len(calls) == 0,
        "missing_sources": [] if len(calls) == 0 else ["lidar_stale"],
        "panorama_header": header,
        "source_key": ("test", len(calls)),
        "source_stamps": {"panorama": 100_000_000_000},
        "ages_s": {"panorama": 0.0},
    }

    def fake_build(snapshot):
        calls.append(snapshot)
        candidates = [] if not snapshot["ready"] else [{"id": 1}]
        result = {
            "ready": snapshot["ready"],
            "image": np.zeros((32, 32, 3), dtype=np.uint8),
            "missing_sources": list(snapshot["missing_sources"]),
            "resolution_m": 0.03,
        }
        return (
            result,
            candidates,
            "current fusion" if snapshot["ready"] else "fusion unavailable",
            ("revision", len(calls)),
            {"ready": snapshot["ready"]},
        )

    node.build_fusion_outputs_from_snapshot = fake_build

    first, first_source = node.refresh_panorama_candidates()
    second, second_source = node.refresh_panorama_candidates()

    assert first[0]["id"] == 1
    assert second == []
    assert first_source == "current fusion"
    assert "unavailable" in second_source
    assert len(calls) == 2
    assert node.latest_panorama_candidates == []


def test_fused_selection_keeps_bev_candidates_and_panorama_from_one_snapshot():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    header = Header(stamp=Time(sec=100, nanosec=0))
    panorama = np.full((24, 48, 3), 80, dtype=np.uint8)
    fused = np.full((32, 32, 3), 120, dtype=np.uint8)
    node.latest_panorama_candidates = []
    node.panorama_candidate_source = ""
    node.panorama_candidate_revision = None
    node.latest_fused_local_bev_image = None
    node.latest_fused_local_bev_header = None
    node.latest_fused_local_bev_meta = None
    node.fused_local_bev_revision = None
    node.snapshot_live_fusion_sources = lambda: {
        "ready": True,
        "missing_sources": [],
        "panorama_image": panorama,
        "panorama_header": header,
        "source_key": ("same-snapshot",),
        "source_stamps": {"panorama": 100_000_000_000},
        "ages_s": {"panorama": 0.05},
    }
    node.build_fusion_outputs_from_snapshot = lambda snapshot: (
        {
            "ready": True,
            "image": fused,
            "missing_sources": [],
        },
        [
            {
                "id": 9,
                "forward_m": 2.5,
                "left_m": 0.5,
                "panorama_frame_stamp_ns": 100_000_000_000,
            }
        ],
        "current fusion",
        ("revision", 1),
        {"ready": True},
    )

    selection = node.snapshot_live_fused_selection()

    assert selection["ready"] is True
    assert selection["candidates"][0]["id"] == 9
    assert selection["panorama_snapshot"]["header"] is header
    assert np.array_equal(
        selection["panorama_snapshot"]["image"],
        panorama,
    )
    assert selection["panorama_snapshot"]["age_s"] == 0.05


def test_fused_query_selects_bev_id_and_locks_panorama_highlight():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        vlm_image_width=128,
        vlm_jpeg_quality=80,
        bev_image_width=64,
        query_image_path="/tmp/vlm_fused_query_test.jpg",
        distance_frame="body",
    )
    node.selection_mode = "fused"
    node.navigation_instruction = ""
    node.mission_start_pose = None
    node.instruction_tasks = []
    node.subtask_index = -1
    node.last_subtask_result = ""
    node.latest_odom = None
    node.bev_display_target = None
    node.hsgm_display_target = None
    node.selected_panorama_target = None
    node.panorama_overlay_wake_event = threading.Event()
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    node.snapshot_vlm_bev = lambda: {
        "image": None,
        "header": None,
        "meta": None,
        "candidates": [],
        "semantic_objects": [],
        "local_semantic_objects": [],
        "using_hsgm": False,
    }
    node.semantic_prompt_block = lambda objects: ""
    header = Header(stamp=Time(sec=100, nanosec=0))
    candidate = {
        "id": 4,
        "forward_m": 2.5,
        "left_m": 0.5,
        "radius_m": 2.55,
        "bearing_deg": 11.3,
        "fused_bev_pixel": [100, 80],
        "fused_bev_x": 0.3135,
        "fused_bev_y": 0.2508,
        "panorama_pixel": [220, 80],
        "panorama_x": 0.46,
        "panorama_y": 0.45,
        "panorama_frame_stamp_ns": 100_000_000_000,
        "fusion_source_stamps_ns": {"panorama": 100_000_000_000},
        "panorama_visual_support": 0.7,
    }
    panorama_snapshot = {
        "image": np.zeros((48, 96, 3), dtype=np.uint8),
        "header": header,
        "age_s": 0.02,
    }
    fused_selection = {
        "ready": True,
        "image": np.zeros((64, 64, 3), dtype=np.uint8),
        "header": header,
        "candidates": [candidate],
        "source": "test fusion",
        "missing_sources": [],
        "panorama_snapshot": panorama_snapshot,
    }
    node.snapshot_live_fused_selection = lambda: fused_selection
    captured = {}

    def fake_append(
        images,
        reference_stamp,
        candidates=None,
        **kwargs
    ):
        captured["candidates"] = candidates
        captured["kwargs"] = kwargs
        images.append(
            {
                "label": "IMAGE 3 PANORAMA",
                "jpeg": b"panorama",
            }
        )
        return "补充全景图", candidates

    node.append_vlm_panorama = fake_append
    node.panorama_target_to_world = lambda forward, left, stamp: (
        np.asarray([3.0, 1.0, 0.0]),
        {
            "robot_origin": [0.5, 0.5, 0.0],
            "target_distance_m": 2.55,
            "tf_latest": False,
        },
    )
    decision = {
        "walkable": True,
        "candidate_id": 4,
        "action": "none",
        "backup_required": False,
        "mission_complete": False,
        "confidence": 0.9,
        "reason": "沿当前通道前进",
    }

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=decision,
    ) as query_mock, patch.object(cv2, "imwrite", return_value=True):
        result = node.query(
            np.zeros((64, 128, 3), dtype=np.uint8),
            header,
            SimpleNamespace(),
        )

    assert query_mock.call_count == 1
    assert captured["candidates"][0]["id"] == 4
    assert captured["kwargs"]["panorama_snapshot"] is panorama_snapshot
    assert captured["kwargs"]["selection_view"] is False
    assert "IMAGE 2 融合局部 BEV 作为唯一选点主视图" in query_mock.call_args[0][1]
    assert result["candidate_id"] == 4
    assert result["target_source"] == "fused_local_bev_waypoint"
    assert result["fused_bev_pixel"] == [100, 80]
    assert result["panorama_pixel"] == [220, 80]
    assert node.selected_panorama_target["candidate_id"] == 4
    assert node.selected_panorama_target["target_xyz"] == [3.0, 1.0, 0.0]


def test_agent_choice_parser_normalizes_source_and_prefixed_id():
    assert parse_agent_candidate_choice(
        {"route_source": "HSGM", "candidate_id": "H3"}
    ) == ("hsgm", 3)
    assert parse_agent_candidate_choice(
        {"map_source": "fused_local_bev", "candidate_id": "P#7"}
    ) == ("panorama", 7)
    assert parse_agent_candidate_choice(
        {"route_source": "panorama", "candidate_id": 4}
    ) == ("panorama", 4)
    assert parse_agent_candidate_choice(
        {"route_source": "unknown", "candidate_id": "9"}
    ) == ("", 9)
    assert parse_agent_candidate_choice(
        {"route_source": "hsgm", "candidate_id": "P3"}
    ) == ("", 3)


def test_hsgm_agent_copy_labels_candidates_with_h_prefix():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    annotated = annotate_hsgm_candidate_prefixes(
        image,
        [{"id": 3, "canvas_u": 80, "canvas_v": 60}],
        prefix="H",
    )

    assert annotated.shape == image.shape
    assert np.count_nonzero(annotated[45:75, 65:95]) > 0


def test_agent_query_selects_either_hsgm_or_panorama_candidate():
    def run_query(route_source, first_decision=None):
        node = VlmPixelShadow.__new__(VlmPixelShadow)
        node.lock = threading.Lock()
        node.args = SimpleNamespace(
            vlm_image_width=128,
            vlm_jpeg_quality=80,
            hsgm_vlm_image_width=128,
            bev_image_width=64,
            bev_range_m=9.0,
            query_image_path="/tmp/vlm_agent_query_test.jpg",
            distance_frame="base",
            min_target_range=0.2,
            max_target_distance=5.5,
        )
        header = Header(stamp=Time(sec=100, nanosec=0))
        hsgm_candidate = {
            "id": 2,
            "canvas_u": 60,
            "canvas_v": 50,
            "bev_x": 0.5,
            "bev_y": 0.5,
            "world_x": 3.0,
            "world_y": 1.0,
            "world_z": 0.0,
            "forward_m": 2.5,
            "left_m": 0.5,
            "radius_m": 2.55,
        }
        panorama_candidate = {
            "id": 5,
            "forward_m": 2.5,
            "left_m": 0.5,
            "radius_m": 2.55,
            "bearing_deg": 11.3,
            "fused_bev_pixel": [100, 80],
            "fused_bev_x": 0.3135,
            "fused_bev_y": 0.2508,
            "panorama_pixel": [220, 80],
            "panorama_x": 0.46,
            "panorama_y": 0.45,
            "panorama_frame_stamp_ns": 100_000_000_000,
            "fusion_source_stamps_ns": {
                "panorama": 100_000_000_000
            },
            "panorama_visual_support": 0.7,
        }
        panorama_snapshot = {
            "image": np.zeros((48, 96, 3), dtype=np.uint8),
            "header": header,
            "age_s": 0.02,
        }
        node.selection_mode = "agent"
        node.navigation_instruction = "找到有编号的椅子并靠近"
        node.mission_start_pose = None
        node.instruction_tasks = []
        node.subtask_index = -1
        node.last_subtask_result = ""
        node.latest_odom = SimpleNamespace(
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(
                        x=0.5,
                        y=0.5,
                        z=0.0,
                    ),
                    orientation=SimpleNamespace(
                        x=0.0,
                        y=0.0,
                        z=0.0,
                        w=1.0,
                    ),
                )
            )
        )
        node.bev_display_target = None
        node.hsgm_display_target = None
        node.selected_panorama_target = None
        node.panorama_overlay_wake_event = threading.Event()
        node.get_logger = lambda: SimpleNamespace(
            info=lambda *_: None,
            warning=lambda *_: None,
        )
        node.snapshot_vlm_bev = lambda: {
            "image": np.zeros((128, 128, 3), dtype=np.uint8),
            "header": header,
            "meta": {
                "size": 128,
                "map_rect": [0, 0, 100, 100],
                "robot_x": 0.5,
                "robot_y": 0.5,
                "robot_z": 0.0,
            },
            "candidates": [hsgm_candidate],
            "semantic_objects": [],
            "local_semantic_objects": [],
            "using_hsgm": True,
        }
        node.snapshot_live_fused_selection = lambda: {
            "ready": True,
                "panorama_ready": True,
            "candidates": [panorama_candidate],
            "panorama_snapshot": panorama_snapshot,
            "missing_sources": [],
        }
        captured = {}

        def fake_append(
            images,
            reference_stamp,
            candidates=None,
            **kwargs
        ):
            captured["append_candidates"] = candidates
            captured["append_kwargs"] = kwargs
            images.append(
                {
                    "label": "IMAGE 3 PANORAMA P candidates",
                    "jpeg": b"panorama",
                }
            )
            return "P 候选说明", candidates

        node.append_vlm_panorama = fake_append
        node.hsgm_semantic_prompt_block = lambda objects: ""
        node.semantic_prompt_block = lambda objects: ""
        node.ground_plane = lambda: (
            np.asarray([0.0, 0.0, 1.0]),
            0.0,
            {},
        )
        node.panorama_target_to_world = lambda forward, left, stamp: (
            np.asarray([3.0, 1.0, 0.0]),
            {
                "robot_origin": [0.5, 0.5, 0.0],
                "target_distance_m": 2.55,
                "tf_latest": False,
            },
        )
        candidate_id = 2 if route_source == "hsgm" else 5
        decision = {
            "walkable": True,
            "route_source": route_source,
            "candidate_id": candidate_id,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.9,
            "reason": "选择最符合指令的安全道路点",
        }
        query_kwargs = (
            {"side_effect": [first_decision, decision]}
            if first_decision is not None
            else {"return_value": decision}
        )
        with patch(
            "vlm_pixel_shadow.query_json",
            **query_kwargs
        ) as query_mock, patch.object(
            cv2,
            "imwrite",
            return_value=True,
        ):
            result = node.query(
                np.zeros((64, 128, 3), dtype=np.uint8),
                header,
                SimpleNamespace(),
            )
        prompt = query_mock.call_args[0][1]
        assert "不存在预设的来源优先级" in prompt
        assert "route_source" in prompt
        assert captured["append_kwargs"]["candidate_label_prefix"] == "P"
        return node, result, query_mock.call_count

    hsgm_node, hsgm_result, calls = run_query("hsgm")
    assert hsgm_result["route_source"] == "hsgm"
    assert calls == 1
    assert hsgm_result["selected_map_source"] == "hsgm"
    assert hsgm_result["target_source"] == "hsgm_waypoint"
    assert hsgm_node.hsgm_display_target == (3.0, 1.0)
    assert hsgm_node.selected_panorama_target is None

    panorama_node, panorama_result, calls = run_query("panorama")
    assert panorama_result["route_source"] == "panorama"
    assert panorama_result["selected_map_source"] == "panorama"
    assert (
        panorama_result["target_source"]
        == "agent_panorama_waypoint"
    )
    assert panorama_node.hsgm_display_target is None
    assert (
        panorama_node.selected_panorama_target["candidate_id"]
        == 5
    )

    _, corrected_result, calls = run_query(
        "hsgm",
        first_decision={
            "walkable": True,
            "route_source": "hsgm",
            "candidate_id": 99,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.4,
            "reason": "错误编号",
        },
    )
    assert calls == 2
    assert corrected_result["candidate_id"] == 2
    assert corrected_result["selected_map_source"] == "hsgm"


def test_freshness_rejects_old_sources_before_fusion():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_source_max_age=0.5,
        frame_id="world",
    )
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=102, nanosec=0)
        )
    )
    source = np.zeros((24, 48, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    old_header = Header(stamp=Time(sec=101, nanosec=0))
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = old_header
    node.latest_panorama_image = None
    node.latest_panorama_header = None
    node.latest_bev_image = source
    node.latest_bev_header = old_header
    node.latest_cloud = SimpleNamespace(header=old_header)
    node.latest_cloud_header = old_header
    node.latest_odom = SimpleNamespace(header=old_header)

    snapshot = node.snapshot_live_fusion_sources()

    assert snapshot["ready"] is False
    assert snapshot["panorama_image"] is None
    assert "panorama_stale" in snapshot["missing_sources"]
    assert "lidar_stale" in snapshot["missing_sources"]


def test_vlm_snapshot_decodes_fresh_compressed_panorama():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(panorama_max_age=3.0)
    source = np.zeros((60, 120, 3), dtype=np.uint8)
    source[:, :, 1] = 180
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    node.latest_panorama_image = None
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = SimpleNamespace(
        stamp=SimpleNamespace(sec=100, nanosec=0)
    )

    snapshot = node.snapshot_vlm_panorama(
        SimpleNamespace(sec=100, nanosec=500_000_000)
    )

    assert snapshot is not None
    assert snapshot["image"].shape == source.shape
    assert abs(snapshot["age_s"] - 0.5) < 1e-6


def test_vlm_omits_stale_panorama():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_max_age=3.0,
        panorama_vlm_image_width=256,
        vlm_jpeg_quality=70,
    )
    node.latest_panorama_image = np.zeros((60, 120, 3), dtype=np.uint8)
    node.latest_panorama_header = SimpleNamespace(
        stamp=SimpleNamespace(sec=90, nanosec=0)
    )
    query_images = [
        {"label": "IMAGE 1 CURRENT_FRONT", "jpeg": b"front"},
        {"label": "IMAGE 2 BEV", "jpeg": b"bev"},
    ]

    rule, candidates = node.append_vlm_panorama(
        query_images,
        SimpleNamespace(sec=101, nanosec=0),
    )

    assert rule == ""
    assert candidates == []
    assert len(query_images) == 2


def test_panorama_rgb_candidate_restores_world_goal_from_pose():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        distance_frame="base",
        min_target_range=0.1,
        max_target_distance=5.5,
    )
    transform = SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(
                x=10.0,
                y=-2.0,
                z=0.5,
            ),
            rotation=SimpleNamespace(
                x=0.0,
                y=0.0,
                z=0.0,
                w=1.0,
            ),
        )
    )
    node.lookup_transform = lambda source, stamp: (transform, False)
    node.ground_plane = lambda: (
        np.asarray([0.0, 0.0, 1.0]),
        -0.42,
        {"source": "test"},
    )

    target, debug = node.panorama_target_to_world(
        2.0,
        1.0,
        123_000_000_000,
    )

    assert np.allclose(target, [12.0, -1.0, 0.42])
    assert debug["target_distance_m"] == 2.236
    assert debug["panorama_forward_m"] == 2.0
    assert debug["panorama_left_m"] == 1.0


def test_single_target_instruction_skips_decomposition():
    result = parse_instruction_decomposition(
        {
            "decompose": False,
            "reason": "单一目标，不需要拆分",
            "subtasks": [],
        }
    )

    assert result["decompose"] is False
    assert result["subtasks"] == []
    assert result["reason"] == "单一目标，不需要拆分"


def test_multi_stage_instruction_is_decomposed_and_normalized():
    result = parse_instruction_decomposition(
        {
            "decompose": True,
            "reason": "包含门口和走廊两个阶段",
            "subtasks": [
                {
                    "task": "先走到白色大门",
                    "success": "大门进入近景且已停稳",
                },
                {
                    "task": "穿过门口后进入右侧走廊",
                    "success": "机器人位于右侧走廊内",
                },
            ],
        }
    )

    assert result["decompose"] is True
    assert [item["id"] for item in result["subtasks"]] == [1, 2]
    assert result["subtasks"][1]["task"] == "穿过门口后进入右侧走廊"


def test_decomposition_safely_falls_back_to_direct_execution():
    explicit_no = parse_instruction_decomposition(
        {
            "decompose": "false",
            "subtasks": [
                {"task": "不应被使用的拆分一"},
                {"task": "不应被使用的拆分二"},
            ],
        }
    )
    only_one = parse_instruction_decomposition(
        {
            "decompose": True,
            "subtasks": [
                {
                    "task": "找到白色的大门",
                    "success": "已到达大门附近",
                }
            ],
        }
    )

    assert explicit_no["decompose"] is False
    assert explicit_no["subtasks"] == []
    assert only_one["decompose"] is False
    assert only_one["subtasks"] == []


def test_fused_candidates_project_to_world_with_stable_ids():
    world = fused_candidates_to_world(
        [
            {
                "id": 5,
                "forward_m": 2.0,
                "left_m": 0.0,
                "sampling_sector": 4,
            },
            {
                "id": 9,
                "forward_m": 0.0,
                "left_m": 1.0,
                "sampling_sector": 8,
            },
        ],
        (8.0, 1.0, np.pi / 2.0),
    )

    assert [item["id"] for item in world] == [5, 9]
    assert np.allclose(
        [world[0]["world_x"], world[0]["world_y"]],
        [8.0, 3.0],
    )
    assert np.allclose(
        [world[1]["world_x"], world[1]["world_y"]],
        [7.0, 1.0],
    )
    assert all(
        item["candidate_source"] == "fused_local_bev"
        for item in world
    )


def _global_bev_with_obstacle():
    image = np.full((100, 100, 3), (24, 24, 26), dtype=np.uint8)
    image[20:80, 40:75] = (120, 170, 105)
    # world (0, 2): center=(50,50), view_range=20 m, 5 px/m.
    image[37:44, 47:54] = (48, 48, 92)
    meta = {
        "size": 100,
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 20.0,
    }
    return image, meta


def test_global_bev_sampling_mask_guides_local_candidates_around_obstacle():
    global_image, global_meta = _global_bev_with_obstacle()

    allowed = global_bev_local_sampling_mask(
        local_size=100,
        local_range_m=20.0,
        robot_pose=(0.0, 0.0, 0.0),
        global_image=global_image,
        global_meta=global_meta,
        obstacle_clearance_m=0.10,
    )

    assert allowed is not None
    # Local (u=40, v=50) is world (0, 2), which contains the global obstacle.
    assert not allowed[50, 40]
    # Local (u=60, v=60) is world (-2, -2), a valid unknown frontier.
    assert allowed[60, 60]


def test_global_bev_filter_rejects_obstacle_and_outside_candidates():
    global_image, global_meta = _global_bev_with_obstacle()
    candidates = [
        {"id": 1, "forward_m": 2.0, "left_m": 0.0},
        {"id": 2, "forward_m": 0.0, "left_m": 2.0},
        {"id": 3, "forward_m": -2.0, "left_m": -2.0},
        {"id": 4, "forward_m": 11.0, "left_m": 0.0},
    ]

    filtered, summary = filter_fused_candidates_with_global_bev(
        candidates,
        robot_pose=(0.0, 0.0, 0.0),
        global_image=global_image,
        global_meta=global_meta,
        obstacle_clearance_m=0.45,
    )

    assert [item["id"] for item in filtered] == [1, 3]
    assert all(
        item["geometric_global_bev_checked"] for item in filtered
    )
    assert summary["available"] is True
    assert summary["checked_count"] == 4
    assert summary["kept_count"] == 2
    assert summary["rejected_count"] == 2
    reasons = {
        item["id"]: item["reason"]
        for item in summary["rejected_candidates"]
    }
    assert reasons == {
        2: "geometric_global_bev_obstacle",
        4: "outside_geometric_global_bev",
    }


def test_global_bev_filter_keeps_unknown_frontier_and_fails_closed_without_map():
    global_image, global_meta = _global_bev_with_obstacle()
    candidates = [
        {"id": 7, "forward_m": -2.0, "left_m": -2.0},
    ]

    frontier, frontier_summary = filter_fused_candidates_with_global_bev(
        candidates,
        robot_pose=(0.0, 0.0, 0.0),
        global_image=global_image,
        global_meta=global_meta,
    )
    rejected, unavailable_summary = (
        filter_fused_candidates_with_global_bev(
            candidates,
            robot_pose=(0.0, 0.0, 0.0),
            global_image=None,
            global_meta=None,
        )
    )

    assert [item["id"] for item in frontier] == [7]
    assert frontier_summary["rejected_count"] == 0
    assert rejected == []
    assert unavailable_summary["available"] is False
    assert unavailable_summary["kept_count"] == 0
    assert unavailable_summary["rejected_count"] == 1
    assert (
        unavailable_summary["reason"]
        == "geometric_global_bev_unavailable"
    )


def test_global_bev_snapshot_rejects_stale_or_mismatched_metadata():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(fused_global_map_max_age=3.0)
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    header = Header(stamp=Time(sec=100, nanosec=0))
    node.latest_global_bev_image = image
    node.latest_global_bev_header = header
    node.latest_global_bev_meta = {
        "stamp": 100.0,
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
    }

    def set_clock(seconds):
        node.get_clock = lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(
                to_msg=lambda: Time(
                    sec=int(seconds),
                    nanosec=int(round((seconds % 1.0) * 1e9)),
                )
            )
        )

    set_clock(102.5)
    current_image, current_meta = node.snapshot_global_bev_geometry()
    assert np.array_equal(current_image, image)
    assert current_meta["stamp"] == 100.0

    set_clock(104.0)
    assert node.snapshot_global_bev_geometry() == (None, None)

    set_clock(102.5)
    node.latest_global_bev_meta = {
        "stamp": 102.0,
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
    }
    assert node.snapshot_global_bev_geometry() == (None, None)


def test_global_bev_snapshot_uses_last_synced_pair_during_async_update():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(fused_global_map_max_age=3.0)
    synced_image = np.full((10, 10, 3), 11, dtype=np.uint8)
    current_image = np.full((10, 10, 3), 22, dtype=np.uint8)
    synced_header = Header(stamp=Time(sec=100, nanosec=0))
    node.synced_global_bev_image = synced_image
    node.synced_global_bev_header = synced_header
    node.synced_global_bev_meta = {
        "stamp": 100.0,
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
    }
    # The image callback can run before the matching metadata callback.
    node.latest_global_bev_image = current_image
    node.latest_global_bev_header = Header(
        stamp=Time(sec=102, nanosec=0)
    )
    node.latest_global_bev_meta = dict(
        node.synced_global_bev_meta
    )
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=102, nanosec=500000000)
        )
    )

    image, meta = node.snapshot_global_bev_geometry()

    assert np.array_equal(image, synced_image)
    assert meta["stamp"] == 100.0


def test_hsgm_fallback_fills_missing_sector_and_rejects_local_obstacle():
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
        "safety_obstacle_mask": np.zeros((100, 100), dtype=bool),
    }
    # world (2, -2), robot at origin yaw 0 -> pixel (60, 40).
    result["safety_obstacle_mask"][40, 60] = True
    primary = [
        {
            "id": 7,
            "forward_m": 2.0,
            "left_m": 0.0,
            "radius_m": 2.0,
            "bearing_deg": 0.0,
            "sampling_sector": 6,
        }
    ]
    hsgm_candidates = [
        {
            "id": 1,
            "world_x": 2.0,
            "world_y": 0.2,
            "clearance_m": 0.8,
        },
        {
            "id": 2,
            "world_x": 0.0,
            "world_y": -2.0,
            "clearance_m": 0.6,
        },
        {
            "id": 3,
            "world_x": 2.0,
            "world_y": -2.0,
            "clearance_m": 0.7,
        },
    ]

    merged, summary = merge_hsgm_fallback_candidates(
        primary,
        hsgm_candidates,
        robot_pose=(0.0, 0.0, 0.0),
        result=result,
        min_range_m=1.2,
        preferred_max_range_m=3.0,
        fallback_max_range_m=4.5,
        min_spacing_m=0.8,
        max_candidates=12,
    )

    assert [item["id"] for item in merged] == [4, 7]
    assert merged[0]["candidate_source"] == "hsgm_global_bev_fallback"
    assert merged[0]["global_fallback"] is True
    assert merged[0]["forward_m"] == 0.0
    assert merged[0]["left_m"] == -2.0
    assert summary["preferred_added"] == 1
    assert summary["rejected_local_obstacle"] == 1
    assert summary["emergency_added"] == 0


def test_hsgm_fallback_uses_far_emergency_only_when_no_near_candidate():
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
        "safety_obstacle_mask": np.zeros((100, 100), dtype=bool),
    }
    hsgm_candidates = [
        {
            "id": 1,
            "world_x": 3.8,
            "world_y": 0.0,
            "clearance_m": 1.0,
        }
    ]

    merged, summary = merge_hsgm_fallback_candidates(
        [],
        hsgm_candidates,
        robot_pose=(0.0, 0.0, 0.0),
        result=result,
        min_range_m=1.2,
        preferred_max_range_m=3.0,
        fallback_max_range_m=4.5,
        min_spacing_m=0.8,
        max_candidates=12,
    )

    assert len(merged) == 1
    assert merged[0]["radius_m"] == 3.8
    assert merged[0]["distance_fallback"] is True
    assert summary["emergency_added"] == 1
    assert summary["preferred_added"] == 0


def test_panorama_ground_fallback_supplies_candidates_only_when_empty():
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
        "safety_obstacle_mask": np.zeros((100, 100), dtype=bool),
    }
    panorama_candidates = [
        {
            "forward_m": 2.0,
            "left_m": 0.0,
            "radius_m": 2.0,
            "bearing_deg": 0.0,
            "visual_ground_support": 0.85,
        },
        {
            "forward_m": 0.0,
            "left_m": 2.0,
            "radius_m": 2.0,
            "bearing_deg": 90.0,
            "visual_ground_support": 0.8,
        },
    ]

    fallback, summary = (
        merge_panorama_ground_fallback_candidates(
            [],
            panorama_candidates,
            result,
            min_spacing_m=0.8,
            max_candidates=12,
        )
    )
    primary = [{"forward_m": 2.0, "left_m": 0.0, "bearing_deg": 0.0}]
    untouched, untouched_summary = (
        merge_panorama_ground_fallback_candidates(
            primary,
            panorama_candidates,
            result,
            min_spacing_m=0.8,
            max_candidates=12,
        )
    )

    assert len(fallback) == 2
    assert all(
        item["candidate_source"] == "panorama_ground_fallback"
        and item["panorama_ground_fallback"] is True
        for item in fallback
    )
    assert summary["added"] == 2
    assert untouched == primary
    assert untouched_summary["reason"] == "primary_candidates_available"


def test_fused_candidate_defaults_are_short_and_clear():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        panorama_candidate_min_range_m=1.2,
        panorama_candidate_max_range_m=4.5,
    )

    options = node._fused_local_bev_options()

    assert options["max_range_m"] == 2.95
    assert options["required_clearance_m"] == 0.18
    assert options["retained_clearance_m"] == 0.18


def test_fused_fusion_pipeline_applies_global_bev_obstacle_gate():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.fusion_cache_lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_local_bev_size=100,
        bev_range_m=20.0,
        panorama_candidate_min_range_m=1.2,
        panorama_candidate_max_range_m=4.5,
        fused_candidate_max_range_m=3.0,
        fused_candidate_clearance_m=0.45,
        fused_candidate_hold_seconds=0.0,
    )
    node.previous_fused_candidates = []
    node.current_panorama_evidence_cache = None
    node.motion_ready = False
    node.is_moving = False
    node.fused_candidate_stabilizer = None
    node.snapshot_hsgm_fallback_candidates = lambda: (
        [
            {
                "id": 3,
                "world_x": 0.0,
                "world_y": -2.0,
                "clearance_m": 0.7,
            }
        ],
        {
            "available": True,
            "age_s": 0.1,
            "reason": "ok",
        },
    )
    global_image, global_meta = _global_bev_with_obstacle()
    node.snapshot_global_bev_geometry = lambda: (
        global_image,
        global_meta,
    )
    local_candidates = [
        {
            "id": 5,
            "forward_m": 2.0,
            "left_m": 0.0,
            "radius_m": 2.0,
            "bearing_deg": 0.0,
            "sampling_sector": 4,
            "fused_bev_pixel": [60, 50],
        },
        {
            "id": 7,
            "forward_m": 0.0,
            "left_m": 2.0,
            "radius_m": 2.0,
            "bearing_deg": 90.0,
            "sampling_sector": 6,
            "fused_bev_pixel": [50, 40],
        },
    ]
    result = {
        "ready": True,
        "size": 100,
        "range_m": 20.0,
        "resolution_m": 0.2,
        "missing_sources": [],
        "candidates": [dict(item) for item in local_candidates],
        "source_masks": {},
        "free_mask": np.ones((100, 100), dtype=bool),
        "obstacle_mask": np.zeros((100, 100), dtype=bool),
    }
    snapshot = {
        "panorama_image": np.zeros((20, 40, 3), dtype=np.uint8),
        "local_bev_image": np.zeros((100, 100, 3), dtype=np.uint8),
        "lidar_points_local": np.zeros((30, 3), dtype=np.float64),
        "source_stamps": {"panorama": 100_000_000_000},
        "source_key": ("current", 100),
        "ages_s": {"panorama": 0.0},
        "robot_pose": (0.0, 0.0, 0.0),
        "missing_sources": [],
    }

    def fake_projection(candidates, *args, **kwargs):
        return [
            dict(
                item,
                panorama_pixel=[10 + index, 10],
                panorama_x=0.5,
                panorama_y=0.5,
            )
            for index, item in enumerate(candidates)
        ]

    with patch(
        "vlm_pixel_shadow.panorama_ground_evidence",
        return_value={},
    ), patch(
        "vlm_pixel_shadow.build_fused_local_bev",
        return_value=result,
    ), patch(
        "vlm_pixel_shadow.render_fused_local_bev",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch(
        "vlm_pixel_shadow.project_panorama_candidates",
        side_effect=fake_projection,
    ):
        (
            output_result,
            candidates,
            _,
            _,
            meta,
        ) = node.build_fusion_outputs_from_snapshot(snapshot)

    assert [item["id"] for item in candidates] == [3, 5]
    assert [
        item["id"] for item in output_result["candidates"]
    ] == [3, 5]
    assert [
        item["id"] for item in node.previous_fused_candidates
    ] == [3, 5]
    assert meta["global_bev_filter"]["available"] is True
    assert meta["global_bev_filter"]["rejected_count"] == 1
    assert meta["global_bev_filter"]["rejected_candidates"][0][
        "id"
    ] == 7
    assert (
        meta["candidate_fallbacks"]["hsgm_merge"]["preferred_added"]
        == 1
    )


def test_panorama_fallback_survives_unavailable_local_fusion_sources():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.fusion_cache_lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_local_bev_size=100,
        bev_range_m=20.0,
        panorama_candidate_min_range_m=1.2,
        panorama_candidate_max_range_m=4.5,
        fused_candidate_max_range_m=3.0,
        fused_candidate_clearance_m=0.45,
        fused_candidate_hold_seconds=0.0,
    )
    node.previous_fused_candidates = []
    node.current_panorama_evidence_cache = None
    node.motion_ready = False
    node.is_moving = False
    node.fused_candidate_stabilizer = None
    node.snapshot_global_bev_geometry = lambda: (None, None)
    node.snapshot_hsgm_fallback_candidates = lambda: (
        [],
        {
            "available": False,
            "age_s": None,
            "reason": "hsgm_candidates_unavailable",
        },
    )
    result = {
        "ready": False,
        "size": 100,
        "range_m": 20.0,
        "missing_sources": ["lidar_decode"],
        "candidates": [],
    }
    snapshot = {
        "panorama_image": np.zeros((20, 40, 3), dtype=np.uint8),
        "panorama_header": Header(
            stamp=Time(sec=100, nanosec=0)
        ),
        "local_bev_image": None,
        "lidar_points_local": None,
        "source_stamps": {"panorama": 100_000_000_000},
        "source_key": ("waiting-local", 100),
        "ages_s": {"panorama": 0.0},
        "robot_pose": (0.0, 0.0, 0.0),
        "missing_sources": ["lidar_decode"],
    }
    panorama_candidate = {
        "forward_m": 2.0,
        "left_m": 0.0,
        "radius_m": 2.0,
        "bearing_deg": 0.0,
        "visual_ground_support": 0.8,
    }

    def fake_projection(candidates, *args, **kwargs):
        return [
            dict(
                item,
                panorama_pixel=[20, 14],
                panorama_x=0.5,
                panorama_y=0.7,
            )
            for item in candidates
        ]

    with patch(
        "vlm_pixel_shadow.build_fused_local_bev",
        return_value=result,
    ), patch(
        "vlm_pixel_shadow.render_fused_local_bev",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch(
        "vlm_pixel_shadow.build_panorama_candidates",
        return_value=[panorama_candidate],
    ), patch(
        "vlm_pixel_shadow.project_panorama_candidates",
        side_effect=fake_projection,
    ):
        (
            output_result,
            candidates,
            source,
            _,
            meta,
        ) = node.build_fusion_outputs_from_snapshot(snapshot)

    assert output_result["ready"] is False
    assert len(candidates) == 1
    assert candidates[0]["candidate_source"] == "panorama_ground_fallback"
    assert candidates[0]["panorama_ground_fallback"] is True
    assert candidates[0]["panorama_frame_stamp_ns"] == 100_000_000_000
    assert "panorama-ground fallback" in source
    assert meta["candidate_count"] == 1
    assert meta["ready"] is False


def test_fusion_source_snapshot_decodes_fresh_panorama_while_waiting():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.fusion_cache_lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_source_max_age=0.85,
        fused_cloud_coordinate_frame="body",
    )
    source = np.full((20, 40, 3), 90, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    panorama_header = Header(
        stamp=Time(sec=101, nanosec=0),
        frame_id="panorama",
    )
    node.latest_panorama_compressed = encoded.tobytes()
    node.latest_panorama_compressed_header = panorama_header
    node.latest_panorama_image = None
    node.latest_panorama_header = None
    node.latest_bev_image = None
    node.latest_bev_header = None
    node.latest_cloud = None
    node.latest_cloud_header = None
    node.latest_odom = None
    node.current_panorama_decode_cache = None
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=101, nanosec=100_000_000)
        )
    )

    snapshot = node.snapshot_live_fusion_sources()

    assert snapshot["ready"] is False
    assert snapshot["panorama_image"] is not None
    assert snapshot["panorama_image"].shape == source.shape
    assert "local_bev" in snapshot["missing_sources"]
    assert "lidar" in snapshot["missing_sources"]


def test_spatial_memory_records_approved_goal_order_and_distance():
    memory = []
    first = append_spatial_goal(
        memory,
        {
            "target_xyz": [2.0, 1.0, 0.0],
            "candidate_id": 7,
            "target_source": "fused_local_bev_waypoint",
            "route_source": "panorama",
            "selected_map_source": "panorama",
        },
        SimpleNamespace(sec=100, nanosec=250_000_000),
        "/move_base_simple/goal",
    )
    second = append_spatial_goal(
        memory,
        {
            "target_xyz": [5.0, 5.0, 0.1],
            "candidate_id": 3,
            "target_source": "agent_hsgm_waypoint",
            "route_source": "hsgm",
            "selected_map_source": "hsgm",
        },
        SimpleNamespace(sec=101, nanosec=0),
        "/move_base_simple/goal",
    )

    assert first["sequence"] == 1
    assert second["sequence"] == 2
    assert second["world_x"] == 5.0
    assert second["world_y"] == 5.0
    assert second["world_z"] == 0.1
    assert second["distance_from_previous_m"] == 5.0
    assert second["candidate_id"] == 3
    assert second["route_source"] == "hsgm"
    assert second["selected_at"] == 101.0
    assert len(memory) == 2


def test_spatial_memory_caps_points_and_ignores_invalid_targets():
    memory = []
    invalid = append_spatial_goal(
        memory,
        {"target_xyz": [float("nan"), 0.0, 0.0]},
        SimpleNamespace(sec=1, nanosec=0),
        "/goal",
        max_points=3,
    )
    for index in range(1, 6):
        append_spatial_goal(
            memory,
            {"target_xyz": [float(index), 0.0, 0.0]},
            SimpleNamespace(sec=index, nanosec=0),
            "/goal",
            max_points=3,
        )

    assert invalid is None
    assert [item["sequence"] for item in memory] == [3, 4, 5]
    assert [item["world_x"] for item in memory] == [3.0, 4.0, 5.0]


def test_odometry_trajectory_samples_actual_path_and_breaks_on_jump():
    trajectory = []

    first = append_odometry_trajectory(
        trajectory,
        0.0,
        0.0,
        0.1,
        100,
    )
    ignored = append_odometry_trajectory(
        trajectory,
        0.04,
        0.0,
        0.1,
        200,
    )
    second = append_odometry_trajectory(
        trajectory,
        0.12,
        0.0,
        0.1,
        300,
    )
    jumped = append_odometry_trajectory(
        trajectory,
        1.0,
        0.0,
        0.1,
        400,
    )

    assert ignored is None
    assert first is not None and first["connected_from_previous"] is False
    assert second is not None and second["connected_from_previous"] is True
    assert jumped is not None and jumped["connected_from_previous"] is False
    assert [item["segment_id"] for item in trajectory] == [1, 1, 2]
    assert [item["sequence"] for item in trajectory] == [1, 2, 3]
    assert all(item["draw_marker"] is False for item in trajectory)
    assert trajectory[-1]["source"] == "odometry_actual_path"


def test_odometry_trajectory_cap_keeps_latest_points_disconnected_at_head():
    trajectory = []
    append_odometry_trajectory(
        trajectory,
        0.0,
        0.0,
        max_points=3,
    )
    append_odometry_trajectory(
        trajectory,
        0.1,
        0.0,
        max_points=3,
    )
    append_odometry_trajectory(
        trajectory,
        0.2,
        0.0,
        max_points=3,
    )
    append_odometry_trajectory(
        trajectory,
        0.3,
        0.0,
        max_points=3,
    )

    assert [item["world_x"] for item in trajectory] == [0.1, 0.2, 0.3]
    assert trajectory[0]["connected_from_previous"] is False
    assert trajectory[1]["connected_from_previous"] is True
    assert trajectory[2]["connected_from_previous"] is True


def test_odometry_trajectory_breaks_after_missing_data_gap():
    trajectory = []
    append_odometry_trajectory(
        trajectory,
        0.0,
        0.0,
        odom_stamp_ns=1_000_000_000,
    )
    after_short_gap = append_odometry_trajectory(
        trajectory,
        0.1,
        0.0,
        odom_stamp_ns=1_500_000_000,
    )
    after_long_gap = append_odometry_trajectory(
        trajectory,
        0.2,
        0.0,
        odom_stamp_ns=3_000_000_000,
    )

    assert after_short_gap["connected_from_previous"] is True
    assert after_long_gap["connected_from_previous"] is False
    assert [item["segment_id"] for item in trajectory] == [1, 1, 2]


def test_spatial_memory_prompt_reports_route_relative_to_robot():
    memory = [
        {
            "sequence": 1,
            "world_x": 2.0,
            "world_y": 1.0,
        },
        {
            "sequence": 2,
            "world_x": 4.0,
            "world_y": -1.0,
        },
    ]

    prompt = format_spatial_memory_prompt(
        memory,
        robot_pose=(0.0, 0.0, 0.0),
    )

    assert "已记录 2 个" in prompt
    assert "Geometric Global BEV" in prompt
    assert "#1 前+2.0m 左+1.0m（距2.2m）" in prompt
    assert "#2 前+4.0m 左-1.0m（距4.1m）" in prompt
    assert "不是当前占据图" in prompt
    assert "不能覆盖融合局部 BEV" in prompt


def test_spatial_memory_prompt_is_compact_and_explains_empty_history():
    empty_prompt = format_spatial_memory_prompt([])
    assert "目前还没有" in empty_prompt

    memory = [
        {
            "sequence": index,
            "world_x": float(index),
            "world_y": 0.0,
        }
        for index in range(1, 31)
    ]
    sampled = format_spatial_memory_prompt(
        memory,
        robot_pose=(0.0, 0.0, 0.0),
        recent_limit=3,
    )

    assert "较早部分为等间隔抽样" in sampled
    assert "最近 3 个完整保留" in sampled
    assert "#28 " in sampled
    assert "#29 " in sampled
    assert "#30 " in sampled
    assert "完整选点记录保留在程序内存中" in sampled
    assert "实际行进轨迹与这些选点记录是两个独立信息源" in sampled
    assert "当前请求只提供上述代表点" in sampled


def test_agent_candidate_filter_removes_reached_goal_cells():
    memory = [
        {
            "sequence": 1,
            "world_x": 2.0,
            "world_y": 0.0,
            "reached": True,
        },
        {
            "sequence": 2,
            "world_x": 5.0,
            "world_y": 0.0,
            "reached": True,
        },
    ]
    hsgm_candidates = [
        {"id": 1, "world_x": 5.1, "world_y": 0.0},
        {"id": 2, "world_x": 7.0, "world_y": 0.0},
    ]
    panorama_candidates = [
        {"id": 3, "world_x": 1.9, "world_y": 0.1},
        {"id": 4, "world_x": 4.0, "world_y": 2.0},
    ]

    hsgm, panorama, summary = (
        filter_agent_candidates_with_spatial_memory(
            hsgm_candidates,
            panorama_candidates,
            memory,
            (4.0, 0.0, 0.0),
        )
    )

    assert [item["id"] for item in hsgm] == [2]
    assert [item["id"] for item in panorama] == [4]
    assert summary["filter_active"] is True
    assert summary["removed_hsgm_ids"] == [1]
    assert summary["removed_panorama_ids"] == [3]
    assert summary["remaining_hsgm_count"] == 1
    assert summary["remaining_panorama_count"] == 1


def test_agent_candidate_filter_removes_all_candidates_in_visited_area():
    memory = [
        {
            "sequence": 1,
            "world_x": 0.0,
            "world_y": 0.0,
            "reached": True,
        }
    ]
    hsgm_candidates = [
        {"id": 1, "world_x": 0.1, "world_y": 0.0},
        {"id": 2, "world_x": 0.7, "world_y": 0.0},
    ]
    panorama_candidates = [
        {"id": 1, "world_x": 0.3, "world_y": 0.2},
    ]

    hsgm, panorama, summary = (
        filter_agent_candidates_with_spatial_memory(
            hsgm_candidates,
            panorama_candidates,
            memory,
            (0.0, 0.0, 0.0),
        )
    )

    assert hsgm == []
    assert panorama == []
    assert summary["filter_active"] is True
    assert summary["all_candidates_overlap_visited"] is True
    assert summary["removed_hsgm_ids"] == [1, 2]
    assert summary["removed_panorama_ids"] == [1]
    assert summary["remaining_hsgm_count"] == 0
    assert summary["remaining_panorama_count"] == 0


def test_mark_latest_goal_reached_uses_robot_distance():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.spatial_memory = [
        {
            "sequence": 7,
            "world_x": 4.0,
            "world_y": 1.0,
            "reached": False,
        }
    ]
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=4.5, y=1.2, z=0.0)
            )
        )
    )
    node.args = SimpleNamespace(agent_goal_reached_radius_m=0.75)
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)

    reached = node.mark_latest_goal_reached()

    assert reached is not None
    assert reached["reached"] is True
    assert reached["reached_distance_m"] == 0.539
    assert node.spatial_memory[0]["reached"] is True


def test_publish_vlm_reasoning_publishes_exported_thought_and_decision():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_cycle = 3
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到白色大门"
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    published = []
    node.vlm_reasoning_pub = SimpleNamespace(
        publish=lambda message: published.append(message.data)
    )

    node.publish_vlm_reasoning(
        {
            "finish_reason": "stop",
            "content": '{"action":"rotate"}',
            "reasoning_content": "重复点是旧目标，应换方向。",
        },
        {"action": "rotate", "rotate_deg": 30},
        selection_mode="agent",
        attempt=1,
        elapsed_ms=123.4,
    )

    payload = json.loads(published[0])
    assert payload["reasoning"] == "重复点是旧目标，应换方向。"
    assert payload["final_content"] == '{"action":"rotate"}'
    assert payload["decision"]["rotate_deg"] == 30
    assert payload["navigation_instruction"] == "找到白色大门"


def test_query_json_preserves_reasoning_and_bounds_thinking_tokens():
    response_body = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": '{"action":"none"}',
                    "reasoning_content": "先排除最近的旧目标。",
                },
            }
        ]
    }
    args = SimpleNamespace(
        model="test-model",
        api_url="http://127.0.0.1:8001/v1/chat/completions",
        api_timeout=5.0,
        enable_thinking=True,
        thinking_max_tokens=1024,
        reasoning_effort="low",
    )
    diagnostics = {}
    seen_requests = []

    def fake_urlopen(request, timeout):
        seen_requests.append((request, timeout))
        return io.BytesIO(json.dumps(response_body).encode("utf-8"))

    with patch.dict(
        "os.environ",
        {"VLM_API_KEY": "test-key"},
        clear=False,
    ), patch("vlm_common.urlopen", side_effect=fake_urlopen):
        decision = query_json(
            args,
            "test prompt",
            b"jpeg",
            max_tokens=256,
            diagnostics=diagnostics,
        )

    request, timeout = seen_requests[0]
    request_json = json.loads(request.data.decode("utf-8"))
    assert request_json["max_tokens"] == 1024
    assert request_json["chat_template_kwargs"] == {
        "enable_thinking": True
    }
    assert decision == {"action": "none"}
    assert diagnostics["reasoning_content"] == "先排除最近的旧目标。"
    assert diagnostics["requested_max_tokens"] == 1024
    assert timeout == 5.0


def test_publish_goal_records_spatial_memory_after_publication():
    class GoalPublisher:
        def __init__(self):
            self.goals = []

        def publish(self, goal):
            self.goals.append(goal)

    class Logger:
        def info(self, message):
            pass

    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        frame_id="map",
        goal_topic="/move_base_simple/goal",
    )
    node.lock = threading.Lock()
    node.spatial_memory = []
    node.goal_published = False
    node.goal_pub = GoalPublisher()
    node.panorama_overlay_wake_event = threading.Event()
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(
                sec=123,
                nanosec=500_000_000,
            )
        )
    )
    node.get_logger = lambda: Logger()

    node.publish_goal(
        {
            "target_xyz": [6.0, 8.0, 0.0],
            "target_source": "fused_local_bev_waypoint",
            "candidate_id": 9,
        }
    )

    assert len(node.goal_pub.goals) == 1
    assert len(node.spatial_memory) == 1
    assert node.spatial_memory[0]["world_x"] == 6.0
    assert node.spatial_memory[0]["world_y"] == 8.0
    assert node.spatial_memory[0]["candidate_id"] == 9
    assert node.panorama_overlay_wake_event.is_set()
