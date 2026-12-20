from pathlib import Path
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
)
from vlm_pixel_shadow import (  # noqa: E402
    VlmPixelShadow,
    annotate_hsgm_candidate_prefixes,
    annotate_panorama_for_vlm,
    fused_candidates_to_world,
    parse_agent_candidate_choice,
    parse_instruction_decomposition,
)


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
