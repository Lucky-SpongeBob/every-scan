from pathlib import Path
from collections import deque
import io
import json
import math
import socket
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
    TimedPanoramaUdpAssembler,
    TimedPanoramaUdpClient,
    UDP_HEADER,
    UDP_SUBSCRIPTION_PACKET,
    VERSION,
    panorama_endpoints,
    panorama_source_age_s,
)
from vlm_pixel_shadow import (  # noqa: E402
    _load_cjk_label_font,
    VlmPixelShadow,
    apply_transform_to_xyz,
    annotate_hsgm_candidate_prefixes,
    annotate_panorama_for_vlm,
    append_odometry_trajectory,
    append_spatial_goal,
    build_bev_global_route_queue,
    choose_safe_observation_candidate,
    filter_agent_candidates_with_spatial_memory,
    filter_fused_candidates_with_global_bev,
    format_spatial_memory_prompt,
    fused_candidates_to_world,
    global_bev_local_sampling_mask,
    merge_hsgm_fallback_candidates,
    merge_panorama_ground_fallback_candidates,
    odometry_motion_active,
    parse_agent_candidate_choice,
    parse_agent_geometric_point,
    parse_instruction_decomposition,
    parse_object_search_response,
    parse_panorama_target_detection,
    validate_agent_selection_decision,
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


def test_panorama_udp_assembler_handles_out_of_order_fragments():
    payload = bytes(range(251)) * 11
    fields = (
        48,
        24,
        123,
        1_700_000_000_123_456_789,
        1_700_000_000_100_000_000,
        8,
        2_000_000,
        1_000_000,
    )
    fragments = [
        payload[offset:offset + 1200]
        for offset in range(0, len(payload), 1200)
    ]
    datagrams = [
        UDP_HEADER.pack(
            b"SUPF",
            3,
            CODEC_JPEG,
            91,
            index,
            len(fragments),
            len(payload),
            0,
            *fields,
        ) + fragment
        for index, fragment in enumerate(fragments)
    ]
    assembler = TimedPanoramaUdpAssembler()

    assert assembler.offer(datagrams[2], now=1.0) is None
    assert assembler.offer(datagrams[0], now=1.1) is None
    rebuilt, timing, codec = assembler.offer(
        datagrams[1],
        now=1.2,
    )

    assert rebuilt == payload
    assert codec == CODEC_JPEG
    assert timing["width"] == 48
    assert timing["height"] == 24
    assert timing["host_ns"] == 1_700_000_000_123_456_789
    assert timing["payload_size"] == len(payload)


def test_panorama_udp_client_subscribes_and_reassembles_frame():
    payload = b"\xff\xd8" + bytes(range(251)) * 6 + b"\xff\xd9"
    fields = (
        48,
        24,
        123,
        1_700_000_000_123_456_789,
        1_700_000_000_100_000_000,
        8,
        2_000_000,
        1_000_000,
    )
    fragments = [
        payload[offset:offset + 1200]
        for offset in range(0, len(payload), 1200)
    ]
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(2.0)
    server_port = server.getsockname()[1]
    errors = []

    def serve():
        try:
            subscription, peer = server.recvfrom(64)
            assert subscription == UDP_SUBSCRIPTION_PACKET
            for index, fragment in enumerate(fragments):
                server.sendto(
                    UDP_HEADER.pack(
                        b"SUPF",
                        3,
                        CODEC_JPEG,
                        92,
                        index,
                        len(fragments),
                        len(payload),
                        0,
                        *fields,
                    ) + fragment,
                    peer,
                )
        except Exception as exc:
            errors.append(exc)

    sender = threading.Thread(target=serve, daemon=True)
    sender.start()
    client = TimedPanoramaUdpClient(
        "127.0.0.1",
        server_port,
        0.2,
    )
    try:
        client.connect()
        encoded, timing = client.read_encoded()
    finally:
        client.close()
        server.close()
        sender.join(timeout=2.0)

    assert not errors
    assert encoded == payload
    assert timing["width"] == 48
    assert timing["height"] == 24
    assert timing["codec"] == "jpeg"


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


def test_panorama_annotation_draws_detected_target_box():
    image = np.zeros((180, 360, 3), dtype=np.uint8)
    stamp = SimpleNamespace(sec=1_700_000_000, nanosec=0)

    annotated = annotate_panorama_for_vlm(
        image,
        stamp,
        0.0,
        target_boxes=[
            {
                "label": "饮水机",
                "confidence": 0.95,
                "bbox_norm": [0.60, 0.25, 0.70, 0.75],
            }
        ],
    )

    assert not np.array_equal(annotated, image)
    crop = annotated[45:136, 216:252]
    assert np.count_nonzero(crop) > 100


def test_panorama_label_font_renders_latin_digits_and_chinese():
    font = _load_cjk_label_font(20)

    assert font.getname()[0] == "Noto Sans CJK SC"
    # Missing Latin glyphs in a CJK-only fallback all collapse to the same
    # tofu mask.  Distinct masks prove "TRACK" and "95%" remain readable.
    latin_masks = {
        np.asarray(font.getmask(character)).tobytes()
        for character in "TRACK95%"
    }
    assert len(latin_masks) == 8
    assert np.asarray(font.getmask("蓝色塑料瓶")).size > 0


def test_parse_panorama_target_detection_accepts_supported_boxes():
    parsed = parse_panorama_target_detection(
        {
            "detected_target": {
                "label": " 饮水机 ",
                "confidence": 1.2,
                "bbox_norm": [0.62, 0.32, 0.66, 0.65],
            }
        }
    )
    assert parsed == {
        "label": "饮水机",
        "confidence": 1.0,
        "bbox_norm": [0.62, 0.32, 0.66, 0.65],
    }

    pixel_box = parse_panorama_target_detection(
        {
            "detected_target": {
                "class": "water dispenser",
                "score": 0.91,
                "bbox": [62, 32, 66, 65],
            }
        },
        image_width=100,
        image_height=100,
    )
    assert pixel_box is not None
    assert pixel_box["label"] == "water dispenser"
    assert np.allclose(
        pixel_box["bbox_norm"],
        [0.62, 0.32, 0.66, 0.65],
    )
    assert parse_panorama_target_detection(
        {
            "detected_target": {
                "label": "chair",
                "confidence": 0.9,
                "bbox_norm": [0.8, 0.2, 0.2, 0.6],
            }
        }
    ) is None


def test_safe_observation_goal_prefers_standoff_on_approach_line():
    candidates = [
        {
            "id": 1,
            "forward_m": 1.0,
            "left_m": 0.0,
            "clearance_m": 0.5,
        },
        {
            "id": 2,
            "forward_m": 2.9,
            "left_m": 0.0,
            "clearance_m": 0.8,
        },
        {
            "id": 3,
            "forward_m": 3.6,
            "left_m": 0.0,
            "clearance_m": 0.8,
        },
        {
            "id": 4,
            "forward_m": 2.9,
            "left_m": 1.3,
            "clearance_m": 0.8,
        },
    ]

    selected, diagnostics = choose_safe_observation_candidate(
        candidates,
        robot_pose=(0.0, 0.0, 0.0),
        target_world=(4.0, 0.0, 0.0),
        standoff_m=1.1,
        min_target_clearance_m=0.7,
    )

    assert selected is not None
    assert selected["id"] == 2
    assert selected["observation_goal"] is True
    assert selected["observation_target_distance_m"] == 1.1
    assert diagnostics["reason"] == "safe_observation_candidate"
    assert diagnostics["selected_candidate_id"] == 2


def test_safe_observation_goal_never_chooses_footprint_collision():
    selected, diagnostics = choose_safe_observation_candidate(
        [
            {
                "id": 7,
                "forward_m": 0.7,
                "left_m": 0.0,
                "clearance_m": 0.5,
            }
        ],
        robot_pose=(0.0, 0.0, 0.0),
        target_world=(1.0, 0.0, 0.0),
        standoff_m=1.1,
        min_target_clearance_m=0.7,
    )

    assert selected is None
    assert diagnostics["reason"] == (
        "no_candidate_outside_target_clearance"
    )


def test_vlm_target_box_is_mapped_to_lidar_world_and_persisted():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_target_min_confidence=0.60,
        panorama_target_max_range_m=15.0,
        panorama_camera_height_m=0.45,
    )
    node.detected_target = None
    node.detected_target_revision = 0
    node.latest_fused_ground_height_m = -0.45
    node.panorama_overlay_wake_event = threading.Event()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )
    node.candidate_panorama_calibration = lambda: object()
    node.panorama_target_to_world = (
        lambda forward, left, stamp, max_distance_m=None: (
            np.asarray([4.0, 0.5, -0.45]),
            {
                "robot_origin": [0.0, 0.0, 0.0],
                "target_distance_m": 3.0,
                "tf_latest": False,
            },
        )
    )
    snapshot = {
        "image": np.zeros((50, 100, 3), dtype=np.uint8),
        "header": Header(stamp=Time(sec=100, nanosec=0)),
        "age_s": 0.0,
    }

    with patch(
        "vlm_pixel_shadow.panorama_bbox_to_local_ground",
        return_value=np.asarray([3.0, 0.0, -0.45]),
    ) as projection:
        target = node.update_detected_target_from_decision(
            {
                "detected_target": {
                    "label": "饮水机",
                    "confidence": 0.95,
                    "bbox_norm": [0.62, 0.32, 0.66, 0.65],
                }
            },
            snapshot,
        )

    projection.assert_called_once()
    assert target["label"] == "饮水机"
    assert target["world_xyz"] == [4.0, 0.5, -0.45]
    assert target["panorama_frame_stamp_ns"] == 100_000_000_000
    assert node.detected_target["bbox_norm"] == [
        0.62,
        0.32,
        0.66,
        0.65,
    ]
    assert node.detected_target_revision == 1

    boxes = node.detected_target_boxes_for_panorama(
        100,
        50,
        100_000_000_000,
    )
    assert len(boxes) == 1
    assert boxes[0]["label"] == "饮水机"
    assert boxes[0]["bbox_norm"] == [0.62, 0.32, 0.66, 0.65]


def test_vlm_target_box_survives_failed_lidar_floor_projection():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_target_min_confidence=0.60,
        panorama_target_max_range_m=15.0,
        panorama_camera_height_m=0.45,
    )
    node.detected_target = None
    node.panorama_detected_box = None
    node.detected_target_revision = 0
    node.latest_odom = None
    node.latest_fused_ground_height_m = -0.45
    node.panorama_overlay_wake_event = threading.Event()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )
    node.candidate_panorama_calibration = lambda: object()
    snapshot = {
        "image": np.zeros((50, 100, 3), dtype=np.uint8),
        "header": Header(stamp=Time(sec=100, nanosec=0)),
        "age_s": 0.0,
    }

    with patch(
        "vlm_pixel_shadow.panorama_bbox_to_local_ground",
        return_value=None,
    ):
        target = node.update_detected_target_from_decision(
            {
                "detected_target": {
                    "label": "蓝色塑料瓶",
                    "confidence": 0.95,
                    "bbox_norm": [0.62, 0.32, 0.66, 0.65],
                }
            },
            snapshot,
        )

    assert target is None
    assert node.detected_target is None
    assert node.panorama_detected_box["label"] == "蓝色塑料瓶"
    assert node.panorama_detected_box["bbox_norm"] == [
        0.62,
        0.32,
        0.66,
        0.65,
    ]
    assert node.detected_target_revision == 1
    assert node.panorama_overlay_wake_event.is_set()

    # The latest panorama has a newer timestamp, but the original VLM box is
    # still valid visual evidence and must remain visible in the overlay.
    boxes = node.detected_target_boxes_for_panorama(
        100,
        50,
        101_000_000_000,
    )
    assert len(boxes) == 1
    assert boxes[0]["label"] == "蓝色塑料瓶"
    assert boxes[0]["bbox_norm"] == [0.62, 0.32, 0.66, 0.65]


def test_near_panorama_target_skips_lidar_map_projection():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_target_min_confidence=0.60,
        panorama_target_max_range_m=15.0,
        panorama_target_near_distance_m=2.0,
        panorama_camera_height_m=0.45,
    )
    node.detected_target = None
    node.panorama_detected_box = None
    node.detected_target_revision = 0
    node.panorama_overlay_wake_event = threading.Event()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )
    node.estimate_panorama_target_distance = lambda *_args: {
        "distance_m": 0.52,
        "source": "lidar_panorama_bbox",
        "point_count": 27,
        "cluster_point_count": 17,
    }
    snapshot = {
        "image": np.zeros((50, 100, 3), dtype=np.uint8),
        "header": Header(stamp=Time(sec=100, nanosec=0)),
        "age_s": 0.0,
    }

    with patch(
        "vlm_pixel_shadow.panorama_bbox_to_local_ground",
        side_effect=AssertionError("near target must not hit floor projection"),
    ) as floor_projection:
        target = node.update_detected_target_from_decision(
            {
                "detected_target": {
                    "label": "蓝色塑料瓶",
                    "confidence": 0.95,
                    "bbox_norm": [0.62, 0.32, 0.66, 0.65],
                    "estimated_distance_m": 0.52,
                }
            },
            snapshot,
            accept_near_target=True,
        )

    floor_projection.assert_not_called()
    assert target["near_target"] is True
    assert target["estimated_distance_m"] == 0.52
    assert target["distance_source"] == "lidar_panorama_bbox"
    assert target["world_xyz"] == []
    assert node.detected_target is None
    assert node.panorama_detected_box["distance_band"] == "near"


def test_publish_result_separates_target_object_and_safe_observation_marker():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        frame_id="world",
        display_image_width=320,
    )
    node.detection_poller = None
    images = []
    marker_payloads = []
    node.status_pub = SimpleNamespace(publish=lambda *_: None)
    node.image_pub = SimpleNamespace(publish=images.append)
    node.marker_pub = SimpleNamespace(
        publish=marker_payloads.append
    )
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=100, nanosec=0)
        )
    )
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None
    )
    result = {
        "ok": True,
        "walkable": True,
        "target_xyz": [2.9, 0.0, 0.0],
        "target_distance_m": 2.9,
        "confidence": 0.9,
        "action": "none",
        "target_source": "safe_observation_waypoint",
        "detected_target": {
            "label": "饮水机",
            "confidence": 0.95,
            "world_xyz": [4.0, 0.0, 0.0],
        },
        "observation_goal": {
            "target_label": "饮水机",
            "target_world_xyz": [4.0, 0.0, 0.0],
            "observation_world_xyz": [2.9, 0.0, 0.0],
            "standoff_m": 1.1,
        },
    }

    node.publish_result(
        result,
        np.zeros((120, 320, 3), dtype=np.uint8),
        Header(stamp=Time(sec=100, nanosec=0)),
        republish=False,
    )

    assert len(images) == 1
    assert len(marker_payloads) == 1
    markers = marker_payloads[0].markers
    observation = next(
        marker
        for marker in markers
        if marker.ns == "vlm_pixel_target"
        and marker.id == 4
    )
    detected = next(
        marker
        for marker in markers
        if marker.ns == "vlm_detected_target"
        and marker.id == 22
    )
    assert observation.color.g > observation.color.r
    assert detected.text == "TARGET: 饮水机"
    assert any(
        marker.ns == "vlm_observation_link"
        for marker in markers
    )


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
        panorama_vlm_jpeg_quality=85,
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
    encoded = []
    node._encode_vlm_image = lambda image, width, quality=None: (
        encoded.append((width, quality)) or b"panorama"
    )

    rule, candidates = node.append_vlm_panorama(
        query_images,
        SimpleNamespace(sec=101, nanosec=0),
    )

    assert len(query_images) == 3
    assert query_images[2]["label"].startswith("IMAGE 3 PANORAMA")
    assert query_images[2]["jpeg"] == b"panorama"
    assert "25%=left" in query_images[2]["label"]
    assert "360" in rule
    assert "不能替代 CURRENT_FRONT" in rule
    assert candidates == []
    assert encoded == [(256, 85)]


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


def test_fused_query_turns_detected_target_into_safe_observation_goal():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        vlm_image_width=128,
        vlm_jpeg_quality=80,
        bev_image_width=64,
        query_image_path="/tmp/vlm_target_observation_test.jpg",
        distance_frame="base",
    )
    header = Header(stamp=Time(sec=100, nanosec=0))
    candidates = [
        {
            "id": 1,
            "forward_m": 1.0,
            "left_m": 0.0,
            "radius_m": 1.0,
            "bearing_deg": 0.0,
            "fused_bev_pixel": [128, 90],
            "fused_bev_x": 0.5,
            "fused_bev_y": 0.3,
            "panorama_pixel": [180, 55],
            "panorama_x": 0.5,
            "panorama_y": 0.55,
            "panorama_frame_stamp_ns": 100_000_000_000,
            "fusion_source_stamps_ns": {"panorama": 100_000_000_000},
            "clearance_m": 0.6,
        },
        {
            "id": 2,
            "forward_m": 2.9,
            "left_m": 0.0,
            "radius_m": 2.9,
            "bearing_deg": 0.0,
            "fused_bev_pixel": [128, 46],
            "fused_bev_x": 0.5,
            "fused_bev_y": 0.18,
            "panorama_pixel": [180, 55],
            "panorama_x": 0.5,
            "panorama_y": 0.55,
            "panorama_frame_stamp_ns": 100_000_000_000,
            "fusion_source_stamps_ns": {"panorama": 100_000_000_000},
            "clearance_m": 0.8,
        },
        {
            "id": 3,
            "forward_m": 3.6,
            "left_m": 0.0,
            "radius_m": 3.6,
            "bearing_deg": 0.0,
            "fused_bev_pixel": [128, 30],
            "fused_bev_x": 0.5,
            "fused_bev_y": 0.10,
            "panorama_pixel": [180, 55],
            "panorama_x": 0.5,
            "panorama_y": 0.55,
            "panorama_frame_stamp_ns": 100_000_000_000,
            "fusion_source_stamps_ns": {"panorama": 100_000_000_000},
            "clearance_m": 0.8,
        },
    ]
    panorama_snapshot = {
        "image": np.zeros((48, 96, 3), dtype=np.uint8),
        "header": header,
        "age_s": 0.02,
    }
    node.snapshot_vlm_bev = lambda: {
        "image": None,
        "header": None,
        "meta": None,
        "candidates": [],
        "semantic_objects": [],
        "local_semantic_objects": [],
        "using_hsgm": False,
    }
    node.snapshot_live_fused_selection = lambda: {
        "ready": True,
        "image": np.zeros((64, 64, 3), dtype=np.uint8),
        "header": header,
        "candidates": candidates,
        "source": "test fusion",
        "missing_sources": [],
        "panorama_snapshot": panorama_snapshot,
    }
    node.selection_mode = "fused"
    node.navigation_instruction = "找到饮水机"
    node.mission_start_pose = None
    node.instruction_tasks = []
    node.subtask_index = -1
    node.last_subtask_result = ""
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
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
    target = {
        "label": "饮水机",
        "confidence": 0.95,
        "bbox_norm": [0.62, 0.32, 0.66, 0.65],
        "world_xyz": [4.0, 0.0, 0.0],
        "detection_range_m": 4.0,
        "observations": 1,
        "panorama_frame_stamp_ns": 100_000_000_000,
    }
    node.update_detected_target_from_decision = (
        lambda decision, snapshot: target
    )

    def fake_append(images, reference_stamp, candidates=None, **kwargs):
        images.append(
            {"label": "IMAGE 3 PANORAMA", "jpeg": b"panorama"}
        )
        return "融合候选与全景说明", candidates

    node.append_vlm_panorama = fake_append
    node.panorama_target_to_world = (
        lambda forward, left, stamp: (
            np.asarray([forward, left, 0.0]),
            {
                "robot_origin": [0.0, 0.0, 0.0],
                "target_distance_m": math.hypot(forward, left),
                "tf_latest": False,
            },
        )
    )
    decision = {
        "walkable": True,
        "candidate_id": 1,
        "action": "none",
        "backup_required": False,
        "mission_complete": False,
        "confidence": 0.9,
        "reason": "向饮水机方向前进",
        "detected_target": {
            "label": "饮水机",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
        },
    }

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=decision,
    ), patch.object(cv2, "imwrite", return_value=True):
        result = node.query(
            np.zeros((64, 128, 3), dtype=np.uint8),
            header,
            SimpleNamespace(),
        )

    assert result["candidate_id"] == 2
    assert result["target_source"] == "safe_observation_waypoint"
    assert result["target_xyz"][:2] == [2.9, 0.0]
    assert result["detected_target"]["label"] == "饮水机"
    assert result["detected_target"]["world_xyz"] == [4.0, 0.0, 0.0]
    assert result["observation_goal"]["standoff_m"] == 1.1
    assert result["observation_goal"]["vlm_selected_candidate_id"] == 1
    assert result["observation_goal"]["candidate_id"] == 2


def test_detected_target_without_safe_observation_fails_closed():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.bev_display_target = (9.0, 9.0)
    node.hsgm_display_target = (9.0, 9.0)
    node.selected_panorama_target = {"candidate_id": 99}
    node.last_observation_selection = {}
    node.panorama_overlay_wake_event = threading.Event()
    warnings = []
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda message: warnings.append(message)
    )
    target = {
        "label": "饮水机",
        "confidence": 0.95,
        "bbox_norm": [0.62, 0.32, 0.66, 0.65],
        "world_xyz": [1.2, 0.0, 0.0],
        "detection_range_m": 1.2,
    }
    candidates = [
        {
            "id": 1,
            "forward_m": 0.7,
            "left_m": 0.0,
            "clearance_m": 0.7,
        },
        {
            "id": 2,
            "forward_m": 1.8,
            "left_m": 0.0,
            "clearance_m": 0.7,
        },
    ]
    selected, diagnostics = choose_safe_observation_candidate(
        candidates,
        (0.0, 0.0, 0.0),
        target["world_xyz"],
        standoff_m=1.1,
        min_target_clearance_m=0.7,
    )

    assert selected is None
    result = node.observation_unavailable_result(
        target,
        diagnostics,
        elapsed_ms=321.0,
        original_candidate_id=1,
    )

    assert result["ok"] is True
    assert result["walkable"] is False
    assert result["action"] == "none"
    assert result["goal_publishing"] is False
    assert result["target_source"] == "safe_observation_unavailable"
    assert result["detected_target"]["label"] == "饮水机"
    assert result["observation_goal"] is None
    assert result["vlm_selected_candidate_id"] == 1
    assert node.bev_display_target is None
    assert node.hsgm_display_target is None
    assert node.selected_panorama_target is None
    assert node.last_observation_selection["reason"] == (
        "no_candidate_outside_target_clearance"
    )
    assert node.panorama_overlay_wake_event.is_set()
    assert warnings and "未发布导航目标" in warnings[0]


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
    assert parse_agent_candidate_choice(
        {
            "route_source": "GEOMETRIC_GLOBAL_BEV",
            "geometric_x": 0.5,
            "geometric_y": 0.5,
        }
    ) == ("geometric", None)
    assert parse_agent_geometric_point(
        {
            "route_source": "geometric",
            "geometric_x": "0.62",
            "geometric_y": 0.41,
        }
    ) == ((0.62, 0.41), "")
    point, error = parse_agent_geometric_point(
        {"geometric_x": 1.2, "geometric_y": 0.4}
    )
    assert point is None
    assert error == "geometric_coordinates_out_of_map"


def test_agent_geometric_choice_is_validated_before_world_mapping():
    masks = {
        "walkable": np.ones((100, 100), dtype=np.uint8) * 255,
        "obstacle": np.zeros((100, 100), dtype=np.uint8),
    }
    layout = {
        "map_rect": [0, 0, 100, 100],
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": 0.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
        "robot_z": 0.0,
    }
    result = validate_agent_selection_decision(
        {
            "route_source": "geometric",
            "geometric_x": 0.60,
            "geometric_y": 0.50,
        },
        [],
        [],
        masks,
        layout,
        [],
    )

    assert result["route_source"] == "geometric"
    assert result["candidate_id"] is None
    assert result["error"] == ""
    assert result["candidate"]["world_x"] == 1.0
    assert result["candidate"]["robot_connected"] is True
    assert result["candidate"]["global_plan_waypoints"]
    assert result["candidate"]["global_plan_points"] > 1

    invalid = validate_agent_selection_decision(
        {
            "route_source": "geometric",
            "geometric_x": 0.60,
            "geometric_y": 0.50,
        },
        [],
        [],
        masks,
        layout,
        [],
        max_geometric_range_m=0.5,
    )
    assert invalid["candidate"] is None
    assert invalid["error"] == "geometric_point_too_far"


def test_bev_global_route_queue_keeps_turns_and_final_goal():
    queue = build_bev_global_route_queue(
        [
            (0.0, 0.0),
            (0.10, 0.0),
            (1.00, 0.0),
            (1.00, 1.00),
        ],
        current_xy=(0.0, 0.0),
        final_xy=(1.0, 1.0),
    )

    assert queue == [(1.0, 0.0), (1.0, 1.0)]


def test_agent_executes_bev_astar_route_waypoints_in_sequence():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        frame_id="world",
        goal_topic="/move_base_simple/goal",
    )
    node.auto_active = True
    node.auto_action = "none"
    node.auto_action_started_at = 0.0
    node.auto_phase = "selecting"
    node.auto_message = ""
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                )
            )
        )
    )
    published = []
    node.goal_pub = SimpleNamespace(
        publish=lambda message: published.append(message)
    )
    node.bev_global_route_queue = deque()
    node.bev_global_route_total = 0
    node.bev_global_route_index = 0
    node.spatial_memory = []
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=100, nanosec=0)
        )
    )
    node.clear_detected_target = lambda: None
    node.panorama_overlay_wake_event = None
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )
    node.publish_auto_status = lambda force=False: None

    node.publish_goal(
        {
            "target_xyz": [2.0, 1.0, 0.0],
            "target_source": "geometric_global_click",
            "route_source": "geometric",
            "selected_map_source": "geometric_global_bev",
            "candidate_id": None,
            "global_plan": {
                "waypoint_xy": [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [2.0, 1.0],
                ]
            },
        }
    )

    assert len(published) == 1
    assert (
        published[0].pose.position.x,
        published[0].pose.position.y,
    ) == (1.0, 0.0)
    assert list(node.bev_global_route_queue) == [(2.0, 1.0)]

    assert node.continue_bev_global_route() is True
    assert len(published) == 2
    assert (
        published[1].pose.position.x,
        published[1].pose.position.y,
    ) == (2.0, 1.0)
    assert node.continue_bev_global_route() is False


def test_hsgm_agent_copy_labels_candidates_with_h_prefix():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    annotated = annotate_hsgm_candidate_prefixes(
        image,
        [{"id": 3, "canvas_u": 80, "canvas_v": 60}],
        prefix="H",
    )

    assert annotated.shape == image.shape
    assert np.count_nonzero(annotated[45:75, 65:95]) > 0


def test_agent_query_selects_geometric_point_or_discrete_candidate():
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
        global_image = np.full(
            (64, 64, 3),
            (24, 24, 26),
            dtype=np.uint8,
        )
        global_image[8:56, 10:54] = (120, 170, 105)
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
            "global_image": global_image,
            "global_header": header,
            "global_meta": {
                "size": 64,
                "stamp": 100.0,
                "center_x": 2.0,
                "center_y": 1.0,
                "view_range_m": 12.0,
                "robot_x": 0.5,
                "robot_y": 0.5,
                "robot_z": 0.0,
                "robot_yaw": 0.0,
            },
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
                    "label": "IMAGE 4 PANORAMA P candidates",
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
        decision = {
            "walkable": True,
            "route_source": route_source,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.9,
            "reason": "选择最符合指令的安全道路点",
        }
        if route_source == "geometric":
            decision.update(
                {
                    "geometric_x": 0.54,
                    "geometric_y": 0.50,
                }
            )
        else:
            decision["candidate_id"] = (
                2 if route_source == "hsgm" else 5
            )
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
        assert "detected_target" in prompt
        assert "bbox_norm" in prompt
        assert len(query_mock.call_args[0][2]) == 4
        assert "GEOMETRIC GLOBAL BEV" in (
            query_mock.call_args[0][2][1]["label"]
        )
        assert "SEMANTIC-GEOMETRIC GLOBAL BEV" in (
            query_mock.call_args[0][2][2]["label"]
        )
        assert "PANORAMA" in (
            query_mock.call_args[0][2][3]["label"]
        )
        assert "P# 与 H# 是两套独立编号" in prompt
        assert "route_source=\"geometric\"" in prompt
        assert "geometric_x" in prompt
        assert "三张图必须联合使用" in prompt
        assert "自主导航会直接执行你选择的旋转动作" in prompt
        assert captured["append_kwargs"]["candidate_label_prefix"] == "P"
        return node, result, query_mock.call_count

    geometric_node, geometric_result, calls = run_query("geometric")
    assert geometric_result["route_source"] == "geometric"
    assert geometric_result["candidate_id"] is None
    assert geometric_result["geometric_clicked"] is True
    assert calls == 1
    assert (
        geometric_result["selected_map_source"]
        == "geometric_global_bev"
    )
    assert (
        geometric_result["target_source"]
        == "geometric_global_click"
    )
    assert geometric_result["global_plan"]["source"] == (
        "bev_geometric_astar"
    )
    assert geometric_result["global_plan"]["points"] > 1
    assert geometric_result["target_xyz"][0] > 2.0
    assert geometric_node.hsgm_display_target is not None
    assert geometric_node.selected_panorama_target is None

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

    _, corrected_geometric, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 1.4,
            "geometric_y": 0.5,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.4,
            "reason": "坐标越界",
        },
    )
    assert calls == 2
    assert corrected_geometric["route_source"] == "geometric"
    assert corrected_geometric["geometric_clicked"] is True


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
    node.detected_target = {
        "label": "蓝色塑料瓶",
        "bbox_norm": [0.28, 0.44, 0.30, 0.53],
    }
    node.panorama_detected_box = {
        "label": "蓝色塑料瓶",
        "bbox_norm": [0.28, 0.44, 0.30, 0.53],
    }
    node.detected_target_revision = 3
    node.last_observation_selection = {}
    node.hsgm_display_target = None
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
    assert node.detected_target is None
    assert node.panorama_detected_box is None
    assert node.detected_target_revision == 4
    assert node.panorama_overlay_wake_event.is_set()


def test_external_robot_motion_clears_stale_panorama_box():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.odometry_trajectory = []
    node.motion_samples = deque(
        [(time.monotonic() - 0.9, 0.0, 0.0, 0.0)],
        maxlen=120,
    )
    node.last_odom_monotonic = time.monotonic()
    node.motion_ready = False
    node.is_moving = False
    node.stable_since = 1.0
    node.latest_odom = None
    node.detected_target = {
        "label": "蓝色塑料瓶",
        "bbox_norm": [0.28, 0.44, 0.30, 0.53],
    }
    node.panorama_detected_box = {
        "label": "蓝色塑料瓶",
        "bbox_norm": [0.28, 0.44, 0.30, 0.53],
    }
    node.detected_target_revision = 7
    node.last_observation_selection = {}
    node.hsgm_display_target = None
    node.panorama_overlay_wake_event = threading.Event()
    node.render_hsgm_view = lambda: None
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )
    message = SimpleNamespace(
        header=SimpleNamespace(
            stamp=Time(sec=100, nanosec=0),
        ),
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(
                    x=0.20,
                    y=0.0,
                    z=0.0,
                ),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        ),
    )

    node.odom_callback(message)

    assert node.is_moving is True
    assert node.detected_target is None
    assert node.panorama_detected_box is None
    assert node.detected_target_revision == 8
    assert node.panorama_overlay_wake_event.is_set()


def test_object_search_prompt_requests_metric_distance_estimate():
    node = VlmPixelShadow.__new__(VlmPixelShadow)

    prompt = node.object_search_prompt("蓝色塑料瓶")

    assert '"estimated_distance_m":1.20' in prompt
    assert "不能把框底射线延伸到远处地板" in prompt


def test_parse_object_search_response_requires_consistent_detection():
    negative = parse_object_search_response(
        {
            "object_exists": False,
            "answer": "不存在",
            "confidence": 0.91,
            "reason": "画面中不可见",
            "detected_target": None,
        },
        "饮水机",
    )
    assert negative["object_exists"] is False
    assert negative["answer"] == "不存在"
    assert negative["detected_target"] is None

    positive = parse_object_search_response(
        {
            "object_exists": True,
            "confidence": 0.88,
            "estimated_distance_m": 1.25,
            "reason": "右侧可见",
            "detected_target": {
                "label": "饮水机",
                "confidence": 0.96,
                "bbox_norm": [0.60, 0.25, 0.72, 0.78],
            },
        },
        "饮水机",
    )
    assert positive["object_exists"] is True
    assert positive["answer"] == "存在"
    assert positive["confidence"] == 0.88
    assert positive["detected_target"]["estimated_distance_m"] == 1.25
    assert positive["detected_target"]["bbox_norm"] == [
        0.60,
        0.25,
        0.72,
        0.78,
    ]

    # A negative answer may not also invent a usable box.
    assert parse_object_search_response(
        {
            "object_exists": False,
            "confidence": 0.9,
            "detected_target": {
                "label": "饮水机",
                "confidence": 0.9,
                "bbox_norm": [0.60, 0.25, 0.72, 0.78],
            },
        },
        "饮水机",
    ) is None
    # A requested numbered object cannot silently match another label.
    assert parse_object_search_response(
        {
            "object_exists": True,
            "confidence": 0.9,
            "detected_target": {
                "label": "椅子",
                "confidence": 0.9,
                "bbox_norm": [0.60, 0.25, 0.72, 0.78],
            },
        },
        "编号3的椅子",
    ) is None


class _RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def _new_object_search_node():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        drive=True,
        frame_id="map",
        goal_topic="/move_base_simple/goal",
        panorama_vlm_image_width=96,
        panorama_vlm_jpeg_quality=70,
        panorama_target_min_confidence=0.60,
        panorama_target_standoff_m=1.10,
        panorama_target_min_clearance_m=0.70,
        vlm_jpeg_quality=70,
    )
    node.status_pub = _RecordingPublisher()
    node.marker_pub = _RecordingPublisher()
    node.goal_pub = object()
    node.busy = True
    node.auto_active = False
    node.selection_requested = False
    node.locked_result = None
    node.goal_published = False
    node.pending_rotation = None
    node.pending_backup = None
    node.rotation_active = False
    node.backup_active = False
    node.detected_target = None
    node.detected_target_revision = 0
    node.last_observation_selection = {}
    node.hsgm_display_target = None
    node.bev_display_target = None
    node.selected_panorama_target = None
    node.panorama_overlay_wake_event = threading.Event()
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=200, nanosec=0)
        )
    )
    logs = []
    node.get_logger = lambda: SimpleNamespace(
        info=lambda message: logs.append(("info", message)),
        warning=lambda message: logs.append(("warning", message)),
    )
    node.logs = logs
    return node


def _panorama_snapshot():
    return {
        "image": np.zeros((48, 96, 3), dtype=np.uint8),
        "header": Header(stamp=Time(sec=200, nanosec=0)),
        "age_s": 0.03,
    }


def test_mission_start_always_enters_autonomous_mode():
    node = _new_object_search_node()
    node.selection_mode = "panorama"
    node.instruction_decomposition_instruction = ""
    node.instruction_decomposition_required = None
    node.instruction_tasks = []
    calls = []
    node.start_instruction_decomposition = (
        lambda instruction, then_start_navigation=False: calls.append(
            (instruction, then_start_navigation)
        )
    )

    node.approval_callback(
        SimpleNamespace(
            data=json.dumps(
                {
                    "command": "mission_start",
                    "instruction": "找到白色大门",
                },
                ensure_ascii=False,
            )
        )
    )

    assert node.selection_mode == "agent"
    assert calls == [("找到白色大门", True)]


def test_autonomous_rotation_is_dispatched_without_manual_approval():
    node = _new_object_search_node()
    node.busy = False
    node.auto_active = True
    node.auto_phase = "selecting"
    node.auto_stop_requested = False
    node.auto_action = "none"
    node.auto_action_started_at = 0.0
    node.auto_message = ""
    approved = []
    node.approval_callback = lambda message: (
        approved.append(message.data),
        setattr(node, "rotation_active", True),
    )
    node.publish_auto_status = lambda force=False: None

    started = node.auto_approve_result(
        {
            "ok": True,
            "action": "rotate",
            "walkable": False,
            "rotate_deg": 30.0,
            "approval_required": True,
        }
    )

    assert started is True
    assert approved == ["approve"]
    assert node.auto_action == "rotate"
    assert node.auto_phase == "waiting_motion"
    assert node.rotation_active is True


def test_instruction_decomposition_uses_all_three_core_observations():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        vlm_image_width=64,
        vlm_jpeg_quality=80,
        hsgm_vlm_image_width=64,
        fused_global_map_max_age=3.0,
    )
    header = Header(stamp=Time(sec=100, nanosec=0))
    node.latest_image = np.zeros((32, 64, 3), dtype=np.uint8)
    node.latest_image_header = header
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.5, y=0.5, z=0.0),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        )
    )
    node.odometry_trajectory = []
    node.snapshot_vlm_bev = lambda: {
        "image": np.zeros((64, 64, 3), dtype=np.uint8),
        "header": header,
        "meta": {
            "size": 64,
            "map_rect": [0, 0, 64, 64],
            "robot_x": 0.5,
            "robot_y": 0.5,
            "robot_z": 0.0,
        },
        "candidates": [],
        "semantic_objects": [],
        "local_semantic_objects": [],
        "using_hsgm": True,
        "global_image": np.zeros((64, 64, 3), dtype=np.uint8),
        "global_header": header,
        "global_meta": {
            "size": 64,
            "stamp": 100.0,
            "center_x": 0.5,
            "center_y": 0.5,
            "view_range_m": 12.0,
            "robot_x": 0.5,
            "robot_y": 0.5,
            "robot_z": 0.0,
            "robot_yaw": 0.0,
        },
    }

    def fake_append_panorama(
        images,
        reference_stamp,
        candidates=None,
        **kwargs
    ):
        images.append(
            {
                "label": "IMAGE 4 PANORAMA",
                "jpeg": b"panorama",
            }
        )
        return "全景说明", []

    node.append_vlm_panorama = fake_append_panorama
    with patch(
        "vlm_pixel_shadow.query_json",
        return_value={
            "decompose": False,
            "reason": "单一目标，不需要拆分",
            "subtasks": [],
        },
    ) as query_mock:
        result = node.decompose_instruction("找到白色大门")

    assert result["decompose"] is False
    images = query_mock.call_args[0][2]
    prompt = query_mock.call_args[0][1]
    assert len(images) == 4
    assert "GEOMETRIC GLOBAL BEV" in images[1]["label"]
    assert "SEMANTIC-GEOMETRIC GLOBAL BEV" in images[2]["label"]
    assert images[3]["label"] == "IMAGE 4 PANORAMA"
    assert "几何全局 BEV" in prompt
    assert "几何-语义全局 BEV" in prompt
    assert "由 Agent 根据每一轮" in prompt


def test_subtask_verification_uses_all_three_core_observations():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        vlm_image_width=64,
        vlm_jpeg_quality=80,
        front_wall_stop_distance=0.8,
        front_min_safe_distance=0.45,
    )
    header = Header(stamp=Time(sec=100, nanosec=0))
    subtask = {
        "task": "走到走廊尽头",
        "success": "停稳且前方已到尽头",
        "completed": False,
    }
    node.latest_image = np.zeros((32, 64, 3), dtype=np.uint8)
    node.latest_image_header = header
    node.navigation_instruction = "经过走廊并走到尽头"
    node.subtask_start_pose = (0.0, 0.0, 0.0)
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.5, y=0.0, z=0.0),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        )
    )
    node.instruction_tasks = [subtask]
    node.front_clearance = lambda: {"distance_m": 0.8}
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    node.snapshot_vlm_bev = lambda: {
        "candidates": [],
        "semantic_objects": [],
        "using_hsgm": True,
    }

    def fake_global(
        images,
        snapshot,
        reference_stamp,
        **kwargs
    ):
        images.extend(
            [
                {
                    "label": "IMAGE 2 GEOMETRIC GLOBAL BEV",
                    "jpeg": b"geometry",
                },
                {
                    "label": (
                        "IMAGE 3 SEMANTIC-GEOMETRIC GLOBAL BEV"
                    ),
                    "jpeg": b"semantic",
                },
            ]
        )
        return {
            "geometry_number": 2,
            "semantic_number": 3,
            "panorama_number": 4,
            "prompt_block": "几何图、几何语义图和全景必须联合判断。",
        }

    def fake_panorama(
        images,
        reference_stamp,
        candidates=None,
        **kwargs
    ):
        images.append(
            {
                "label": "IMAGE 4 PANORAMA",
                "jpeg": b"panorama",
            }
        )
        return "全景说明", []

    node.append_autonomous_global_bev_observations = fake_global
    node.append_vlm_panorama = fake_panorama
    with patch(
        "vlm_pixel_shadow.query_json",
        return_value={
            "completed": True,
            "bev_structure_matches": True,
            "target_object_visible": False,
            "confidence": 0.9,
            "reason": "已到走廊尽头",
        },
    ) as query_mock:
        result = node.verify_subtask_completion(0, subtask)

    assert result["completed"] is True
    images = query_mock.call_args[0][2]
    prompt = query_mock.call_args[0][1]
    assert len(images) == 4
    assert "GEOMETRIC GLOBAL BEV" in images[1]["label"]
    assert "SEMANTIC-GEOMETRIC GLOBAL BEV" in images[2]["label"]
    assert "几何图、几何语义图和全景必须联合判断" in prompt
    assert "三者必须相互支持后才能判定完成" in prompt


def test_object_search_not_found_reports_absent_without_goal():
    node = _new_object_search_node()
    node.snapshot_vlm_panorama = lambda reference: _panorama_snapshot()
    node.publish_vlm_reasoning = lambda *args, **kwargs: None
    decision = {
        "object_exists": False,
        "answer": "不存在",
        "object_name": "灭火器",
        "confidence": 0.92,
        "reason": "当前360度画面中未看到灭火器",
        "detected_target": None,
    }

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=decision,
    ) as query_mock:
        node.object_search_worker("灭火器")

    status = json.loads(node.status_pub.messages[-1].data)
    assert query_mock.call_count == 1
    assert len(query_mock.call_args[0][2]) == 1
    assert status["request_kind"] == "object_search"
    assert status["object_search"]["exists"] is False
    assert status["object_search"]["answer"] == "不存在"
    assert status["approval_required"] is False
    assert node.locked_result is None
    assert node.busy is False


def test_object_search_keeps_vlm_box_when_observation_mapping_fails():
    node = _new_object_search_node()
    node.snapshot_vlm_panorama = lambda reference: _panorama_snapshot()
    node.publish_vlm_reasoning = lambda *args, **kwargs: None
    node.panorama_detected_box = None

    def box_but_fail_mapping(decision, snapshot, **_):
        node.panorama_detected_box = {
            "label": "蓝色塑料瓶",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
            "panorama_frame_stamp_ns": 200_000_000_000,
            "tracked": False,
        }
        node.detected_target = None
        node.detected_target_revision = 1
        node.panorama_overlay_wake_event.set()
        return None

    node.update_detected_target_from_decision = box_but_fail_mapping
    decision = {
        "object_exists": True,
        "answer": "存在",
        "object_name": "蓝色塑料瓶",
        "confidence": 0.95,
        "reason": "画面中央偏右可见蓝色塑料瓶",
        "detected_target": {
            "label": "蓝色塑料瓶",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
        },
    }

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=decision,
    ):
        node.object_search_worker("蓝色塑料瓶")

    result = json.loads(node.status_pub.messages[-1].data)
    assert result["ok"] is False
    assert result["walkable"] is False
    assert "并在全景中框出" in result["error"]
    assert node.panorama_detected_box["label"] == "蓝色塑料瓶"
    assert node.detected_target is None
    assert node.locked_result is None
    assert node.goal_published is False
    assert node.busy is False


def test_object_search_reports_near_target_without_approval_or_goal():
    node = _new_object_search_node()
    node.snapshot_vlm_panorama = lambda reference: _panorama_snapshot()
    node.publish_vlm_reasoning = lambda *args, **kwargs: None
    node.panorama_detected_box = None

    def near_target(decision, snapshot, **_):
        node.panorama_detected_box = {
            "label": "蓝色塑料瓶",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
            "panorama_frame_stamp_ns": 200_000_000_000,
            "estimated_distance_m": 0.52,
            "distance_source": "lidar_panorama_bbox",
            "distance_band": "near",
            "near_target": True,
            "tracked": False,
            "world_xyz": [],
        }
        return dict(node.panorama_detected_box)

    node.update_detected_target_from_decision = near_target
    decision = {
        "object_exists": True,
        "answer": "存在",
        "object_name": "蓝色塑料瓶",
        "confidence": 0.95,
        "estimated_distance_m": 0.52,
        "reason": "蓝色塑料瓶就在左前方的桌面上",
        "detected_target": {
            "label": "蓝色塑料瓶",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
            "estimated_distance_m": 0.52,
        },
    }

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=decision,
    ):
        node.object_search_worker("蓝色塑料瓶")

    result = json.loads(node.status_pub.messages[-1].data)
    assert result["ok"] is True
    assert result["found"] is True
    assert result["walkable"] is False
    assert result["approval_required"] is False
    assert result["goal_publishing"] is False
    assert result["current_safe_observation"] is True
    assert result["target_source"] == "near_target_already_observed"
    assert result["target_distance_m"] == 0.52
    assert result["observation_goal"] is None
    assert "当前已处于安全可达观测点" in result["message"]
    assert node.locked_result is None
    assert node.panorama_detected_box["label"] == "蓝色塑料瓶"
    assert node.busy is False


def test_object_search_locks_safe_observation_but_waits_for_approval():
    node = _new_object_search_node()
    node.snapshot_vlm_panorama = lambda reference: _panorama_snapshot()
    node.publish_vlm_reasoning = lambda *args, **kwargs: None
    target = {
        "label": "饮水机",
        "confidence": 0.95,
        "bbox_norm": [0.62, 0.32, 0.66, 0.65],
        "world_xyz": [4.0, 0.0, 0.0],
        "detection_range_m": 4.0,
        "observations": 1,
        "panorama_frame_stamp_ns": 200_000_000_000,
    }
    node.update_detected_target_from_decision = (
        lambda decision, snapshot, **_: target
    )
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        )
    )
    node.snapshot_live_fused_selection = lambda: {
        "ready": True,
        "candidates": [
            {
                "id": 2,
                "forward_m": 2.9,
                "left_m": 0.0,
                "clearance_m": 0.8,
            }
        ],
    }
    node.snapshot_vlm_bev = lambda: {
        "candidates": [],
    }
    decision = {
        "object_exists": True,
        "answer": "存在",
        "object_name": "饮水机",
        "confidence": 0.95,
        "reason": "画面右侧清楚可见饮水机",
        "detected_target": {
            "label": "饮水机",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
        },
    }
    approved_goals = []
    node.publish_goal = lambda result: approved_goals.append(dict(result))

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=decision,
    ):
        node.object_search_worker("饮水机")

    result = json.loads(node.status_pub.messages[-1].data)
    assert result["walkable"] is True
    assert result["approval_required"] is True
    assert result["target_source"] == "safe_observation_waypoint"
    assert result["target_xyz"][:2] == [2.9, 0.0]
    assert result["detected_target"]["world_xyz"] == [4.0, 0.0, 0.0]
    assert result["observation_goal"]["target_world_xyz"][:2] == [
        4.0,
        0.0,
    ]
    assert node.locked_result["request_kind"] == "object_search"
    markers = node.marker_pub.messages[-1].markers
    assert any(
        marker.text == "OBSERVE 饮水机"
        for marker in markers
    )
    assert any(
        marker.text == "OBJECT: 饮水机"
        for marker in markers
    )
    assert approved_goals == []

    node.approval_callback(SimpleNamespace(data="approve"))

    assert len(approved_goals) == 1
    assert approved_goals[0]["target_xyz"][:2] == [2.9, 0.0]
    assert approved_goals[0]["approved"] is True


def test_object_search_without_safe_viewpoint_fails_closed():
    node = _new_object_search_node()
    node.snapshot_vlm_panorama = lambda reference: _panorama_snapshot()
    node.publish_vlm_reasoning = lambda *args, **kwargs: None
    node.update_detected_target_from_decision = (
        lambda decision, snapshot, **_: {
            "label": "饮水机",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
            "world_xyz": [1.2, 0.0, 0.0],
            "detection_range_m": 1.2,
            "observations": 1,
            "panorama_frame_stamp_ns": 200_000_000_000,
        }
    )
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        )
    )
    node.snapshot_live_fused_selection = lambda: {
        "ready": True,
        "candidates": [
            {
                "id": 1,
                "forward_m": 0.7,
                "left_m": 0.0,
                "clearance_m": 0.7,
            },
            {
                "id": 2,
                "forward_m": 1.8,
                "left_m": 0.0,
                "clearance_m": 0.7,
            },
        ],
    }
    node.snapshot_vlm_bev = lambda: {"candidates": []}
    decision = {
        "object_exists": True,
        "confidence": 0.95,
        "reason": "目标就在正前方",
        "detected_target": {
            "label": "饮水机",
            "confidence": 0.95,
            "bbox_norm": [0.62, 0.32, 0.66, 0.65],
        },
    }

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=decision,
    ):
        node.object_search_worker("饮水机")

    result = json.loads(node.status_pub.messages[-1].data)
    assert result["object_search"]["exists"] is True
    assert result["walkable"] is False
    assert result["approval_required"] is False
    assert result["target_source"] == "safe_observation_unavailable"
    assert node.locked_result is None
    assert node.goal_published is False


def test_find_object_command_starts_background_search_only_when_idle():
    node = _new_object_search_node()
    captured = {}

    class FakeThread:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            captured["started"] = True

    node.busy = False
    with patch(
        "vlm_pixel_shadow.threading.Thread",
        FakeThread,
    ):
        node.approval_callback(
            SimpleNamespace(
                data=json.dumps(
                    {
                        "command": "find_object",
                        "object_name": "饮水机",
                    },
                    ensure_ascii=False,
                )
            )
        )

    assert captured["name"] == "vlm-object-search"
    assert captured["args"] == ("饮水机",)
    assert captured["started"] is True
    assert node.busy is True
    searching = json.loads(node.status_pub.messages[-1].data)
    assert searching["request_kind"] == "object_search"
    assert searching["object_search"]["state"] == "searching"
    assert searching["approval_required"] is False

    # A second click cannot start a concurrent VLM request.
    assert node.start_object_search("灭火器") is False
    rejected = json.loads(node.status_pub.messages[-1].data)
    assert rejected["approval_required"] is False
    assert "尚未结束" in rejected["error"]
