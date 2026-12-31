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
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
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
from local_bev_fusion import AstraCandidateStabilizer  # noqa: E402
from panorama_candidates import (  # noqa: E402
    PanoramaCalibration,
    project_body_points_to_panorama,
)
from vlm_pixel_shadow import (  # noqa: E402
    ObservationUnavailableError,
    _load_cjk_label_font,
    VlmPixelShadow,
    apply_transform_to_xyz,
    autonomous_target_completion_status,
    annotate_hsgm_candidate_prefixes,
    annotate_panorama_for_vlm,
    append_odometry_trajectory,
    append_spatial_goal,
    build_agent_exploration_candidates,
    build_bev_global_route_queue,
    choose_safe_observation_candidate,
    decision_requests_rotation,
    extract_autonomous_search_object,
    filter_agent_candidates_with_spatial_memory,
    filter_candidates_by_global_navigation_reachability,
    filter_fused_candidates_with_global_bev,
    filter_world_candidates_by_panorama_road_mask,
    format_agent_geometric_selection_rules,
    format_agent_rotation_policy_prompt,
    format_locked_target_description,
    format_spatial_memory_prompt,
    fused_candidates_to_world,
    global_bev_local_sampling_mask,
    odometry_motion_active,
    parse_agent_candidate_choice,
    parse_agent_geometric_point,
    parse_agent_panorama_road_point,
    parse_instruction_decomposition,
    parse_panorama_target_response,
    parse_panorama_target_detection,
    plan_agent_candidate_global_route,
    return_to_origin_completion_status,
    return_to_origin_request,
    select_exploration_route_decision,
    semantic_target_matches_instruction,
    snap_panorama_point_to_mask,
    stabilize_candidate_robot_pose,
    validate_agent_selection_decision,
)
from vlm_common import query_json  # noqa: E402


def _test_panorama_calibration():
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
    matrix[:3, 3] = [0.050, -0.060, 0.450]
    return PanoramaCalibration(
        width=360,
        height=180,
        forward_column=180.0,
        horizon_row=90.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=matrix,
    )


def _astra_candidate(candidate_id, forward_m, left_m, col, row):
    return {
        "id": candidate_id,
        "label": "g%d" % candidate_id,
        "forward_m": forward_m,
        "left_m": left_m,
        "radius_m": math.hypot(forward_m, left_m),
        "bearing_deg": math.degrees(math.atan2(left_m, forward_m)),
        "fused_bev_pixel": [col, row],
        "fusion_confidence": 0.9,
        "candidate_source": "astra_kmeans",
    }


def test_candidate_pose_anchor_removes_stationary_localization_jitter():
    anchor = stabilize_candidate_robot_pose(
        None,
        (1.0, 2.0, 0.0),
        stationary=True,
    )

    stabilized = stabilize_candidate_robot_pose(
        anchor,
        (1.04, 2.02, math.radians(1.5)),
        stationary=True,
    )
    moved = stabilize_candidate_robot_pose(
        anchor,
        (1.20, 2.02, 0.0),
        stationary=True,
    )
    moving = stabilize_candidate_robot_pose(
        anchor,
        (1.04, 2.02, 0.0),
        stationary=False,
    )

    assert stabilized == anchor
    assert moved[:2] == (1.20, 2.02)
    assert moving[:2] == (1.04, 2.02)


def test_pending_motion_keeps_anchor_until_motion_is_confirmed():
    anchor = (1.0, 2.0, 0.1)
    current = (1.25, 2.0, 0.1)

    pending = stabilize_candidate_robot_pose(
        anchor,
        current,
        stationary=True,
        pending_motion=True,
    )
    confirmed = stabilize_candidate_robot_pose(
        anchor,
        current,
        stationary=False,
        pending_motion=False,
    )

    assert pending == anchor
    assert confirmed == current


def test_global_candidate_filter_rejects_points_off_panorama_road():
    road_mask = np.zeros((20, 20), dtype=bool)
    road_mask[8:13, 8:13] = True
    candidates = [
        {"id": 1, "world_x": 0.0, "world_y": 0.0},
        {"id": 2, "world_x": 8.0, "world_y": 0.0},
    ]
    meta = {
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 20.0,
    }

    kept, summary = filter_world_candidates_by_panorama_road_mask(
        candidates,
        road_mask,
        meta,
        required=True,
    )
    missing, missing_summary = (
        filter_world_candidates_by_panorama_road_mask(
            candidates,
            None,
            meta,
            required=True,
        )
    )

    assert [item["id"] for item in kept] == [1]
    assert summary["checked_count"] == 2
    assert summary["kept_count"] == 1
    assert summary["rejected_count"] == 1
    assert missing == []
    assert missing_summary["reason"] == (
        "required_road_mask_unavailable"
    )


def test_fusion_road_support_mask_uses_current_panorama_road_paint():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        panorama_road_segmentation=True,
        panorama_road_max_mask_age=0.75,
        panorama_camera_height_m=0.45,
        panorama_horizon_fraction=0.5,
        panorama_road_min_range_m=0.35,
        panorama_road_map_sample_width=64,
        distance_frame="body",
    )
    node.panorama_calibration = _test_panorama_calibration()
    road_result = SimpleNamespace(
        mask=np.ones((80, 160), dtype=bool),
        sequence=7,
        source_monotonic=time.monotonic(),
    )
    node.panorama_road_segmenter = SimpleNamespace(
        latest_result=lambda **_kwargs: road_result
    )
    snapshot = {
        "source_stamps": {
            "panorama": 100_000_000_000,
        },
    }
    result = {"lidar_ground_z": -0.45}
    options = {
        "size": 120,
        "range_m": 6.0,
    }
    points = np.asarray(
        [[2.0, 0.0, -0.45]],
        dtype=np.float64,
    )

    with patch(
        "vlm_pixel_shadow.panorama_road_mask_to_local_points",
        return_value=(points, {"reason": ""}),
    ) as project:
        support, summary = (
            node.panorama_road_candidate_support_mask(
                snapshot,
                result,
                options,
            )
        )

    project.assert_called_once()
    assert support is not None
    assert support[20, 60]
    assert summary["available"] is True
    assert summary["road_mask_sequence"] == 7
    assert summary["rasterization"]["points_in_grid"] == 1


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


def test_odometry_motion_uses_sample_time_when_callbacks_are_batched():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.odometry_trajectory = []
    node.motion_samples = deque(maxlen=40)
    node.last_odom_monotonic = 0.0
    node.last_odom_stamp = 0.0
    node.motion_ready = False
    node.is_moving = False
    node.stable_since = 0.0
    node.latest_odom = None
    node.detected_target = None
    node.panorama_detected_box = None
    node.detected_target_revision = 0
    node.last_observation_selection = {}
    node.hsgm_display_target = None
    node.panorama_overlay_wake_event = threading.Event()
    node.render_hsgm_view = lambda: None
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )

    stamps = (2000.0, 2000.2, 2000.4, 2000.6, 2000.8)
    callback_times = (1000.0, 1000.6, 1001.2, 1001.8, 1002.4)
    with patch(
        "vlm_pixel_shadow.time.monotonic",
        side_effect=callback_times,
    ):
        for stamp in stamps:
            sec = int(stamp)
            nanosec = int(round((stamp - sec) * 1e9))
            message = SimpleNamespace(
                header=SimpleNamespace(
                    stamp=Time(sec=sec, nanosec=nanosec),
                ),
                pose=SimpleNamespace(
                    pose=SimpleNamespace(
                        position=SimpleNamespace(
                            x=0.0,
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

    assert node.motion_ready is True
    assert node.is_moving is False
    assert abs(node.stable_since - 2000.8) < 1e-6
    assert abs(node.stable_since_monotonic - 1002.4) < 1e-6


def test_agent_rotation_budget_exhausts_and_resets_after_movement():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        agent_max_consecutive_rotations=1,
        agent_max_consecutive_rotation_deg=120.0,
    )

    def odom_at(x, y):
        return SimpleNamespace(
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=x, y=y, z=0.0)
                )
            )
        )

    node.latest_odom = odom_at(0.0, 0.0)
    node.auto_rotation_anchor = (0.0, 0.0)
    node.auto_rotation_count = 1
    node.auto_rotation_total_deg = 60.0

    policy = node.agent_rotation_policy()
    assert policy["rotation_exhausted"] is True
    assert policy["remaining_rotations"] == 0
    assert policy["consecutive_rotations"] == 1

    node.latest_odom = odom_at(0.36, 0.0)
    moved_policy = node.agent_rotation_policy()
    assert moved_policy["rotation_exhausted"] is False
    assert moved_policy["consecutive_rotations"] == 0
    assert moved_policy["consecutive_rotation_deg"] == 0.0
    assert node.auto_rotation_anchor == (0.36, 0.0)


def test_agent_rotation_prompt_forbids_spinning_after_budget():
    assert decision_requests_rotation({"action": "rotate"})
    assert decision_requests_rotation({"walkable": False})
    assert not decision_requests_rotation(
        {"walkable": False, "action": "backup"}
    )
    assert not decision_requests_rotation(
        {"mission_complete": True, "action": "stop"}
    )

    prompt = format_agent_rotation_policy_prompt(
        {
            "consecutive_rotations": 1,
            "max_consecutive_rotations": 1,
            "consecutive_rotation_deg": 90.0,
            "max_consecutive_rotation_deg": 120.0,
            "rotation_exhausted": True,
        }
    )
    assert "完整 360 度视野" in prompt
    assert "旋转额度已经用完" in prompt
    assert "禁止返回 action=rotate" in prompt
    assert "必须通过移动进入新的区域" in prompt


def test_rotation_fallback_selects_safe_unvisited_map_point():
    robot_pose = (0.0, 0.0, 0.0)
    visited = {
        "id": 1,
        "world_x": 2.5,
        "world_y": 0.0,
        "clearance_m": 0.8,
        "recent_visited_goal_repeat": True,
    }
    geometric = {
        "id": 7,
        "bev_x": 0.70,
        "bev_y": 0.50,
        "world_x": 2.0,
        "world_y": 0.0,
        "clearance_m": 0.9,
    }

    decision = select_exploration_route_decision(
        [visited],
        [],
        robot_pose,
        geometric_candidates=[geometric],
    )

    assert decision["route_source"] == "geometric"
    assert decision["geometric_x"] == 0.70
    assert decision["geometric_y"] == 0.50
    assert decision["action"] == "none"
    assert decision["rotation_limit_fallback"] is True


def test_geometric_exploration_sampler_avoids_recent_history():
    masks = {
        "walkable": np.full((100, 100), 255, dtype=np.uint8),
        "obstacle": np.zeros((100, 100), dtype=np.uint8),
        "unknown": np.zeros((100, 100), dtype=np.uint8),
    }
    meta = {
        "map_rect": [0, 0, 100, 100],
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": 0.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    candidates = build_agent_exploration_candidates(
        masks,
        meta,
        spatial_memory=[
            {"world_x": 2.5, "world_y": 0.0, "world_z": 0.0}
        ],
        min_range_m=0.75,
        max_range_m=4.5,
        repeat_radius_m=1.0,
    )

    assert candidates
    assert all(
        math.hypot(
            candidate["world_x"] - 2.5,
            candidate["world_y"],
        )
        >= 1.099
        for candidate in candidates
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


def test_panorama_distance_prefers_calibrated_floor_over_vlm_guess():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_camera_height_m=0.45,
        panorama_target_max_range_m=15.0,
        panorama_max_age=3.0,
    )
    node.latest_cloud = None
    node.latest_cloud_header = None
    node.latest_fused_ground_height_m = -0.45
    node.panorama_camera_height_m = 0.45
    node.panorama_detected_box = None
    node.candidate_panorama_calibration = lambda: object()
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda *_: None,
    )
    snapshot = {
        "image": np.zeros((50, 100, 3), dtype=np.uint8),
        "header": Header(stamp=Time(sec=100, nanosec=0)),
    }
    detection = {
        "bbox_norm": [0.52, 0.46, 0.54, 0.59],
        "estimated_distance_m": 2.5,
    }

    with patch(
        "vlm_pixel_shadow.panorama_bbox_to_local_ground",
        return_value=np.asarray([0.96, 0.0, -0.45]),
    ):
        estimate = node.estimate_panorama_target_distance(
            detection,
            snapshot,
        )

    assert estimate["distance_m"] == 0.96
    assert estimate["source"] == "calibrated_panorama_floor"
    assert estimate["metric_verified"] is True
    assert estimate["vlm_estimated_distance_m"] == 2.5


def test_panorama_distance_prefers_lidar_and_records_floor_check():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_camera_height_m=0.45,
        panorama_target_max_range_m=15.0,
        panorama_max_age=3.0,
        fused_cloud_coordinate_frame="body",
        distance_frame="base",
    )
    node.latest_cloud = object()
    node.latest_cloud_header = Header(
        stamp=Time(sec=100, nanosec=0),
    )
    node.latest_cloud_header.frame_id = "body"
    node.latest_odom = None
    node.latest_fused_ground_height_m = -0.45
    node.panorama_detected_box = None
    node.candidate_panorama_calibration = lambda: object()
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda *_: None,
    )
    snapshot = {
        "image": np.zeros((50, 100, 3), dtype=np.uint8),
        "header": Header(stamp=Time(sec=100, nanosec=0)),
    }
    detection = {
        "bbox_norm": [0.52, 0.46, 0.54, 0.59],
        "estimated_distance_m": 2.5,
    }

    with patch(
        "vlm_pixel_shadow.panorama_bbox_to_local_ground",
        return_value=np.asarray([2.8, 0.0, -0.45]),
    ), patch(
        "vlm_pixel_shadow.pointcloud_xyz",
        return_value=np.zeros((4, 3), dtype=np.float64),
    ), patch(
        "vlm_pixel_shadow.estimate_panorama_bbox_lidar_range",
        return_value={
            "distance_m": 1.05,
            "source": "lidar_panorama_bbox",
            "point_count": 20,
            "cluster_point_count": 12,
        },
    ):
        estimate = node.estimate_panorama_target_distance(
            detection,
            snapshot,
        )

    assert estimate["distance_m"] == 1.05
    assert estimate["source"] == "lidar_panorama_bbox"
    assert estimate["metric_verified"] is True
    assert estimate["floor_lidar_difference_m"] == 1.75


def test_panorama_vlm_distance_without_metric_evidence_is_marked_unverified():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_camera_height_m=0.45,
        panorama_target_max_range_m=15.0,
        panorama_max_age=3.0,
    )
    node.latest_cloud = None
    node.latest_cloud_header = None
    node.latest_fused_ground_height_m = -0.45
    node.panorama_detected_box = None
    node.candidate_panorama_calibration = lambda: None
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda *_: None,
    )
    snapshot = {
        "image": np.zeros((50, 100, 3), dtype=np.uint8),
        "header": Header(stamp=Time(sec=100, nanosec=0)),
    }

    estimate = node.estimate_panorama_target_distance(
        {
            "bbox_norm": [0.52, 0.46, 0.54, 0.59],
            "estimated_distance_m": 2.5,
        },
        snapshot,
    )

    assert estimate["distance_m"] == 2.5
    assert estimate["source"] == "vlm_estimated"
    assert estimate["metric_verified"] is False


def test_autonomous_target_completion_uses_semantic_target_and_distance():
    near = autonomous_target_completion_status(
        {
            "label": "饮水机",
            "confidence": 0.92,
            "estimated_distance_m": 1.35,
            "distance_source": "lidar_panorama_bbox",
        },
        near_distance_m=2.0,
        min_confidence=0.60,
    )
    assert near["complete"] is True
    assert near["distance_m"] == 1.35
    assert near["label"] == "饮水机"
    assert near["reason"] == "target_already_in_safe_observation_range"

    observed_indoor = autonomous_target_completion_status(
        {
            "label": "饮水机",
            "confidence": 0.95,
            "estimated_distance_m": 3.5,
            "distance_source": "vlm_estimated",
        }
    )
    assert observed_indoor["complete"] is True
    assert observed_indoor["distance_m"] == 3.5

    far = autonomous_target_completion_status(
        {
            "label": "饮水机",
            "confidence": 0.92,
            "detection_range_m": 4.4,
        }
    )
    assert far["complete"] is False
    assert far["reason"] == "target_outside_observation_distance"

    low_confidence = autonomous_target_completion_status(
        {
            "label": "饮水机",
            "confidence": 0.45,
            "estimated_distance_m": 1.0,
        }
    )
    assert low_confidence["complete"] is False
    assert low_confidence["reason"] == "confidence_below_threshold"

    no_distance = autonomous_target_completion_status(
        {
            "label": "饮水机",
            "confidence": 0.95,
        }
    )
    assert no_distance["complete"] is False
    assert no_distance["reason"] == "distance_unavailable"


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
    radar_markers = [
        marker
        for marker in markers
        if marker.ns == "vlm_radar_map_selected_point"
        and marker.action == marker.ADD
    ]
    assert len(radar_markers) == 5
    radar_disk = next(
        marker for marker in radar_markers if marker.id == 0
    )
    assert radar_disk.pose.position.x == 2.9
    assert radar_disk.pose.position.y == 0.0
    assert result["radar_map_target_xyz"] == [2.9, 0.0, 0.0]
    assert result["radar_map_target_source"] == "selected_target_z"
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
    node.panorama_calibration = _test_panorama_calibration()
    node.panorama_calibration_error = ""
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
    assert "青色带数字圆点" in rule
    assert "K-means++" in rule
    assert "candidate_id" in rule
    assert "cyan numbered circles" in query_images[2]["label"]
    assert "K-means++" in query_images[2]["label"]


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
    node.panorama_calibration = _test_panorama_calibration()
    node.panorama_calibration_error = ""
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


def test_live_overlay_publishes_each_panorama_stamp_at_most_twice():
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
    node.latest_panorama_candidates = []
    node.panorama_candidate_revision = ("test", 1)
    node.selected_panorama_target = None
    node.detected_target_revision = 0
    node.detected_target_boxes_for_panorama = lambda *args, **kwargs: []
    published = []
    node.panorama_candidate_overlay_pub = SimpleNamespace(
        publish=published.append
    )

    assert node.publish_panorama_candidate_overlay() is True
    node.detected_target_revision = 1
    assert node.publish_panorama_candidate_overlay() is True
    node.detected_target_revision = 2
    assert node.publish_panorama_candidate_overlay() is False
    assert node.publish_panorama_candidate_overlay(force=True) is True
    assert len(published) == 3


def test_panorama_overlay_worker_only_repaints_cached_state():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        panorama_candidate_overlay_interval=0.05,
    )
    node.panorama_overlay_stop_event = threading.Event()
    node.panorama_overlay_wake_event = threading.Event()
    node.panorama_overlay_wake_event.set()
    calls = []

    def publish_overlay():
        calls.append("overlay")
        node.panorama_overlay_stop_event.set()
        return True

    node.publish_panorama_candidate_overlay = publish_overlay
    node.refresh_panorama_candidates = lambda: calls.append("fusion")
    node.publish_fused_local_bev = lambda: calls.append("fused_bev")
    node.render_hsgm_view = lambda: calls.append("hsgm")

    node.panorama_overlay_worker()

    assert calls == ["overlay"]


def test_panorama_fusion_worker_is_separate_from_display_publish():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        panorama_fusion_refresh_interval=0.05,
    )
    node.panorama_overlay_stop_event = threading.Event()
    node.panorama_overlay_wake_event = threading.Event()
    calls = []
    node.refresh_panorama_candidates = (
        lambda: calls.append("refresh")
    )
    node.publish_fused_local_bev = (
        lambda: calls.append("fused_bev")
    )

    def render_hsgm():
        calls.append("hsgm")
        node.panorama_overlay_stop_event.set()

    node.render_hsgm_view = render_hsgm
    node.publish_panorama_candidate_overlay = (
        lambda: calls.append("overlay")
    )

    node.panorama_fusion_worker()

    assert calls == ["refresh", "fused_bev", "hsgm"]
    assert node.panorama_overlay_wake_event.is_set()


def test_panorama_compressed_callback_wakes_display_worker():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.panorama_overlay_wake_event = threading.Event()
    header = Header(
        frame_id="go2_panorama_optical_frame",
        stamp=Time(sec=100, nanosec=0),
    )

    node.panorama_compressed_callback(
        SimpleNamespace(data=b"jpeg", header=header)
    )

    assert node.latest_panorama_compressed == b"jpeg"
    assert node.latest_panorama_compressed_header is header
    assert node.panorama_overlay_wake_event.is_set()


def test_live_overlay_reprojects_stationary_anchor_for_stability_window():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_candidate_overlay_width=256,
        panorama_camera_height_m=0.45,
        panorama_horizon_fraction=0.5,
        panorama_forward_offset_deg=0.0,
        fused_source_max_age=0.85,
        fused_stability_hold_seconds=8.0,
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
            "forward_m": 2.0,
            "left_m": 0.0,
            "radius_m": 2.0,
            "bearing_deg": 0.0,
            "panorama_frame_stamp_ns": 99_000_000_000,
        }
    ]
    node.panorama_candidate_revision = ("test", 1)
    node.motion_ready = True
    node.is_moving = False
    node.latest_fused_candidate_monotonic = time.monotonic() - 3.0
    published = []
    node.panorama_candidate_overlay_pub = SimpleNamespace(
        publish=published.append
    )
    projected_counts = []
    annotated_counts = []

    def record_projection(candidates, *args, **kwargs):
        projected_counts.append(len(candidates))
        return [
            dict(
                item,
                panorama_pixel=[10, 10],
            )
            for item in candidates
        ]

    def record_annotation(
        image,
        stamp,
        age_s,
        candidates=None,
        *args,
        **kwargs
    ):
        annotated_counts.append(len(candidates or []))
        return image.copy()

    with patch(
        "vlm_pixel_shadow.project_panorama_candidates",
        side_effect=record_projection,
    ), patch(
        "vlm_pixel_shadow.annotate_panorama_for_vlm",
        side_effect=record_annotation,
    ):
        assert node.publish_panorama_candidate_overlay() is True

        # The same stationary anchor remains current through the stability
        # window, then fails closed instead of becoming an unbounded overlay.
        node.latest_panorama_compressed_header = Header(
            frame_id="go2_panorama_optical_frame",
            stamp=Time(sec=101, nanosec=0),
        )
        node.latest_fused_candidate_monotonic = time.monotonic() - 8.1
        assert node.publish_panorama_candidate_overlay() is True

    assert projected_counts == [1]
    assert annotated_counts == [1, 0]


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


def test_stationary_candidate_anchors_hold_across_short_source_gap():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_stability_hold_seconds=8.0,
    )
    node.motion_ready = True
    node.is_moving = False
    node.latest_panorama_candidates = []
    node.latest_fused_global_candidates = []
    node.latest_fused_candidate_monotonic = 0.0
    node.latest_fused_candidate_stability = {}
    node.panorama_candidate_revision = None
    node.latest_fused_local_bev_image = None
    node.latest_fused_local_bev_header = None
    node.latest_fused_ground_height_m = None
    node.fused_local_bev_revision = None
    header = Header(stamp=Time(sec=100, nanosec=0))
    panorama = np.zeros((24, 48, 3), dtype=np.uint8)
    fused = np.zeros((32, 32, 3), dtype=np.uint8)

    def snapshot(ready, sequence):
        return {
            "ready": ready,
            "missing_sources": [] if ready else ["lidar_stale"],
            "panorama_image": panorama,
            "panorama_header": header,
            "robot_pose": (0.0, 0.0, 0.0),
            "source_key": ("source-gap", sequence),
            "source_stamps": {
                "panorama": 100_000_000_000,
            },
            "ages_s": {"panorama": 0.0},
        }

    snapshots = iter(
        [
            snapshot(True, 1),
            snapshot(False, 2),
            snapshot(False, 3),
        ]
    )
    node.snapshot_live_fusion_sources = lambda: next(snapshots)

    def fake_build(current_snapshot):
        ready = bool(current_snapshot["ready"])
        candidates = (
            [
                {
                    "id": 4,
                    "forward_m": 2.0,
                    "left_m": 0.5,
                    "panorama_frame_stamp_ns": (
                        100_000_000_000
                    ),
                }
            ]
            if ready
            else []
        )
        result = {
            "ready": ready,
            "image": fused,
            "missing_sources": list(
                current_snapshot["missing_sources"]
            ),
            "candidate_stability": (
                {
                    "mode": "stationary_anchor_tracks",
                    "active_count": 1,
                }
                if ready
                else {}
            ),
        }
        return (
            result,
            candidates,
            "current fusion" if ready else "fusion unavailable",
            ("revision", int(
                current_snapshot["source_key"][1]
            )),
            {
                "ready": ready,
                "candidate_count": len(candidates),
            },
        )

    node.build_fusion_outputs_from_snapshot = fake_build

    first = node.snapshot_live_fused_selection()
    first_timestamp = node.latest_fused_candidate_monotonic
    first_revision = node.panorama_candidate_revision
    held = node.snapshot_live_fused_selection()

    assert first["candidates"][0]["id"] == 4
    assert held["candidates"][0]["id"] == 4
    assert held["candidates"][0]["fusion_source_hold"] is True
    assert node.latest_fused_candidate_monotonic == first_timestamp
    assert node.panorama_candidate_revision == first_revision
    assert held["meta"]["candidate_stability"][
        "source_hold"
    ] is True

    # The hold uses the original successful snapshot timestamp and expires
    # at the same stability deadline instead of caching a stale point forever.
    node.latest_fused_candidate_monotonic = (
        time.monotonic() - 8.1
    )
    expired = node.snapshot_live_fused_selection()
    assert expired["candidates"] == []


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
    assert node.hsgm_display_target is None
    assert node.selected_panorama_target is None
    assert node.panorama_overlay_wake_event.is_set()
    assert warnings and "未发布导航目标" in warnings[0]


def test_autonomous_target_is_replaced_by_globally_planned_observation():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        hsgm_output_size=128,
        global_plan_robot_radius_m=0.12,
        panorama_target_standoff_m=1.1,
        panorama_target_min_clearance_m=0.7,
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
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    selected = {
        "id": 2,
        "world_x": 2.9,
        "world_y": 0.0,
        "observation_goal": True,
        "observation_world_xy": [2.9, 0.0],
        "observation_target_distance_m": 1.1,
        "clearance_m": 0.8,
    }
    diagnostics = {
        "reason": "safe_observation_candidate",
        "standoff_m": 1.1,
    }
    node.select_object_observation_candidate = MagicMock(
        return_value=(
            selected,
            diagnostics,
            "fused_local_bev",
        )
    )
    node.snapshot_global_bev_safety_geometry = MagicMock(
        return_value=(
            np.zeros((32, 32, 3), dtype=np.uint8),
            {
                "center_x": 0.0,
                "center_y": 0.0,
                "view_range_m": 10.0,
                "robot_x": 0.0,
                "robot_y": 0.0,
                "robot_yaw": 0.0,
            },
        )
    )
    planned = {
        "world_x": 2.9,
        "world_y": 0.0,
        "world_z": 0.0,
        "global_plan_waypoints": [[0.0, 0.0], [2.9, 0.0]],
        "global_plan_points": 2,
        "global_plan_waypoint_count": 2,
        "global_plan_length_m": 2.9,
        "global_plan_message": "ok",
    }
    result = {
        "ok": True,
        "walkable": True,
        "action": "none",
        "agent_mode": True,
        "route_source": "geometric",
        "candidate_id": 1,
        "target_xyz": [3.8, 0.0, 0.0],
        "target_source": "geometric_global_click",
        "target_distance_m": 3.8,
        "detected_target": {
            "label": "饮水机",
            "confidence": 0.95,
            "bbox_norm": [0.2, 0.2, 0.4, 0.6],
            "world_xyz": [4.0, 0.0, 0.0],
        },
    }

    with patch(
        "vlm_pixel_shadow.render_hsgm_base",
        return_value=(None, {"map_rect": [0, 0, 64, 0]}, {}),
    ), patch(
        "vlm_pixel_shadow.plan_agent_candidate_global_route",
        return_value=(planned, ""),
    ) as planner, patch(
        "vlm_pixel_shadow.world_to_hsgm_pixel",
        return_value=(12, 20),
    ):
        prepared = node.prepare_autonomous_safe_observation(
            result
        )

    assert prepared["target_xyz"] == [2.9, 0.0, 0.0]
    assert prepared["target_source"] == "safe_observation_waypoint"
    assert prepared["selected_map_source"] == "fused_local_bev"
    assert prepared["vlm_route_source"] == "geometric"
    assert prepared["candidate_id"] == 2
    assert prepared["target_distance_m"] == 2.9
    assert prepared["detected_target_distance_m"] == 4.0
    assert prepared["observation_goal"]["target_label"] == "饮水机"
    assert prepared["observation_goal"]["standoff_m"] == 1.1
    assert prepared["global_plan"]["waypoints"] == 2
    assert prepared["safe_observation_replacement"][
        "original_target_xyz"
    ] == [3.8, 0.0, 0.0]
    planner.assert_called_once()
    assert planner.call_args[0][0] == {
        "world_x": 2.9,
        "world_y": 0.0,
    }


def test_autonomous_target_without_safe_observation_fails_closed():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_target_standoff_m=1.1,
        panorama_target_min_clearance_m=0.7,
    )
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=2.0, y=0.0, z=0.0),
                orientation=SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    w=1.0,
                ),
            )
        )
    )
    node.bev_display_target = (9.0, 9.0)
    node.hsgm_display_target = (9.0, 9.0)
    node.selected_panorama_target = {"candidate_id": 99}
    node.last_observation_selection = {}
    node.panorama_overlay_wake_event = threading.Event()
    warnings = []
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda message: warnings.append(message),
        info=lambda *_: None,
    )
    node.select_object_observation_candidate = MagicMock(
        return_value=(
            None,
            {
                "available": False,
                "reason": "no_safe_observation_candidate",
                "sources": {},
            },
            "",
        )
    )
    result = {
        "ok": True,
        "walkable": True,
        "action": "none",
        "agent_mode": True,
        "candidate_id": 1,
        "target_xyz": [0.5, 0.0, 0.0],
        "target_source": "geometric_global_click",
        "detected_target": {
            "label": "饮水机",
            "confidence": 0.95,
            "bbox_norm": [0.2, 0.2, 0.4, 0.6],
            "world_xyz": [0.0, 0.0, 0.0],
        },
    }

    prepared = node.prepare_autonomous_safe_observation(result)

    assert prepared["ok"] is True
    assert prepared["walkable"] is False
    assert prepared["action"] == "none"
    assert prepared["target_source"] == "safe_observation_unavailable"
    assert prepared["observation_goal"] is None
    assert prepared["detected_target"]["label"] == "饮水机"
    assert warnings and "未发布导航目标" in warnings[0]


def test_agent_choice_parser_normalizes_source_and_prefixed_id():
    assert parse_agent_candidate_choice(
        {"route_source": "GEOMETRIC_FRONTIER", "candidate_id": "F3"}
    ) == ("frontier", 3)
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
        {"route_source": "frontier", "candidate_id": "P3"}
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


def test_panorama_road_point_parser_and_road_mask_snap():
    assert parse_agent_candidate_choice(
        {
            "route_source": "panorama_road",
            "panorama_x": 0.53,
            "panorama_y": 0.66,
        }
    ) == ("panorama_road", None)
    assert parse_agent_panorama_road_point(
        {
            "panorama_road_point": [0.53, 0.66],
        }
    ) == ((0.53, 0.66), "")
    point, error = parse_agent_panorama_road_point(
        {"panorama_x": 1.1, "panorama_y": 0.5}
    )
    assert point is None
    assert error == "panorama_coordinates_out_of_image"

    mask = np.zeros((100, 200), dtype=bool)
    mask[55:70, 95:110] = True
    snapped, diagnostics = snap_panorama_point_to_mask(
        mask,
        0.46,
        0.60,
        max_snap_norm=0.08,
    )
    assert snapped is not None
    assert diagnostics["snapped"] is True
    assert mask[
        int(round(snapped[1] * 99)),
        int(round(snapped[0] * 199)),
    ]


def test_panorama_road_candidate_maps_through_calibration_and_bev():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_vlm_image_width=360,
        panorama_road_min_range_m=0.35,
        geometric_click_min_range_m=0.35,
        geometric_click_max_range_m=5.5,
        geometric_click_clearance_m=0.28,
        geometric_click_semantic_clearance_m=0.50,
        geometric_click_snap_max_m=1.25,
        global_plan_robot_radius_m=0.12,
        frame_id="world",
        distance_frame="body",
    )
    node.panorama_calibration = _test_panorama_calibration()
    node.latest_fused_ground_height_m = -0.45
    node.panorama_road_mask_for_frame = lambda *_args, **_kwargs: (
        (_ for _ in ()).throw(
            AssertionError("captured VLM mask must be reused")
        )
    )
    header = Header(stamp=Time(sec=100, nanosec=0))
    body_point = np.array([2.35, -0.72, -0.45])
    u, v, valid = project_body_points_to_panorama(
        node.panorama_calibration,
        body_point.reshape(1, 3),
        360,
        180,
    )
    assert bool(valid[0])
    panorama_x = float(u[0] / 360.0)
    panorama_y = float(v[0] / 179.0)
    snapshot = {
        "image": np.zeros((180, 360, 3), dtype=np.uint8),
        "header": header,
        "age_s": 0.05,
    }
    road_mask = np.zeros((180, 360), dtype=bool)
    pixel_x = int(round(panorama_x * 359))
    pixel_y = int(round(panorama_y * 179))
    road_mask[
        pixel_y - 3 : pixel_y + 4,
        pixel_x - 3 : pixel_x + 4,
    ] = True

    def fake_world_mapping(forward, left, stamp, max_distance_m=None):
        assert abs(float(forward) - 2.35) < 0.02
        assert abs(float(left) + 0.72) < 0.02
        return np.array([float(forward), float(left), 0.0]), {
            "panorama_forward_m": round(float(forward), 3),
            "panorama_left_m": round(float(left), 3),
            "tf_latest": False,
            "ground_source": "ground_plane",
            "robot_origin": [0.0, 0.0, 0.0],
            "target_distance_m": round(
                math.hypot(float(forward), float(left)),
                3,
            ),
        }

    node.panorama_target_to_world = fake_world_mapping
    masks = {
        "walkable": np.ones((100, 100), dtype=np.uint8) * 255,
        "obstacle": np.zeros((100, 100), dtype=np.uint8),
        "unknown": np.zeros((100, 100), dtype=np.uint8),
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
    candidate, error = node.resolve_panorama_road_candidate(
        {
            "route_source": "panorama_road",
            "panorama_x": panorama_x,
            "panorama_y": panorama_y,
        },
        snapshot,
        masks,
        layout,
        [],
        road_mask_override=road_mask,
    )

    assert error == ""
    assert candidate is not None
    assert candidate["candidate_source"] == "panorama_road_point"
    assert candidate["panorama_geometric_mapping"]["source"] == (
        "calibrated_panorama_ray_ground"
    )
    assert (
        candidate["panorama_geometric_mapping"]["mapping_error_m"]
        < 0.25
    )
    assert candidate["global_plan_waypoints"]


def test_panorama_road_candidate_uses_fused_candidate_anchor_alignment():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_vlm_image_width=360,
        panorama_road_min_range_m=0.35,
        panorama_road_anchor_bandwidth_m=2.5,
        panorama_road_anchor_max_residual_m=1.5,
        panorama_road_anchor_max_correction_m=0.9,
        panorama_road_anchor_min_count=1,
        geometric_click_min_range_m=0.35,
        geometric_click_max_range_m=5.5,
        geometric_click_clearance_m=0.28,
        geometric_click_semantic_clearance_m=0.50,
        geometric_click_snap_max_m=1.25,
        global_plan_robot_radius_m=0.12,
        frame_id="world",
        distance_frame="body",
    )
    node.panorama_calibration = _test_panorama_calibration()
    # A ten-centimetre ground-height error creates the same kind of mapping
    # drift as a slightly stale ground estimate in the live stack.
    node.latest_fused_ground_height_m = -0.35
    node.panorama_road_mask_for_frame = lambda *_args, **_kwargs: (
        (_ for _ in ()).throw(
            AssertionError("captured VLM mask must be reused")
        )
    )
    header = Header(stamp=Time(sec=100, nanosec=0))
    selected_true = np.array([2.35, -0.72], dtype=np.float64)
    selected_u, selected_v, valid = project_body_points_to_panorama(
        node.panorama_calibration,
        np.array([selected_true[0], selected_true[1], -0.45]).reshape(
            1, 3
        ),
        360,
        180,
    )
    assert bool(valid[0])
    panorama_x = float(selected_u[0] / 360.0)
    panorama_y = float(selected_v[0] / 179.0)
    snapshot = {
        "image": np.zeros((180, 360, 3), dtype=np.uint8),
        "header": header,
        "age_s": 0.05,
    }
    road_mask = np.zeros((180, 360), dtype=bool)
    pixel_x = int(round(panorama_x * 359))
    pixel_y = int(round(panorama_y * 179))
    road_mask[
        pixel_y - 3 : pixel_y + 4,
        pixel_x - 3 : pixel_x + 4,
    ] = True

    alignment_candidates = []
    for candidate_id, point in enumerate(
        (
            (2.15, -0.20),
            (2.05, -1.10),
            (1.15, 0.25),
        ),
        start=1,
    ):
        u, v, anchor_valid = project_body_points_to_panorama(
            node.panorama_calibration,
            np.array([point[0], point[1], -0.45]).reshape(1, 3),
            360,
            180,
        )
        assert bool(anchor_valid[0])
        alignment_candidates.append(
            {
                "id": candidate_id,
                "candidate_source": "astra_kmeans",
                "fusion_confidence": 0.95,
                "forward_m": point[0],
                "left_m": point[1],
                "local_z_m": -0.45,
                "panorama_x": float(u[0] / 360.0),
                "panorama_y": float(v[0] / 179.0),
            }
        )

    def fake_world_mapping(
        forward,
        left,
        stamp,
        max_distance_m=None,
    ):
        return np.array([float(forward), float(left), 0.0]), {
            "panorama_forward_m": round(float(forward), 3),
            "panorama_left_m": round(float(left), 3),
            "tf_latest": False,
            "ground_source": "ground_plane",
            "robot_origin": [0.0, 0.0, 0.0],
            "target_distance_m": round(
                math.hypot(float(forward), float(left)),
                3,
            ),
        }

    node.panorama_target_to_world = fake_world_mapping
    masks = {
        "walkable": np.ones((100, 100), dtype=np.uint8) * 255,
        "obstacle": np.zeros((100, 100), dtype=np.uint8),
        "unknown": np.zeros((100, 100), dtype=np.uint8),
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
    candidate, error = node.resolve_panorama_road_candidate(
        {
            "route_source": "panorama_road",
            "panorama_x": panorama_x,
            "panorama_y": panorama_y,
        },
        snapshot,
        masks,
        layout,
        [],
        road_mask_override=road_mask,
        alignment_candidates=alignment_candidates,
    )

    assert error == ""
    assert candidate is not None
    alignment = candidate["panorama_candidate_alignment"]
    assert alignment["used_anchor_count"] == 3
    assert alignment["used_candidate_ids"] == [1, 2, 3]
    assert alignment["reason"] == "aligned_with_fused_candidates"
    raw_xy = np.asarray(alignment["raw_local_xy"], dtype=np.float64)
    aligned_xy = np.asarray(
        alignment["corrected_local_xy"],
        dtype=np.float64,
    )
    assert np.linalg.norm(aligned_xy - selected_true) < np.linalg.norm(
        raw_xy - selected_true
    )
    assert candidate["forward_m"] == pytest.approx(
        aligned_xy[0],
        abs=2e-3,
    )
    assert candidate["left_m"] == pytest.approx(
        aligned_xy[1],
        abs=2e-3,
    )


def test_front_camera_query_overlay_uses_shared_candidate_ids():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(frame_id="world")
    identity_transform = SimpleNamespace(
        transform=SimpleNamespace(
            rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        )
    )
    node.tf_buffer = SimpleNamespace(
        lookup_transform=lambda *_args, **_kwargs: identity_transform
    )
    header = Header(
        stamp=Time(sec=100, nanosec=0),
        frame_id="front_camera",
    )
    camera_info = SimpleNamespace(
        header=Header(frame_id="front_camera"),
        width=100,
        height=50,
        k=[50.0, 0.0, 50.0, 0.0, 50.0, 25.0, 0.0, 0.0, 1.0],
        d=[0.0, 0.0, 0.0, 0.0],
    )
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    annotated, visible = node.annotate_front_camera_candidates(
        image,
        header,
        camera_info,
        [
            {
                "id": 7,
                "world_x": 0.0,
                "world_y": 0.0,
                "world_z": 2.0,
            },
            {
                "id": 8,
                "world_x": 0.0,
                "world_y": 0.0,
                "world_z": -2.0,
            },
        ],
    )

    assert visible == 1
    assert np.any(annotated != image)
    assert np.any(annotated[16:35, 41:60] != 0)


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


def test_agent_selection_is_fixed_to_geometry_map():
    (
        geometric_rule,
        geometric_json,
        geometric_note,
    ) = format_agent_geometric_selection_rules()
    assert "固定使用几何地图选点" in geometric_rule
    assert 'route_source="geometric"' in geometric_rule
    assert 'route_source="panorama_road"' in geometric_rule
    assert '"route_source":"panorama_road"' in geometric_json
    assert (
        "青色 P# 仅用于核对，不要作为常规离散候选目标"
        in geometric_note
    )
    assert 'route_source=frontier' in geometric_note
    assert 'candidate_id="F#"' in geometric_note

    rejected_candidate = validate_agent_selection_decision(
        {"route_source": "panorama", "candidate_id": 1},
        [{"id": 1, "world_x": 1.0, "world_y": 0.0}],
        [],
        None,
        None,
        [],
    )
    assert rejected_candidate["error"].startswith(
        "自主导航固定使用几何地图选点"
    )

    accepted_candidate = validate_agent_selection_decision(
        {"route_source": "frontier", "candidate_id": "F1"},
        [{"id": 1, "world_x": 1.0, "world_y": 0.0}],
        [],
        None,
        None,
        [],
    )
    assert accepted_candidate["error"] == ""


def test_agent_geometric_choice_snaps_edge_click_on_connected_road():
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
            "geometric_x": 0.0,
            "geometric_y": 0.50,
        },
        [],
        [],
        masks,
        layout,
        [],
        geometric_snap_max_m=1.0,
    )

    assert result["error"] == ""
    assert result["candidate"]["geometric_clearance_snapped"] is True
    assert result["candidate"]["clearance_m"] >= 0.28
    assert result["candidate"]["global_plan_waypoints"]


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


def test_bev_global_route_queue_merges_dense_straight_points():
    queue = build_bev_global_route_queue(
        [
            (0.5, 0.0),
            (1.0, 0.0),
            (1.5, 0.0),
            (2.0, 0.0),
        ],
        current_xy=(0.0, 0.0),
        final_xy=(2.0, 0.0),
    )

    assert queue == [(0.5, 0.0), (1.5, 0.0), (2.0, 0.0)]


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


def test_autonomous_geometry_uses_clean_safety_image_for_robot_pose():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        hsgm_output_size=256,
        hsgm_vlm_image_width=64,
        panorama_road_map_opacity=0.38,
        fused_global_map_max_age=3.0,
    )
    node.latest_odom = None
    node.odometry_trajectory = []
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )
    node._encode_vlm_image = lambda *_args: b"encoded"

    header = Header(stamp=Time(sec=100, nanosec=0))
    safety_image = np.full(
        (64, 64, 3),
        (24, 24, 26),
        dtype=np.uint8,
    )
    safety_image[6:58, 4:32] = (120, 170, 105)
    safety_image[6:58, 40:60] = (120, 170, 105)
    display_image = safety_image.copy()
    # Display annotations must never become A* occupancy evidence.
    display_image[24:40, 16:32] = (255, 0, 255)
    global_meta = {
        "size": 64,
        "stamp": 100.0,
        "center_x": 2.0,
        "center_y": 1.0,
        "view_range_m": 12.0,
        "robot_x": 0.5,
        "robot_y": 0.5,
        "robot_z": 0.0,
        "robot_yaw": 0.0,
    }
    snapshot = {
        "header": header,
        "global_image": display_image,
        "global_header": header,
        "global_safety_image": safety_image,
        "global_safety_header": header,
        "global_meta": global_meta,
        "semantic_objects": [],
        "geometric_candidates": [
            {
                "id": 1,
                "world_x": -0.19,
                "world_y": 0.52,
                "world_z": 0.0,
            },
            {
                "id": 2,
                "world_x": 5.52,
                "world_y": 0.52,
                "world_z": 0.0,
            },
        ],
        "panorama_road_mask": None,
        "panorama_road_projection": {},
    }

    observation = node.append_autonomous_global_bev_observations(
        [],
        snapshot,
        header.stamp,
        panorama_candidates=None,
        robot_pose=(0.5, 0.5, 0.0),
    )

    geometric_meta = observation["geometric_meta"]
    masks = observation["geometric_masks"]
    _, _, map_size, _ = geometric_meta["map_rect"]
    robot_x = round(
        (
            0.5
            + (
                global_meta["robot_x"]
                - global_meta["center_x"]
            )
            / global_meta["view_range_m"]
        )
        * (map_size - 1)
    )
    robot_y = round(
        (
            0.5
            - (
                global_meta["robot_y"]
                - global_meta["center_y"]
            )
            / global_meta["view_range_m"]
        )
        * (map_size - 1)
    )
    assert geometric_meta["safety_mask_source"] == (
        "global_safety_image"
    )
    assert masks["walkable"][robot_y, robot_x] > 0
    assert [
        item["id"] for item in observation["geometric_candidates"]
    ] == [1]
    assert geometric_meta["global_navigation_candidate_filter"][
        "rejected_count"
    ] == 1


def test_agent_query_uses_geometric_point_with_candidate_fallback():
    def run_query(
        route_source,
        first_decision=None,
        rotation_budget=None,
        exploration=False,
        second_decision=None,
        fallback_decision=None,
        confirmation_decision=None,
        include_candidates=True,
        navigation_instruction="找到有编号的椅子并靠近",
        previous_mission_start_pose=None,
        session_start_pose=None,
    ):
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
            agent_max_consecutive_rotations=1,
            agent_max_consecutive_rotation_deg=120.0,
            panorama_target_min_confidence=0.60,
            panorama_target_near_distance_m=4.0,
            panorama_target_confirm_image_width=160,
            panorama_target_confirm_jpeg_quality=92,
        )
        node.autonomous_target_confirmation_enabled = (
            confirmation_decision is not None
        )
        header = Header(stamp=Time(sec=100, nanosec=0))
        frontier_candidate = {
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
            "candidate_source": "geometric_frontier",
            "frontier": True,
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
        frontier_candidates = (
            [frontier_candidate] if include_candidates else []
        )
        panorama_candidates = (
            [panorama_candidate] if include_candidates else []
        )
        node.selection_mode = "agent"
        node.navigation_instruction = navigation_instruction
        node.previous_mission_start_pose = (
            previous_mission_start_pose
        )
        node.session_start_pose = session_start_pose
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
        node.auto_active = rotation_budget is not None
        node.auto_rotation_count = (
            0 if rotation_budget is None else int(rotation_budget[0])
        )
        node.auto_rotation_total_deg = (
            0.0 if rotation_budget is None else float(rotation_budget[1])
        )
        node.auto_rotation_anchor = (
            None
            if rotation_budget is None
            else (0.5, 0.5)
        )
        node.bev_display_target = None
        node.hsgm_display_target = None
        node.selected_panorama_target = None
        node.panorama_overlay_wake_event = threading.Event()
        warning_logs = []
        node.get_logger = lambda: SimpleNamespace(
            info=lambda *_: None,
            warning=lambda message: warning_logs.append(message),
        )
        if (
            confirmation_decision is not None
            and float(
                confirmation_decision.get(
                    "estimated_distance_m",
                    0.0,
                )
                or 0.0
            )
            > 4.0
        ):
            confirmed_target = confirmation_decision[
                "detected_target"
            ]
            node.update_detected_target_from_decision = (
                lambda *_args, **_kwargs: {
                    "label": confirmed_target["label"],
                    "confidence": confirmed_target[
                        "confidence"
                    ],
                    "bbox_norm": list(
                        confirmed_target["bbox_norm"]
                    ),
                    "estimated_distance_m": (
                        confirmation_decision[
                            "estimated_distance_m"
                        ]
                    ),
                    "world_xyz": [3.0, 1.0, 0.0],
                    "near_target": False,
                }
            )
        global_image = np.full(
            (64, 64, 3),
            (24, 24, 26),
            dtype=np.uint8,
        )
        global_image[8:56, 10:54] = (120, 170, 105)
        global_safety_image = global_image.copy()
        # The display image is annotated at the robot, while the clean
        # safety image must still preserve the underlying free-space seed.
        cv2.circle(
            global_image,
            (25, 35),
            4,
            (255, 0, 255),
            -1,
            cv2.LINE_AA,
        )
        node.snapshot_vlm_bev = lambda: {
            "semantic_objects": [],
            "global_image": global_image,
            "global_header": header,
            "global_safety_image": global_safety_image,
            "global_safety_header": header,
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
            "geometric_candidates": [],
            "frontier_candidates": frontier_candidates,
        }
        node.snapshot_live_fused_selection = lambda: {
            "ready": True,
            "panorama_ready": bool(panorama_candidates),
            "candidates_ready": bool(panorama_candidates),
                "candidates": panorama_candidates,
            "panorama_snapshot": panorama_snapshot,
            "missing_sources": [],
        }
        captured = {"warnings": warning_logs}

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
        road_candidate = {
            "id": None,
            "world_x": 3.0,
            "world_y": 1.0,
            "world_z": 0.0,
            "bev_x": 0.58,
            "bev_y": 0.50,
            "canvas_u": 60,
            "canvas_v": 50,
            "forward_m": 2.5,
            "left_m": 0.5,
            "radius_m": 2.55,
            "bearing_deg": 11.3,
            "panorama_pixel": [450, 320],
            "panorama_x": 0.44,
            "panorama_y": 0.63,
            "panorama_frame_stamp_ns": 100_000_000_000,
            "candidate_source": "panorama_road_point",
            "panorama_geometric_mapping": {
                "mapped_geometric_x": 0.58,
                "mapped_geometric_y": 0.50,
                "mapping_error_m": 0.02,
            },
            "global_plan_waypoints": [[3.0, 1.0]],
            "global_plan_points": 2,
            "global_plan_waypoint_count": 1,
            "global_plan_length_m": 2.5,
            "global_plan_message": "ok",
        }
        def fake_resolve_panorama_road_candidate(*args, **kwargs):
            node.last_resolver_alignment_candidates = kwargs.get(
                "alignment_candidates"
            )
            return dict(road_candidate), ""

        node.resolve_panorama_road_candidate = (
            fake_resolve_panorama_road_candidate
        )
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
                    "geometric_x": 0.48 if exploration else 0.54,
                    "geometric_y": 0.50,
                }
            )
            if exploration:
                decision.update(
                    {
                        "target_visible_in_panorama": False,
                        "selection_kind": "exploration",
                        "reason": (
                            "当前全景未发现目标，选择安全近点继续探索"
                        ),
                    }
                )
        elif route_source == "panorama_road":
            decision.update(
                {
                    "panorama_x": 0.44,
                    "panorama_y": 0.63,
                }
            )
        elif route_source == "frontier":
            decision["candidate_id"] = "F2"
        else:
            decision["candidate_id"] = (
                5
            )
        if first_decision is not None:
            if confirmation_decision is not None:
                decisions = [
                    confirmation_decision,
                    first_decision,
                ]
            else:
                decisions = [
                    first_decision,
                    (
                        decision
                        if second_decision is None
                        else second_decision
                    ),
                ]
            if fallback_decision is not None:
                decisions.append(fallback_decision)
            query_kwargs = {"side_effect": decisions}
        else:
            query_kwargs = {"return_value": decision}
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
        three_image_calls = [
            call
            for call in query_mock.call_args_list
            if len(call[0][2]) == 3
        ]
        if three_image_calls:
            primary_query_call = three_image_calls[0]
            prompt = primary_query_call[0][1]
            assert "本轮输入不含物体类别地图" in prompt
            assert "route_source" in prompt
            assert "detected_target" in prompt
            assert "bbox_norm" in prompt
            assert "GEOMETRIC GLOBAL BEV" in (
                primary_query_call[0][2][1]["label"]
            )
            assert "PANORAMA" in (
                primary_query_call[0][2][2]["label"]
            )
            assert "橙色 F#" in prompt
            assert 'route_source="panorama_road"' in prompt
            assert "route_source=\"geometric\"" in prompt
            assert "geometric_x" in prompt
            assert "每轮恰好输入三张图" in prompt
            assert "几何图方形边框内" in prompt
            assert "同一个物理点" in prompt
            assert "射线-地面交点" in prompt
            assert "P# 的跨图位置" in prompt
            assert "当前全景已经覆盖 360 度" in prompt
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

    road_node, road_result, calls = run_query("panorama_road")
    assert road_result["route_source"] == "panorama_road"
    assert calls == 1
    assert road_result["candidate_id"] is None
    assert (
        road_result["selected_map_source"]
        == "panorama_road_projection"
    )
    assert (
        road_result["target_source"]
        == "panorama_road_geometric_mapping"
    )
    assert road_result["global_plan"]["source"] == "bev_geometric_astar"
    assert road_result["global_plan"]["waypoint_xy"]
    assert road_node.hsgm_display_target == (3.0, 1.0)
    assert (
        road_node.selected_panorama_target["candidate_id"]
        == "ROAD"
    )
    assert [
        item["id"]
        for item in road_node.last_resolver_alignment_candidates
    ] == [5]

    frontier_node, frontier_result, calls = run_query("frontier")
    assert calls == 1
    assert frontier_result["route_source"] == "frontier"
    assert frontier_result["candidate_id"] == 2
    assert frontier_result["target_source"] == "geometric_frontier"
    assert frontier_result["selected_map_source"] == (
        "geometric_global_bev"
    )
    assert frontier_result["frontier"] is True
    assert frontier_result["global_plan"]["source"] == (
        "bev_geometric_astar"
    )
    assert frontier_node.hsgm_display_target == (3.0, 1.0)

    _, near_target_result, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 0.54,
            "geometric_y": 0.50,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.8,
            "reason": "看到有编号的椅子但继续选点",
            "detected_target": {
                "label": "有编号的椅子",
                "confidence": 0.95,
                "bbox_norm": [0.20, 0.25, 0.34, 0.70],
                "estimated_distance_m": 2.5,
            },
        },
    )
    assert calls == 1
    assert near_target_result["mission_complete"] is True
    assert near_target_result["current_safe_observation"] is True
    assert (
        near_target_result["target_source"]
        == "near_target_already_observed"
    )
    assert (
        near_target_result["mission_completion_source"]
        == "panorama_target_observation"
    )
    assert near_target_result["detected_target"]["label"] == (
        "有编号的椅子"
    )
    assert near_target_result["target_distance_m"] == 2.5

    _, mismatched_target_result, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 0.54,
            "geometric_y": 0.50,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.8,
            "reason": "看到饮水机但不是任务目标",
            "detected_target": {
                "label": "饮水机",
                "confidence": 0.95,
                "bbox_norm": [0.20, 0.25, 0.34, 0.70],
                "estimated_distance_m": 2.5,
            },
        },
    )
    assert calls == 1
    assert mismatched_target_result.get("mission_complete") is not True
    assert mismatched_target_result["walkable"] is True
    assert mismatched_target_result["detected_target"] is None

    _, confirmed_target_result, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 0.54,
            "geometric_y": 0.50,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.8,
            "detected_target": None,
            "reason": "主决策未报告目标，准备继续探索",
        },
        confirmation_decision={
            "object_exists": True,
            "answer": "存在",
            "object_name": "有编号的椅子",
            "confidence": 0.96,
            "estimated_distance_m": 2.1,
            "reason": "高分辨率全景中清晰可见目标",
            "detected_target": {
                "label": "有编号的椅子",
                "confidence": 0.96,
                "bbox_norm": [0.22, 0.31, 0.36, 0.78],
                "estimated_distance_m": 2.1,
            },
        },
    )
    assert calls == 1
    assert confirmed_target_result["mission_complete"] is True
    assert confirmed_target_result["current_safe_observation"] is True
    assert confirmed_target_result["target_source"] == (
        "near_target_already_observed"
    )
    assert confirmed_target_result["target_distance_m"] == 2.1
    assert confirmed_target_result["detected_target"]["label"] == (
        "有编号的椅子"
    )

    _, far_confirmed_target, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 0.54,
            "geometric_y": 0.50,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.8,
            "reason": "不应再调用三图主决策",
        },
        confirmation_decision={
            "object_exists": True,
            "answer": "存在",
            "object_name": "有编号的椅子",
            "confidence": 0.96,
            "estimated_distance_m": 6.2,
            "reason": "高分辨率全景中清晰可见远处目标",
            "detected_target": {
                "label": "有编号的椅子",
                "confidence": 0.96,
                "bbox_norm": [0.22, 0.31, 0.36, 0.78],
                "estimated_distance_m": 6.2,
            },
        },
    )
    assert calls == 1
    assert far_confirmed_target.get("mission_complete") is not True
    assert far_confirmed_target["agent_mode"] is True
    assert (
        far_confirmed_target["route_source"]
        == "confirmed_object_observation"
    )
    assert far_confirmed_target["target_xyz"] == [3.0, 1.0, 0.0]

    _, independently_verified, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 0.54,
            "geometric_y": 0.50,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.9,
            "reason": "主决策把中间物体误报为目标",
            "detected_target": {
                "label": "有编号的椅子",
                "confidence": 0.95,
                "bbox_norm": [0.20, 0.25, 0.34, 0.70],
                "estimated_distance_m": 2.2,
            },
        },
        confirmation_decision={
            "object_exists": True,
            "answer": "存在",
            "object_name": "有编号的椅子",
            "confidence": 0.95,
            "estimated_distance_m": 2.3,
            "reason": "独立复核选择右侧真正目标",
            "detected_target": {
                "label": "有编号的椅子",
                "confidence": 0.95,
                "bbox_norm": [0.86, 0.30, 0.94, 0.78],
                "estimated_distance_m": 2.3,
            },
        },
    )
    assert calls == 1
    assert independently_verified["mission_complete"] is True
    assert independently_verified["detected_target"]["bbox_norm"] == [
        0.86,
        0.30,
        0.94,
        0.78,
    ]

    _, rejected_false_target, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 0.54,
            "geometric_y": 0.50,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.9,
            "reason": "主决策误报目标",
            "detected_target": {
                "label": "有编号的椅子",
                "confidence": 0.95,
                "bbox_norm": [0.20, 0.25, 0.34, 0.70],
                "estimated_distance_m": 2.2,
            },
        },
        confirmation_decision={
            "object_exists": False,
            "answer": "不存在",
            "object_name": "有编号的椅子",
            "confidence": 0.95,
            "reason": "独立复核未看到指定目标",
            "detected_target": None,
        },
    )
    assert calls == 2
    assert rejected_false_target.get("mission_complete") is not True
    assert rejected_false_target["walkable"] is True
    assert rejected_false_target["detected_target"] is None

    _, corrected_candidate, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "panorama",
            "candidate_id": 5,
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.4,
            "reason": "尝试把P#作为常规目标",
        },
    )
    assert calls == 2
    assert corrected_candidate["route_source"] == "geometric"
    assert corrected_candidate["selected_map_source"] == (
        "geometric_global_bev"
    )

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

    _, nearby_exploration, calls = run_query(
        "geometric",
        first_decision={
            "walkable": True,
            "route_source": "geometric",
            "geometric_x": 0.49,
            "geometric_y": 0.50,
            "target_visible_in_panorama": False,
            "selection_kind": "exploration",
            "action": "none",
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.7,
            "reason": "当前全景未发现目标，第一次选择近点",
        },
        exploration=True,
    )
    assert calls == 2
    assert nearby_exploration["walkable"] is True
    assert nearby_exploration["exploration_distance_relaxed"] is True
    assert (
        nearby_exploration["target_distance_m"]
        < 1.5
    )

    unknown_decision = {
        "walkable": True,
        "route_source": "geometric",
        "geometric_x": 0.02,
        "geometric_y": 0.98,
        "action": "none",
        "backup_required": False,
        "mission_complete": False,
        "confidence": 0.8,
        "reason": "未发现饮水机，向未探索区域移动",
    }
    fallback_candidate = {
        "walkable": True,
        "route_source": "panorama",
        "candidate_id": 5,
        "action": "none",
        "backup_required": False,
        "mission_complete": False,
        "confidence": 0.72,
        "reason": "几何选点无效，改用已验证候选继续探索",
    }
    fallback_node, candidate_fallback, calls = run_query(
        "geometric",
        first_decision=unknown_decision,
        second_decision=unknown_decision,
        fallback_decision=fallback_candidate,
    )
    assert calls == 3
    assert candidate_fallback["walkable"] is True
    assert candidate_fallback["route_source"] == "panorama"
    assert candidate_fallback["candidate_id"] == 5
    assert (
        candidate_fallback["selection_fallback"]["resolution"]
        == "vlm_candidate"
    )
    assert "agent_next_selection_strategy" not in candidate_fallback
    assert not hasattr(fallback_node, "action_selection_strategy")

    program_node, program_fallback, calls = run_query(
        "geometric",
        first_decision=unknown_decision,
        second_decision=unknown_decision,
        fallback_decision=unknown_decision,
    )
    assert calls == 3
    assert program_fallback["walkable"] is True
    assert program_fallback["route_source"] == "frontier"
    assert program_fallback["candidate_id"] == 2
    assert (
        program_fallback["selection_fallback"]["resolution"]
        == "program_validated_candidate"
    )

    recovery_error_node, recovery_error_fallback, calls = run_query(
        "geometric",
        first_decision=unknown_decision,
        second_decision=unknown_decision,
        fallback_decision=RuntimeError(
            "transient malformed candidate recovery response"
        ),
    )
    assert calls == 3
    assert recovery_error_fallback["walkable"] is True
    assert recovery_error_fallback["route_source"] == "frontier"
    assert recovery_error_fallback["candidate_id"] == 2
    assert (
        recovery_error_fallback["selection_fallback"]["resolution"]
        == "program_validated_candidate"
    )

    _, unavailable_fallback, calls = run_query(
        "geometric",
        first_decision=unknown_decision,
        second_decision=unknown_decision,
        include_candidates=False,
    )
    assert calls == 2
    assert unavailable_fallback["ok"] is True
    assert unavailable_fallback["walkable"] is False
    assert unavailable_fallback["action"] == "none"
    assert (
        unavailable_fallback["target_source"]
        == "agent_fallback_unavailable"
    )
    assert (
        unavailable_fallback["selection_fallback"]["used"]
        is False
    )

    _, return_result, calls = run_query(
        "geometric",
        navigation_instruction="回到一开始出发的地方",
        previous_mission_start_pose=(0.50, 0.50, 0.0),
        session_start_pose=(0.50, 0.50, 0.0),
    )
    assert calls == 1
    assert return_result["mission_complete"] is True
    assert return_result["action"] == "mission_complete"
    assert (
        return_result["mission_completion_source"]
        == "return_to_origin_tolerance"
    )
    assert return_result["return_to_origin"]["within_tolerance"] is True

    _, forced_result, calls = run_query(
        "geometric",
        first_decision={
            "walkable": False,
            "action": "rotate",
            "direction": "right",
            "rotate_deg": 90,
            "backup_required": False,
            "mission_complete": False,
            "confidence": 0.8,
            "reason": "当前全景没有饮水机，继续旋转",
        },
        rotation_budget=(1, 60.0),
    )
    assert calls == 1
    assert forced_result["route_source"] == "geometric"
    assert forced_result["rotation_limit_fallback"] is True
    assert forced_result["action"] == "none"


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


def _post_settle_panorama_node(
    samples,
    *,
    is_moving=False,
    latest_stamp_s=1000.5,
):
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_max_age=2.0,
        panorama_post_settle_margin_s=0.25,
        panorama_post_settle_min_frames=2,
    )
    node.last_odom_monotonic = 99.9
    node.motion_ready = True
    node.is_moving = is_moving
    node.stable_since = 1000.0
    node.stable_since_monotonic = 99.5
    node.panorama_frame_samples = deque(samples, maxlen=32)
    node.latest_panorama_compressed = None
    node.latest_panorama_image = np.zeros(
        (8, 16, 3),
        dtype=np.uint8,
    )
    node.latest_panorama_header = Header(
        stamp=Time(
            sec=int(latest_stamp_s),
            nanosec=int(
                round((latest_stamp_s % 1.0) * 1e9)
            ),
        )
    )
    node.latest_panorama_compressed_header = None
    node.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=1000, nanosec=750_000_000)
        )
    )
    return node


def test_post_settle_panorama_requires_confirmed_stop_and_two_new_frames():
    old_or_single = _post_settle_panorama_node(
        [
            (1000_100_000_000, 99.6),
            (1000_400_000_000, 99.7),
        ]
    )

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        waiting = old_or_single.settled_panorama_status()

    assert waiting["ready"] is False
    assert waiting["reason"] == "waiting_post_settle_frames"
    assert waiting["post_settle_frame_count"] == 1
    assert waiting["required_stamp_ns"] == 1000_250_000_000

    ready_node = _post_settle_panorama_node(
        [
            (1000_100_000_000, 99.6),
            (1000_300_000_000, 99.8),
            (1000_500_000_000, 99.9),
        ]
    )
    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        ready = ready_node.settled_panorama_status()

    assert ready["ready"] is True
    assert ready["post_settle_frame_count"] == 2

    ready_node.is_moving = True
    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        moving = ready_node.settled_panorama_status()

    assert moving["ready"] is False
    assert moving["reason"] == "robot_moving"


def test_candidate_warmup_requires_consecutive_post_settle_frames():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_stability_confirm_frames=4,
    )
    node.stable_since_monotonic = 99.5
    node.candidate_warmup_stable_anchor_monotonic = 0.0
    node.candidate_warmup_last_frame_key = None
    node.candidate_warmup_frame_count = 0
    node.candidate_warmup_last_update_monotonic = 0.0

    for index in range(4):
        summary = node.update_candidate_warmup(
            stationary=True,
            frame_ready=True,
            frame_key=("panorama", index),
            now_s=100.0 + index * 0.5,
        )

    assert summary["completed_frames"] == 4
    assert summary["required_frames"] == 4
    assert summary["ready"] is True

    duplicate = node.update_candidate_warmup(
        stationary=True,
        frame_ready=True,
        frame_key=("panorama", 3),
        now_s=102.1,
    )
    assert duplicate["completed_frames"] == 4

    reset = node.update_candidate_warmup(
        stationary=False,
        frame_ready=True,
        frame_key=("panorama", 4),
        now_s=102.2,
    )
    assert reset["completed_frames"] == 0
    assert reset["ready"] is False


def test_candidate_warmup_tolerates_brief_source_unavailability():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_stability_confirm_frames=4,
        fused_source_max_age=0.85,
    )
    node.stable_since_monotonic = 99.5
    node.candidate_warmup_stable_anchor_monotonic = 99.5
    node.candidate_warmup_last_frame_key = None
    node.candidate_warmup_frame_count = 0
    node.candidate_warmup_last_update_monotonic = 0.0
    node.candidate_warmup_last_frame_ready = False

    for index in range(2):
        node.update_candidate_warmup(
            stationary=True,
            frame_ready=True,
            frame_key=("frame", index),
            now_s=100.0 + index * 0.5,
        )

    unavailable = node.update_candidate_warmup(
        stationary=True,
        frame_ready=False,
        frame_key=("frame", 1),
        now_s=101.2,
    )
    assert unavailable["completed_frames"] == 2
    assert unavailable["ready"] is False
    assert unavailable["frame_ready"] is False

    resumed = node.update_candidate_warmup(
        stationary=True,
        frame_ready=True,
        frame_key=("frame", 2),
        now_s=101.5,
    )
    assert resumed["completed_frames"] == 3


def test_settled_candidate_status_waits_for_warmup_completion():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_stability_confirm_frames=4,
    )
    node.last_odom_monotonic = 101.2
    node.motion_ready = True
    node.is_moving = False
    node.stable_since_monotonic = 99.5
    node.candidate_warmup_stable_anchor_monotonic = 99.5
    node.candidate_warmup_frame_count = 3
    node.candidate_warmup_last_update_monotonic = 101.0

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=101.5,
    ):
        waiting = node.settled_candidate_status(
            {"ready": True, "reason": "ready"}
        )
    assert waiting["ready"] is False
    assert waiting["reason"] == "waiting_candidate_warmup_frames"

    node.candidate_warmup_frame_count = 4
    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=101.5,
    ):
        ready = node.settled_candidate_status(
            {"ready": True, "reason": "ready"}
        )
    assert ready["ready"] is True


def test_snapshot_vlm_panorama_rejects_frame_before_settle_threshold():
    node = _post_settle_panorama_node([])

    old = node.snapshot_vlm_panorama(
        SimpleNamespace(sec=1000, nanosec=750_000_000),
        minimum_stamp_ns=1000_600_000_000,
    )
    node.candidate_panorama_calibration = lambda: None
    accepted = node.snapshot_vlm_panorama(
        SimpleNamespace(sec=1000, nanosec=750_000_000),
        minimum_stamp_ns=1000_400_000_000,
    )

    assert old is None
    assert accepted is not None


def test_maybe_query_does_not_start_vlm_before_post_settle_panorama():
    node = _post_settle_panorama_node(
        [(1000_400_000_000, 99.7)]
    )
    node.args = SimpleNamespace(
        auto_select=False,
        lock_target=True,
        interval=8.0,
        panorama_max_age=2.0,
        panorama_post_settle_margin_s=0.25,
        panorama_post_settle_min_frames=2,
    )
    node.decomposition_busy = False
    node.mission_completed = False
    node.locked_result = None
    node.pending_rotation = None
    node.pending_backup = None
    node.selection_requested = True
    node.rotation_active = False
    node.backup_active = False
    node.rotation_resume_at = 0.0
    node.last_query_at = 0.0
    node.busy = False
    node.auto_active = True
    node.auto_phase = "selecting"
    node.auto_message = "正在规划下一步"
    node.last_panorama_gate_log_monotonic = 99.0
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
    )

    thread = MagicMock()
    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ), patch(
        "vlm_pixel_shadow.threading.Thread",
        thread,
    ):
        node.maybe_query()

    thread.assert_not_called()
    assert node.selection_requested is True
    assert "停稳后的画面" in node.auto_message


def test_maybe_query_waits_for_candidate_warmup_after_fresh_panorama():
    node = _post_settle_panorama_node(
        [
            (1000_400_000_000, 99.7),
            (1000_600_000_000, 99.8),
        ]
    )
    node.args = SimpleNamespace(
        auto_select=False,
        lock_target=True,
        interval=8.0,
        panorama_max_age=2.0,
        panorama_post_settle_margin_s=0.25,
        panorama_post_settle_min_frames=2,
        fused_stability_confirm_frames=4,
    )
    node.candidate_warmup_stable_anchor_monotonic = 99.5
    node.candidate_warmup_frame_count = 3
    node.candidate_warmup_last_update_monotonic = 99.9
    node.decomposition_busy = False
    node.mission_completed = False
    node.locked_result = None
    node.pending_rotation = None
    node.pending_backup = None
    node.selection_requested = True
    node.rotation_active = False
    node.backup_active = False
    node.rotation_resume_at = 0.0
    node.last_query_at = 0.0
    node.busy = False
    node.auto_active = True
    node.auto_phase = "selecting"
    node.auto_message = "正在规划下一步"
    node.last_candidate_gate_log_monotonic = 0.0
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
    )

    thread = MagicMock()
    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ), patch(
        "vlm_pixel_shadow.threading.Thread",
        thread,
    ):
        node.maybe_query()

    thread.assert_not_called()
    assert node.selection_requested is True
    assert "候选点完成稳定预热" in node.auto_message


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


def test_return_to_origin_accepts_nearby_area_not_exact_pose():
    subtask = {
        "task": "沿着历史轨迹向反方向移动，寻找最初的出发位置",
        "success": "已回到出发点附近并停稳",
    }
    instruction = "回到一开始出发的地方"

    assert return_to_origin_request(subtask, instruction) is True
    assert (
        return_to_origin_request(
            {
                "task": "走到走廊尽头",
                "success": "在墙前安全停稳",
            },
            instruction,
        )
        is False
    )
    status = return_to_origin_completion_status(
        (-1.02, -0.12, 2.4),
        subtask,
        instruction,
        previous_mission_start_pose=(0.44, 0.19, -0.1),
        session_start_pose=(0.50, 0.10, 0.0),
        accept_radius_m=1.8,
    )

    assert status["applicable"] is True
    assert status["reference_source"] == "previous_mission_start"
    assert status["distance_m"] == pytest.approx(1.493, abs=2e-3)
    assert status["within_tolerance"] is True

    too_far = return_to_origin_completion_status(
        (-2.50, 1.50, 0.0),
        subtask,
        instruction,
        previous_mission_start_pose=(0.44, 0.19, 0.0),
        accept_radius_m=1.8,
    )
    assert too_far["within_tolerance"] is False
    assert too_far["reason"] == "outside_return_start_tolerance"


def test_direct_return_mission_finishes_before_vlm_observation_gate():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        agent_return_start_accept_radius_m=1.8,
    )
    node.auto_active = True
    node.busy = False
    node.rotation_active = False
    node.backup_active = False
    node.pending_rotation = None
    node.pending_backup = None
    node.subtask_index = -1
    node.instruction_tasks = []
    node.auto_action = "goal"
    node.navigation_instruction = "回到一开始出发的地方"
    node.previous_mission_start_pose = (0.44, 0.19, 0.0)
    node.session_start_pose = (0.50, 0.10, 0.0)
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(
                    x=-1.02,
                    y=-0.12,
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
    node.finish_auto = MagicMock()
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)

    completed = node.complete_return_origin_mission_if_ready(
        "stationary",
        1.0,
    )

    assert completed is True
    node.finish_auto.assert_called_once()
    assert node.finish_auto.call_args.kwargs["completed"] is True
    assert "距参考起点 1.49 米" in node.finish_auto.call_args.args[0]


def test_programmatic_cancel_stops_scan_without_cancelling_completed_mission():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.navigation_cancel_pub = MagicMock()
    node.cancel_all_tasks = MagicMock()

    assert node.publish_navigation_cancel() is True
    node.navigation_cancel_pub.publish.assert_called_once()
    node.task_cancel_callback(SimpleNamespace(data=True))
    node.cancel_all_tasks.assert_not_called()

    node.task_cancel_callback(SimpleNamespace(data=True))
    node.cancel_all_tasks.assert_called_once_with()


def test_completed_autonomous_mission_cancels_active_scan_execution():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_active = True
    node.auto_phase = "selecting"
    node.auto_action_started_at = 1.0
    node.auto_action = "goal"
    node.auto_message = ""
    node.mission_completed = False
    node.auto_rotation_count = 0
    node.auto_rotation_total_deg = 0.0
    node.auto_rotation_anchor = None
    node.navigation_cancel_pub = MagicMock()
    node.publish_auto_status = MagicMock()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )

    node.finish_auto("任务完成", completed=True)

    assert node.mission_completed is True
    assert node.auto_active is False
    node.navigation_cancel_pub.publish.assert_called_once()
    assert node.navigation_cancel_pub.publish.call_args.args[0].data is True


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
        item["candidate_source"] == "astra_kmeans"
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


def test_global_navigation_filter_rejects_candidate_behind_narrow_gap():
    reachable = np.zeros((100, 100), dtype=bool)
    reachable[:, :50] = True
    layout = {
        "map_rect": [0, 0, 100, 100],
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": -4.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    candidates = [
        {"id": 1, "world_x": -2.0, "world_y": 0.0},
        {"id": 2, "world_x": 2.0, "world_y": 0.0},
    ]

    kept, summary = filter_candidates_by_global_navigation_reachability(
        candidates,
        reachable,
        layout,
    )

    assert [item["id"] for item in kept] == [1]
    assert kept[0]["global_a_star_reachable"] is True
    assert kept[0]["bev_x"] == 0.3
    assert summary["rejected_candidates"][0]["id"] == 2
    assert (
        summary["rejected_candidates"][0]["reason"]
        == "outside_robot_connected_a_star_space"
    )


def test_frontier_agent_candidate_gets_global_bev_a_star_plan():
    masks = {
        "walkable": np.ones((100, 100), dtype=np.uint8) * 255,
        "obstacle": np.zeros((100, 100), dtype=np.uint8),
        "unknown": np.zeros((100, 100), dtype=np.uint8),
    }
    layout = {
        "map_rect": [0, 0, 100, 100],
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": 0.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    candidate = {
        "id": 3,
        "world_x": 1.0,
        "world_y": 0.5,
        "world_z": 0.0,
        "bev_x": 0.6,
        "bev_y": 0.45,
        "candidate_source": "geometric_frontier",
        "frontier": True,
    }

    planned, error = plan_agent_candidate_global_route(
        candidate,
        masks,
        layout,
        robot_radius_m=0.12,
    )
    validated = validate_agent_selection_decision(
        {
            "route_source": "frontier",
            "candidate_id": "F3",
        },
        [candidate],
        [],
        masks,
        layout,
        [],
        global_robot_radius_m=0.12,
    )

    assert error == ""
    assert planned["global_plan_waypoints"]
    assert planned["global_plan_points"] > 1
    assert validated["error"] == ""
    assert validated["candidate"]["global_plan_waypoints"]


def test_candidate_validation_uses_scan_fallback_when_global_map_is_incomplete():
    walkable = np.zeros((100, 100), dtype=np.uint8)
    walkable[:, :40] = 255
    walkable[:, 55:] = 255
    masks = {
        "walkable": walkable,
        "obstacle": np.zeros_like(walkable),
        "unknown": np.where(walkable > 0, 0, 255).astype(np.uint8),
    }
    layout = {
        "map_rect": [0, 0, 100, 100],
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
        "robot_x": -4.0,
        "robot_y": 0.0,
        "robot_yaw": 0.0,
    }
    candidate = {
        "id": 4,
        "world_x": 2.0,
        "world_y": 0.0,
        "world_z": 0.0,
    }
    decision = {
        "route_source": "panorama",
        "candidate_id": 4,
    }

    accepted = validate_agent_selection_decision(
        decision,
        [],
        [candidate],
        masks,
        layout,
        [],
        allow_global_route_fallback=True,
        allow_validated_candidate=True,
    )
    strict = validate_agent_selection_decision(
        decision,
        [],
        [candidate],
        masks,
        layout,
        [],
        allow_global_route_fallback=False,
        allow_validated_candidate=True,
    )

    assert accepted["error"] == ""
    assert accepted["candidate"]["global_route_fallback"] is True
    assert (
        accepted["candidate"]["global_plan_source"]
        == "scan_local_planner_fallback"
    )
    assert accepted["candidate"]["global_plan_waypoints"] == [
        [2.0, 0.0]
    ]
    assert strict["candidate"] is None
    assert strict["error"].startswith("bev_global_astar_failed:")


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


def test_consistent_global_bev_never_mixes_annotated_and_safety_frames():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    old_header = Header(stamp=Time(sec=100, nanosec=0))
    new_header = Header(stamp=Time(sec=100, nanosec=500000000))
    node.synced_global_bev_image = np.full(
        (10, 10, 3),
        11,
        dtype=np.uint8,
    )
    node.synced_global_bev_header = old_header
    node.synced_global_bev_meta = {"stamp": 100.0}
    node.synced_global_bev_safety_image = np.full(
        (10, 10, 3),
        12,
        dtype=np.uint8,
    )
    node.synced_global_bev_safety_header = old_header
    node.latest_global_bev_image = np.full(
        (10, 10, 3),
        21,
        dtype=np.uint8,
    )
    node.latest_global_bev_header = new_header
    node.latest_global_bev_safety_image = np.full(
        (10, 10, 3),
        22,
        dtype=np.uint8,
    )
    node.latest_global_bev_safety_header = new_header
    # Metadata for the new publish group has not arrived yet.
    node.latest_global_bev_meta = {"stamp": 100.0}

    image, safety, header, meta = (
        node._consistent_global_bev_locked()
    )

    assert np.all(image == 11)
    assert np.all(safety == 12)
    assert header.stamp.sec == 100
    assert meta["stamp"] == 100.0

    node.latest_global_bev_meta = {"stamp": 100.5}
    image, safety, header, meta = (
        node._consistent_global_bev_locked()
    )
    assert np.all(image == 21)
    assert np.all(safety == 22)
    assert header.stamp.nanosec == 500000000
    assert meta["stamp"] == 100.5


def test_consistent_global_bev_fails_closed_before_safety_group_exists():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    header = Header(stamp=Time(sec=100, nanosec=0))
    node.synced_global_bev_image = None
    node.synced_global_bev_header = None
    node.synced_global_bev_meta = None
    node.synced_global_bev_safety_image = None
    node.synced_global_bev_safety_header = None
    node.latest_global_bev_image = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )
    node.latest_global_bev_header = header
    node.latest_global_bev_meta = {"stamp": 100.0}
    node.latest_global_bev_safety_image = None
    node.latest_global_bev_safety_header = None

    image, safety, result_header, meta = (
        node._consistent_global_bev_locked()
    )

    assert image is None
    assert safety is None
    assert result_header is None
    assert meta is None




def test_fused_candidate_defaults_are_short_and_clear():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        fused_local_bev_size=120,
        fused_local_bev_display_size=320,
        fused_local_bev_range_m=6.0,
        bev_range_m=9.0,
        panorama_candidate_min_range_m=1.2,
        panorama_candidate_max_range_m=4.5,
    )

    options = node._fused_local_bev_options()

    assert options["max_range_m"] == 2.95
    assert options["required_clearance_m"] == 0.18
    assert "retained_clearance_m" not in options
    assert options["max_candidates"] == 10
    assert options["cluster_count"] == 10
    assert options["cluster_iterations"] == 64
    assert options["cluster_seed"] == 42
    assert options["size"] == 120
    assert options["display_size"] == 320
    assert options["range_m"] == 6.0
    assert options["local_bev_range_m"] == 9.0
    assert options["range_m"] / options["size"] == 0.05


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

    assert [item["id"] for item in candidates] == [1]
    assert [
        item["id"] for item in output_result["candidates"]
    ] == [1]
    assert candidates[0]["label"] == "g1"
    assert meta["global_bev_filter"]["available"] is True
    assert meta["global_bev_filter"]["rejected_count"] == 1
    assert meta["global_bev_filter"]["rejected_candidates"][0][
        "id"
    ] == 7
    assert meta["candidate_builder"] == (
        "astra_direct_kmeans_pp_centers"
    )
    assert "candidate_fallbacks" not in meta


def test_unavailable_local_fusion_emits_no_legacy_candidates():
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
    with patch(
        "vlm_pixel_shadow.build_fused_local_bev",
        return_value=result,
    ), patch(
        "vlm_pixel_shadow.render_fused_local_bev",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ):
        (
            output_result,
            candidates,
            source,
            _,
            meta,
        ) = node.build_fusion_outputs_from_snapshot(snapshot)

    assert output_result["ready"] is False
    assert candidates == []
    assert output_result["candidates"] == []
    assert "fusion unavailable" in source
    assert meta["candidate_count"] == 0
    assert meta["ready"] is False


def test_fused_pipeline_keeps_stationary_astra_track_on_both_views():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.fusion_cache_lock = threading.Lock()
    node.args = SimpleNamespace(
        fused_local_bev_size=120,
        fused_local_bev_display_size=320,
        fused_local_bev_range_m=6.0,
        bev_range_m=9.0,
        fused_source_max_age=0.85,
        fused_candidate_clearance_m=0.18,
        fused_candidate_max_range_m=2.95,
        fused_candidate_max_count=10,
        fused_candidate_cluster_count=10,
        fused_candidate_cluster_iterations=64,
        fused_candidate_cluster_seed=42,
        fused_stability_hold_seconds=1.5,
        fused_stability_confirm_frames=2,
        fused_stability_match_radius_m=0.45,
        fused_global_obstacle_clearance_m=0.10,
        panorama_candidate_min_range_m=0.35,
        panorama_candidate_max_range_m=2.95,
        panorama_candidate_min_spacing_m=0.60,
        panorama_camera_height_m=0.45,
        panorama_horizon_fraction=0.5,
        panorama_forward_offset_deg=0.0,
        panorama_road_segmentation=True,
    )
    node.panorama_calibration = None
    node.panorama_calibration_error = ""
    node.current_panorama_evidence_cache = None
    node.motion_ready = True
    node.is_moving = False
    node.astra_candidate_stabilizer = AstraCandidateStabilizer(
        max_candidates=10,
        hold_seconds=1.5,
        confirm_frames=2,
    )
    allowed = np.ones((120, 120), dtype=bool)
    road_support = np.zeros((120, 120), dtype=bool)
    road_support[17:24, 56:65] = True
    node.panorama_road_candidate_support_mask = (
        lambda *_args, **_kwargs: (
            road_support,
            {
                "enabled": True,
                "available": True,
                "checked_count": 2,
                "kept_count": 1,
                "rejected_count": 1,
                "reason": "",
            },
        )
    )
    node.snapshot_global_bev_safety_geometry = lambda: (
        np.zeros((20, 20, 3), dtype=np.uint8),
        {"stamp": 100.0},
    )

    def frame(forward_m, col, row):
        return {
            "ready": True,
            "size": 120,
            "range_m": 6.0,
            "resolution_m": 0.05,
            "missing_sources": [],
            "candidates": [
                _astra_candidate(
                    1,
                    forward_m,
                    0.0,
                    col,
                    row,
                ),
                _astra_candidate(
                    2,
                    1.2,
                    1.2,
                    36,
                    20,
                ),
            ],
            "candidate_allowed_mask": allowed,
            "source_masks": {},
            "free_mask": allowed,
            "obstacle_mask": np.zeros((120, 120), dtype=bool),
            "lidar_ground_z": -0.45,
        }

    frames = iter(
        [
            frame(2.0, 60, 20),
            frame(2.06, 61, 19),
        ]
    )

    def snapshot(sequence, stamp):
        return {
            "panorama_image": np.zeros((20, 40, 3), dtype=np.uint8),
            "local_bev_image": np.zeros((120, 120, 3), dtype=np.uint8),
            "lidar_points_local": np.zeros((10, 3), dtype=np.float64),
            "source_stamps": {"panorama": stamp},
            "source_key": ("test", sequence),
            "ages_s": {"panorama": 0.0},
            "robot_pose": (0.0, 0.0, 0.0),
            "missing_sources": [],
        }

    def keep_global(candidates, *args, **kwargs):
        return (
            [dict(item) for item in candidates],
            {
                "available": True,
                "checked_count": len(candidates),
                "kept_count": len(candidates),
                "rejected_count": 0,
                "reason": "ok",
            },
        )

    def project(candidates, *args, **kwargs):
        return [
            dict(
                item,
                panorama_pixel=[
                    int(round(item["forward_m"] * 10.0)),
                    20,
                ],
                panorama_x=0.5,
                panorama_y=0.7,
            )
            for item in candidates
        ]

    with patch(
        "vlm_pixel_shadow.global_bev_local_sampling_mask",
        return_value=allowed,
    ), patch(
        "vlm_pixel_shadow.filter_fused_candidates_with_global_bev",
        side_effect=keep_global,
    ), patch(
        "vlm_pixel_shadow.panorama_ground_evidence",
        return_value={},
    ), patch(
        "vlm_pixel_shadow.build_fused_local_bev",
        side_effect=frames,
    ), patch(
        "vlm_pixel_shadow.render_fused_local_bev",
        return_value=np.zeros((320, 320, 3), dtype=np.uint8),
    ), patch(
        "vlm_pixel_shadow.project_panorama_candidates",
        side_effect=project,
    ):
        first = node.build_fusion_outputs_from_snapshot(
            snapshot(1, 100_000_000_000)
        )
        second = node.build_fusion_outputs_from_snapshot(
            snapshot(2, 200_000_000_000)
        )

    first_candidate = first[1][0]
    second_candidate = second[1][0]
    assert first_candidate["id"] == second_candidate["id"] == 1
    assert first_candidate["fused_bev_pixel"] == [60, 20]
    assert second_candidate["fused_bev_pixel"] == [60, 20]
    assert first_candidate["panorama_pixel"] == [20, 20]
    assert second_candidate["panorama_pixel"] == [20, 20]
    assert len(first[1]) == len(second[1]) == 1
    assert first[0]["panorama_road_filter"]["kept_count"] == 1
    assert first[0]["panorama_road_filter"]["rejected_count"] == 1
    assert second[0]["candidate_stability"]["held_count"] == 0
    assert second[0]["candidate_stability"]["matched_count"] == 1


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
            "target_source": "geometric_frontier",
            "route_source": "frontier",
            "selected_map_source": "geometric_global_bev",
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
    assert second["route_source"] == "frontier"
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
    frontier_candidates = [
        {"id": 1, "world_x": 5.1, "world_y": 0.0},
        {"id": 2, "world_x": 7.0, "world_y": 0.0},
    ]
    panorama_candidates = [
        {"id": 3, "world_x": 1.9, "world_y": 0.1},
        {"id": 4, "world_x": 4.0, "world_y": 2.0},
    ]

    frontier, panorama, summary = (
        filter_agent_candidates_with_spatial_memory(
            frontier_candidates,
            panorama_candidates,
            memory,
            (4.0, 0.0, 0.0),
        )
    )

    assert [item["id"] for item in frontier] == [2]
    assert [item["id"] for item in panorama] == [4]
    assert summary["filter_active"] is True
    assert summary["removed_frontier_ids"] == [1]
    assert summary["removed_panorama_ids"] == [3]
    assert summary["remaining_frontier_count"] == 1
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
    frontier_candidates = [
        {"id": 1, "world_x": 0.1, "world_y": 0.0},
        {"id": 2, "world_x": 0.7, "world_y": 0.0},
    ]
    panorama_candidates = [
        {"id": 1, "world_x": 0.3, "world_y": 0.2},
    ]

    frontier, panorama, summary = (
        filter_agent_candidates_with_spatial_memory(
            frontier_candidates,
            panorama_candidates,
            memory,
            (0.0, 0.0, 0.0),
        )
    )

    assert frontier == []
    assert panorama == []
    assert summary["filter_active"] is True
    assert summary["all_candidates_overlap_visited"] is True
    assert summary["removed_frontier_ids"] == [1, 2]
    assert summary["removed_panorama_ids"] == [1]
    assert summary["remaining_frontier_count"] == 0
    assert summary["remaining_panorama_count"] == 0


def test_agent_candidate_filter_treats_stalled_goal_as_visited():
    memory = [
        {
            "sequence": 3,
            "world_x": 2.0,
            "world_y": 1.0,
            "stalled": True,
        }
    ]

    frontier, panorama, summary = (
        filter_agent_candidates_with_spatial_memory(
            [{"id": 1, "world_x": 2.1, "world_y": 1.0}],
            [{"id": 2, "world_x": 4.0, "world_y": 1.0}],
            memory,
            (0.0, 0.0, 0.0),
        )
    )

    assert frontier == []
    assert [item["id"] for item in panorama] == [2]
    assert summary["visited_sequences"] == [3]
    assert summary["removed_frontier_ids"] == [1]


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


def test_auto_tick_replans_when_stationary_goal_produces_no_motion():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_active = True
    node.auto_phase = "waiting_motion"
    node.busy = False
    node.auto_action = "goal"
    node.auto_action_started_at = 80.0
    node.rotation_active = False
    node.backup_active = False
    node.auto_stall_replan_count = 0
    node.auto_last_stall_replan_at = 0.0
    node.auto_message = ""
    node.args = SimpleNamespace(
        agent_stall_replan_seconds=12.0
    )
    node.motion_state = lambda: ("stationary", 12.5)
    node.scan_recovery_guard_until = 0.0
    node.mark_latest_goal_reached = lambda: None
    node.mark_latest_goal_stalled = lambda elapsed: {
        "sequence": 4,
        "stalled_after_seconds": elapsed,
    }
    node.start_auto_selection = MagicMock()
    node.publish_auto_status = lambda force=False: None
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda *_: None,
        info=lambda *_: None,
    )

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        node.auto_tick()

    node.start_auto_selection.assert_called_once_with(
        pause_execution=True
    )
    assert node.auto_stall_replan_count == 1
    assert "VLM 正在重新选点" in node.auto_message


def test_auto_tick_advances_route_when_waypoint_arrived_without_motion_edge():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_active = True
    node.auto_phase = "waiting_motion"
    node.busy = False
    node.auto_action = "goal"
    node.auto_action_started_at = 80.0
    node.rotation_active = False
    node.backup_active = False
    node.scan_recovery_guard_until = 0.0
    node.bev_global_route_active_waypoint = (2.0, 1.0)
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(
                    x=2.12,
                    y=0.96,
                )
            )
        )
    )
    node.motion_state = lambda: ("stationary", 2.0)
    node.complete_return_origin_mission_if_ready = lambda *_: False
    node.continue_bev_global_route = MagicMock(return_value=True)
    node.publish_auto_status = lambda force=False: None

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        node.auto_tick()

    node.continue_bev_global_route.assert_called_once_with()


def test_auto_tick_waits_for_continuous_stationary_stall_time():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_active = True
    node.auto_phase = "waiting_motion"
    node.busy = False
    node.auto_action = "goal"
    node.auto_action_started_at = 80.0
    node.rotation_active = False
    node.backup_active = False
    node.auto_stall_replan_count = 0
    node.auto_message = ""
    node.scan_recovery_guard_until = 0.0
    node.args = SimpleNamespace(
        agent_stall_replan_seconds=12.0
    )
    node.motion_state = lambda: ("stationary", 2.0)
    node.mark_latest_goal_reached = lambda: None
    node.mark_latest_goal_stalled = MagicMock()
    node.start_auto_selection = MagicMock()
    node.publish_auto_status = lambda force=False: None
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda *_: None,
        info=lambda *_: None,
    )

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        node.auto_tick()

    node.mark_latest_goal_stalled.assert_not_called()
    node.start_auto_selection.assert_not_called()
    assert node.auto_stall_replan_count == 0


def test_auto_tick_respects_scan_recovery_guard():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_active = True
    node.auto_phase = "waiting_motion"
    node.busy = False
    node.auto_action = "goal"
    node.auto_action_started_at = 80.0
    node.rotation_active = False
    node.backup_active = False
    node.auto_stall_replan_count = 0
    node.auto_message = ""
    node.scan_recovery_guard_until = 110.0
    node.args = SimpleNamespace(
        agent_stall_replan_seconds=12.0
    )
    node.motion_state = lambda: ("stationary", 15.0)
    node.mark_latest_goal_reached = lambda: None
    node.mark_latest_goal_stalled = MagicMock()
    node.start_auto_selection = MagicMock()
    node.publish_auto_status = lambda force=False: None
    node.get_logger = lambda: SimpleNamespace(
        warning=lambda *_: None,
        info=lambda *_: None,
    )

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        node.auto_tick()

    node.mark_latest_goal_stalled.assert_not_called()
    node.start_auto_selection.assert_not_called()


def test_scan_recovery_status_extends_agent_stall_guard():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        agent_recovery_grace_seconds=12.0
    )
    node.scan_navigation_status = {}
    node.scan_recovery_guard_until = 0.0

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        node.scan_navigation_status_callback(
            SimpleNamespace(
                data=json.dumps(
                    {
                        "event": "recovery_backup",
                        "detail": "SCAN is backing up",
                        "goal_id": "",
                    }
                )
            )
        )

    assert node.scan_navigation_status["event"] == "recovery_backup"
    assert node.scan_recovery_guard_until == pytest.approx(112.0)


def test_start_auto_selection_can_keep_previous_execution_paused():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_cycle = 2
    node.auto_phase = "waiting_motion"
    node.auto_action = "goal"
    node.auto_action_started_at = 99.0
    node.instruction_tasks = []
    node.subtask_index = -1
    node.navigation_instruction = ""
    node.last_query_at = 99.0
    node.selection_requested = False
    node.clear_selection_state = MagicMock(return_value=False)
    node.publish_execution_pause = MagicMock()
    node.publish_auto_status = lambda force=False: None
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)

    node.start_auto_selection(pause_execution=True)

    assert node.auto_cycle == 3
    assert node.auto_phase == "selecting"
    assert node.selection_requested is True
    node.clear_selection_state.assert_called_once_with(
        resume_execution=False
    )
    node.publish_execution_pause.assert_called_once_with(True)


def test_auto_approved_goal_uses_same_locked_publish_path():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.auto_active = True
    node.auto_phase = "selecting"
    node.locked_result = None
    node.goal_published = False
    node.rotation_active = False
    node.backup_active = False
    node.auto_action = "none"
    node.auto_action_started_at = 0.0
    node.auto_message = ""
    node.auto_rotation_anchor = None
    node.auto_rotation_count = 0
    node.auto_rotation_total_deg = 0.0

    def approve(_message):
        node.goal_published = True

    node.approval_callback = approve
    node.publish_auto_status = lambda force=False: None
    result = {
        "ok": True,
        "walkable": True,
        "action": "none",
        "target_xyz": [2.0, 1.0, 0.0],
        "selection_fallback": {
            "used": True,
            "resolution": "program_validated_candidate",
        },
    }

    started = node.auto_approve_result(result)

    assert started is True
    assert node.locked_result["auto_approved"] is True
    assert node.locked_result["approval_required"] is False
    assert node.auto_phase == "waiting_motion"
    assert node.auto_action == "goal"


def test_query_worker_auto_approves_valid_unlocked_goal():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 1
    node.busy = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到饮水机"
    node.args = SimpleNamespace(lock_target=False)
    node.query = lambda *args, **kwargs: {
        "ok": True,
        "walkable": True,
        "action": "none",
        "target_xyz": [2.0, 1.0, 0.0],
        "selection_fallback": {
            "used": True,
            "resolution": "program_validated_candidate",
        },
    }
    node.prepare_autonomous_safe_observation = lambda result: result
    node.auto_approve_result = MagicMock(return_value=True)
    node.publish_result = MagicMock()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )

    node.query_worker("image", "header", "camera", generation=1)

    node.auto_approve_result.assert_called_once()
    assert (
        node.auto_approve_result.call_args[0][0][
            "selection_fallback"
        ]["used"]
        is True
    )
    node.publish_result.assert_called_once()
    assert node.busy is False


def test_locked_target_description_prefers_source_and_world_xyz():
    description = format_locked_target_description(
        {
            "target_source": "safe_observation_waypoint",
            "target_xyz": [6.457, 4.015, 0.0],
            "panorama_pixel": [703, 415],
            "bev_pixel_normalized": [0.40, 0.50],
        }
    )

    assert description.startswith(
        "target_source=safe_observation_waypoint "
        "target_xyz=[6.457, 4.015, 0.000]"
    )
    assert "panorama_pixel=(703,415)" in description
    assert "bev_normalized" not in description


def test_query_worker_locks_safe_observation_without_bev_pixel():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 1
    node.busy = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到饮水机"
    node.args = SimpleNamespace(lock_target=True)
    node.goal_pub = object()
    node.query = MagicMock(
        return_value={
            "ok": True,
            "walkable": True,
            "action": "none",
            "target_xyz": [6.457, 4.015, 0.0],
            "target_source": "safe_observation_waypoint",
            "detected_target": {"label": "饮水机"},
        }
    )
    prepared = dict(node.query.return_value)
    prepared["observation_goal"] = {
        "target_label": "饮水机",
        "standoff_m": 1.95,
    }
    node.prepare_autonomous_safe_observation = MagicMock(
        return_value=prepared
    )
    node.auto_approve_result = MagicMock(return_value=True)
    node.finish_auto = MagicMock()
    node.publish_result = MagicMock()
    messages = []
    node.get_logger = lambda: SimpleNamespace(
        info=lambda message: messages.append(message),
        warning=lambda *_: None,
    )

    node.query_worker(
        "image",
        "header",
        "camera",
        generation=1,
    )

    assert node.locked_result["target_source"] == (
        "safe_observation_waypoint"
    )
    assert node.locked_result["target_xyz"] == [
        6.457,
        4.015,
        0.0,
    ]
    assert any(
        "target_source=safe_observation_waypoint "
        "target_xyz=[6.457, 4.015, 0.000]" in message
        for message in messages
    )
    node.auto_approve_result.assert_called_once_with(
        node.locked_result
    )
    node.finish_auto.assert_not_called()
    node.publish_result.assert_called_once()
    assert node.busy is False


def test_query_worker_distinguishes_vlm_request_failure():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 1
    node.busy = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到饮水机"
    node.args = SimpleNamespace(lock_target=True)
    node.query = MagicMock(
        side_effect=RuntimeError("VLM service returned HTTP 503")
    )
    node.prepare_autonomous_safe_observation = MagicMock()
    node.status_pub = SimpleNamespace(publish=MagicMock())
    node.finish_auto = MagicMock()
    warnings = []
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda message: warnings.append(message),
    )

    node.query_worker(
        "image",
        "header",
        "camera",
        generation=1,
    )

    status = json.loads(
        node.status_pub.publish.call_args[0][0].data
    )
    assert status["error_type"] == "vlm_request_error"
    assert status["error_phase"] == "vlm_request"
    assert any(
        "VLM request failed" in message
        for message in warnings
    )
    node.prepare_autonomous_safe_observation.assert_not_called()
    node.finish_auto.assert_called_once_with(
        "VLM 查询异常，自动执行已停止",
        failed=True,
    )
    assert node.busy is False


def test_query_worker_distinguishes_local_postprocessing_failure():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 1
    node.busy = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到饮水机"
    node.args = SimpleNamespace(lock_target=True)
    node.query = MagicMock(
        return_value={
            "ok": True,
            "walkable": True,
            "target_source": "safe_observation_waypoint",
            "target_xyz": [6.457, 4.015, 0.0],
        }
    )
    node.prepare_autonomous_safe_observation = MagicMock(
        side_effect=KeyError("bev_pixel_normalized")
    )
    node.status_pub = SimpleNamespace(publish=MagicMock())
    node.finish_auto = MagicMock()
    warnings = []
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda message: warnings.append(message),
    )

    node.query_worker(
        "image",
        "header",
        "camera",
        generation=1,
    )

    status = json.loads(
        node.status_pub.publish.call_args[0][0].data
    )
    assert status["error_type"] == "postprocessing_error"
    assert status["error_phase"] == "postprocessing"
    assert any(
        "local post-processing failed" in message
        for message in warnings
    )
    assert not any(
        "VLM request failed" in message
        for message in warnings
    )
    node.finish_auto.assert_called_once_with(
        "本地后处理异常，自动执行已停止",
        failed=True,
    )
    assert node.busy is False


def test_query_worker_finishes_auto_after_panorama_target_completion():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 1
    node.busy = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到饮水机"
    node.args = SimpleNamespace(lock_target=True)
    node.query = lambda *args, **kwargs: {
        "ok": True,
        "walkable": False,
        "action": "mission_complete",
        "mission_complete": True,
        "current_safe_observation": True,
        "target_source": "near_target_already_observed",
        "reason": "已通过全景确认饮水机，当前位置属于安全观察范围",
    }
    node.prepare_autonomous_safe_observation = lambda result: result
    node.finish_auto = MagicMock()
    node.publish_result = MagicMock()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )

    node.query_worker("image", "header", "camera", generation=1)

    node.finish_auto.assert_called_once_with(
        "自主导航任务完成",
        completed=True,
    )
    node.publish_result.assert_called_once()
    assert node.busy is False


def test_query_worker_retries_transient_observation_instead_of_stopping_auto():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 1
    node.busy = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到饮水机"
    node.selection_requested = False
    node.last_query_at = 0.0
    node.auto_message = ""
    node.args = SimpleNamespace(interval=8.0)
    node.status_pub = SimpleNamespace(
        publish=MagicMock()
    )
    node.publish_auto_status = MagicMock()
    node.finish_auto = MagicMock()
    node.query = MagicMock(
        side_effect=ObservationUnavailableError(
            "panorama observation is temporarily stale"
        )
    )
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        node.query_worker(
            "image",
            "header",
            "camera",
            generation=1,
        )

    status = json.loads(
        node.status_pub.publish.call_args[0][0].data
    )
    assert status["ok"] is False
    assert status["error_type"] == "observation_unavailable"
    assert status["retryable"] is True
    node.finish_auto.assert_not_called()
    assert node.auto_active is True
    assert node.auto_phase == "selecting"
    assert node.selection_requested is True
    assert node.last_query_at == 94.0
    assert "自动重试" in node.auto_message
    node.publish_auto_status.assert_called_once_with(force=True)
    assert node.busy is False


def test_query_worker_keeps_task_active_when_current_selection_cannot_run():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 1
    node.busy = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.navigation_instruction = "找到饮水机"
    node.selection_requested = False
    node.last_query_at = 0.0
    node.auto_message = ""
    node.args = SimpleNamespace(
        interval=8.0,
        lock_target=False,
    )
    node.query = lambda *args, **kwargs: {
        "ok": True,
        "walkable": False,
        "action": "none",
        "reason": "本轮选点暂时无法执行",
    }
    node.prepare_autonomous_safe_observation = lambda result: result
    node.finish_auto = MagicMock()
    node.publish_result = MagicMock()
    node.publish_auto_status = MagicMock()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )

    with patch(
        "vlm_pixel_shadow.time.monotonic",
        return_value=100.0,
    ):
        node.query_worker(
            "image",
            "header",
            "camera",
            generation=1,
        )

    node.finish_auto.assert_not_called()
    assert node.auto_active is True
    assert node.auto_phase == "selecting"
    assert node.selection_requested is True
    assert node.last_query_at == 94.0
    assert "任务保持有效" in node.auto_message
    node.publish_result.assert_called_once()
    assert node.busy is False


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
        [(99.1, 0.0, 0.0, 0.0)],
        maxlen=120,
    )
    node.last_odom_monotonic = time.monotonic()
    node.last_odom_stamp = 99.1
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


def test_completed_mission_keeps_confirmed_box_during_odom_jitter():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.odometry_trajectory = []
    node.motion_samples = deque(
        [(99.1, 0.0, 0.0, 0.0)],
        maxlen=120,
    )
    node.last_odom_monotonic = time.monotonic()
    node.last_odom_stamp = 99.1
    node.motion_ready = False
    node.is_moving = False
    node.stable_since = 1.0
    node.latest_odom = None
    node.mission_completed = True
    node.detected_target = None
    node.panorama_detected_box = {
        "label": "饮水机",
        "confidence": 0.95,
        "bbox_norm": [0.62, 0.35, 0.65, 0.65],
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
    assert node.panorama_detected_box is not None
    assert node.panorama_detected_box["label"] == "饮水机"
    assert node.panorama_detected_box["bbox_norm"] == [
        0.62,
        0.35,
        0.65,
        0.65,
    ]
    assert node.detected_target_revision == 7


def test_new_autonomous_mission_clears_previous_completed_target_box():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(drive=True)
    node.auto_active = False
    node.latest_odom = None
    node.publish_auto_status = MagicMock()
    node.clear_detected_target = MagicMock()
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_: None,
        warning=lambda *_: None,
    )

    node.start_auto_mode("找到饮水机")

    node.clear_detected_target.assert_called_once_with()
    assert node.mission_completed is False
    assert node.auto_active is True


def test_extract_autonomous_search_object_handles_single_target_commands():
    assert extract_autonomous_search_object("找到饮水机") == "饮水机"
    assert extract_autonomous_search_object("靠近饮水机") == "饮水机"
    assert (
        extract_autonomous_search_object(
            "找到有编号的椅子并靠近"
        )
        == "有编号的椅子"
    )
    assert (
        extract_autonomous_search_object("走到白色的大门旁边")
        == "白色的大门"
    )
    assert (
        extract_autonomous_search_object("去厨房然后找饮水机")
        == ""
    )
    assert semantic_target_matches_instruction(
        "饮水机",
        "饮水机",
    )
    assert not semantic_target_matches_instruction(
        "椅子",
        "饮水机",
    )


def test_high_resolution_confirmation_uses_largest_source_panorama():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        panorama_target_confirm_image_width=1920,
        panorama_target_confirm_jpeg_quality=92,
    )
    image = np.zeros((80, 160, 3), dtype=np.uint8)
    image[:, 70:90] = (30, 180, 240)
    snapshot = {
        "image": image,
        "header": Header(stamp=Time(sec=100, nanosec=0)),
    }
    response = {
        "object_exists": True,
        "answer": "存在",
        "object_name": "饮水机",
        "confidence": 0.96,
        "estimated_distance_m": 2.2,
        "reason": "高分辨率复核清晰可见饮水机",
        "detected_target": {
            "label": "饮水机",
            "confidence": 0.96,
            "bbox_norm": [0.44, 0.20, 0.56, 0.82],
            "estimated_distance_m": 2.2,
        },
    }

    with patch(
        "vlm_pixel_shadow.query_json",
        return_value=response,
    ) as query_mock:
        confirmation, diagnostics = (
            node.request_autonomous_panorama_target_confirmation(
                "饮水机",
                snapshot,
            )
        )

    assert confirmation is not None
    assert confirmation["object_exists"] is True
    assert diagnostics["found"] is True
    assert diagnostics["image_width"] == 160
    assert diagnostics["image_height"] == 80
    request_images = query_mock.call_args[0][2]
    assert len(request_images) == 1
    assert "TARGET_CONFIRM" in request_images[0]["label"]
    decoded = cv2.imdecode(
        np.frombuffer(
            request_images[0]["jpeg"],
            dtype=np.uint8,
        ),
        cv2.IMREAD_COLOR,
    )
    assert decoded.shape == image.shape
    confirmation_prompt = query_mock.call_args[0][1]
    assert "不要受上一轮选路回答" in confirmation_prompt
    assert "出水结构" in confirmation_prompt
    assert "普通柜门" in confirmation_prompt
    assert "不能选择门、柜体" in confirmation_prompt


def test_panorama_target_prompt_requests_metric_distance_estimate():
    node = VlmPixelShadow.__new__(VlmPixelShadow)

    prompt = node.panorama_target_prompt("蓝色塑料瓶")

    assert '"estimated_distance_m":1.20' in prompt
    assert "不能把框底射线延伸到远处地板" in prompt


def test_parse_panorama_target_response_requires_consistent_detection():
    negative = parse_panorama_target_response(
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

    positive = parse_panorama_target_response(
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
    assert parse_panorama_target_response(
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
    assert parse_panorama_target_response(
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


def _new_vlm_task_node():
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
        hsgm_vlm_image_width=64,
        geometric_click_min_range_m=0.35,
        geometric_click_max_range_m=5.5,
        geometric_click_clearance_m=0.28,
        geometric_click_semantic_clearance_m=0.50,
        geometric_click_snap_max_m=1.25,
        global_plan_robot_radius_m=0.12,
        agent_goal_reached_radius_m=0.75,
    )
    node.status_pub = _RecordingPublisher()
    node.marker_pub = _RecordingPublisher()
    node.goal_pub = object()
    node.busy = True
    node.task_generation = 0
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
    node.latest_geometric_global_bev_image = None
    node.latest_geometric_global_bev_meta = None
    node.latest_geometric_global_bev_header = None
    node.latest_geometric_global_bev_candidates = []
    node.latest_geometric_global_bev_frontiers = []
    node.semantic_objects = []
    node.semantic_objects_updated_at = 0.0
    node.latest_odom = None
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



def test_mission_start_starts_autonomous_navigation():
    node = _new_vlm_task_node()
    node.selection_mode = "agent"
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


def test_removed_navigation_mode_commands_are_ignored():
    node = _new_vlm_task_node()
    node.selection_mode = "agent"

    for mode in ("front", "bev", "panorama", "fused"):
        node.approval_callback(
            SimpleNamespace(
                data=json.dumps(
                    {
                        "command": "selection_mode",
                        "mode": mode,
                    }
                )
            )
        )

    node.approval_callback(
        SimpleNamespace(
            data=json.dumps(
                {
                    "command": "action_selection_strategy",
                    "strategy": "candidates",
                }
            )
        )
    )

    assert node.selection_mode == "agent"
    assert not hasattr(node, "action_selection_strategy")


def test_removed_start_stop_and_preview_commands_do_not_change_task_state():
    node = _new_vlm_task_node()
    node.start_auto_mode = MagicMock()
    node.start_instruction_decomposition = MagicMock()
    node.cancel_all_tasks = MagicMock()

    payloads = (
        {"command": "auto_start"},
        {"command": "auto_stop"},
        {
            "command": "mission_decompose",
            "instruction": "找到白色大门",
        },
        {"command": "mission_stop"},
    )
    for payload in payloads:
        node.approval_callback(
            SimpleNamespace(data=json.dumps(payload))
        )

    node.start_auto_mode.assert_not_called()
    node.start_instruction_decomposition.assert_not_called()
    node.cancel_all_tasks.assert_not_called()


def test_autonomous_rotation_is_dispatched_without_manual_approval():
    node = _new_vlm_task_node()
    node.busy = False
    node.auto_active = True
    node.auto_phase = "selecting"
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
    assert node.auto_rotation_count == 1
    assert node.auto_rotation_total_deg == 30.0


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
        "semantic_objects": [],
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
        "geometric_candidates": [],
        "frontier_candidates": [],
    }

    def fake_append_panorama(
        images,
        reference_stamp,
        candidates=None,
        **kwargs
    ):
        images.append(
            {
                "label": "IMAGE 3 PANORAMA",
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
    assert len(images) == 3
    assert "GEOMETRIC GLOBAL BEV" in images[1]["label"]
    assert "PANORAMA" in images[2]["label"]
    assert "几何全局 BEV" in prompt
    assert "本轮不提供独立物体类别地图" in prompt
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
        "semantic_objects": [],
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
            ]
        )
        return {
            "geometry_number": 2,
            "panorama_number": 3,
            "prompt_block": "几何图和全景必须联合判断。",
        }

    def fake_panorama(
        images,
        reference_stamp,
        candidates=None,
        **kwargs
    ):
        images.append(
            {
                "label": "IMAGE 3 PANORAMA",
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
    assert len(images) == 3
    assert "GEOMETRIC GLOBAL BEV" in images[1]["label"]
    assert "PANORAMA" in images[2]["label"]
    assert "几何图和全景必须联合判断" in prompt
    assert "返回历史固定位置时" in prompt


def test_subtask_verification_completes_near_return_start():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        vlm_image_width=64,
        vlm_jpeg_quality=80,
        front_wall_stop_distance=0.8,
        front_min_safe_distance=0.45,
        agent_return_start_accept_radius_m=1.8,
    )
    header = Header(stamp=Time(sec=100, nanosec=0))
    subtask = {
        "task": "沿着历史轨迹向反方向移动，寻找最初的出发位置",
        "success": "已经回到最初的出发位置附近并停稳",
        "completed": False,
    }
    node.latest_image = np.zeros((32, 64, 3), dtype=np.uint8)
    node.latest_image_header = header
    node.navigation_instruction = "回到一开始出发的地方"
    node.subtask_start_pose = (5.0, 3.0, 0.0)
    node.previous_mission_start_pose = (0.44, 0.19, -0.1)
    node.session_start_pose = (0.50, 0.10, 0.0)
    node.latest_odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(
                    x=-1.02,
                    y=-0.12,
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
    node.instruction_tasks = [subtask]
    node.front_clearance = lambda: {"distance_m": 0.50}
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    node.snapshot_vlm_bev = lambda: {
        "semantic_objects": [],
    }

    def fake_global(
        images,
        snapshot,
        reference_stamp,
        **kwargs
    ):
        images.append(
            {
                "label": "IMAGE 2 GEOMETRIC GLOBAL BEV",
                "jpeg": b"geometry",
            }
        )
        return {
            "geometry_number": 2,
            "panorama_number": 3,
            "prompt_block": "返回起点时依据距离容差和停稳状态判断。",
        }

    def fake_panorama(
        images,
        reference_stamp,
        candidates=None,
        **kwargs
    ):
        images.append(
            {
                "label": "IMAGE 3 PANORAMA",
                "jpeg": b"panorama",
            }
        )
        return "全景说明", []

    node.append_autonomous_global_bev_observations = fake_global
    node.append_vlm_panorama = fake_panorama
    with patch(
        "vlm_pixel_shadow.query_json",
        return_value={
            "completed": False,
            "bev_structure_matches": False,
            "target_object_visible": False,
            "confidence": 0.75,
            "reason": "尚未精确重合",
        },
    ) as query_mock:
        result = node.verify_subtask_completion(0, subtask)

    assert result["completed"] is True
    assert result["vlm_completed"] is False
    assert result["completion_override"] == (
        "return_to_origin_tolerance"
    )
    assert result["return_to_origin"]["within_tolerance"] is True
    assert "已进入出发区域附近" in result["reason"]
    prompt = query_mock.call_args[0][1]
    assert "允许进入其 1.80 米范围内" in prompt
    assert "必须判定 completed=true" in prompt


def test_selected_target_is_drawn_on_geometric_global_bev():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.hsgm_render_lock = threading.Lock()
    node.last_hsgm_render_at = 0.0
    node.args = SimpleNamespace(
        hsgm_render_interval=10.0,
        hsgm_output_size=512,
        hsgm_candidate_min_range_m=0.5,
        hsgm_candidate_max_range_m=5.0,
        hsgm_max_candidates=5,
        hsgm_semantic_clearance_m=0.3,
    )
    header = Header(stamp=Time(sec=100, nanosec=0))
    node.latest_global_bev_image = np.zeros(
        (32, 32, 3),
        dtype=np.uint8,
    )
    node.latest_global_bev_meta = {
        "center_x": 0.0,
        "center_y": 0.0,
        "view_range_m": 10.0,
    }
    node.latest_global_bev_header = header
    node.semantic_objects = []
    node.semantic_objects_updated_at = 0.0
    node.hsgm_display_target = (2.0, -3.0)
    node.detected_target = None
    node.latest_fused_global_candidates = []
    node.latest_fused_candidate_stability = {}
    node.odometry_trajectory = []
    node.latest_odom = None
    node.latest_geometric_global_bev_image = None
    node.latest_geometric_global_bev_header = None
    node.latest_geometric_global_bev_meta = None
    node.latest_geometric_global_bev_candidates = []
    node.latest_geometric_global_bev_frontiers = []
    node.hsgm_geometry_image_pub = SimpleNamespace(
        publish=lambda *_: None
    )
    node.hsgm_geometry_meta_pub = SimpleNamespace(
        publish=lambda *_: None
    )
    render_calls = []

    def fake_render(
        global_image,
        global_meta,
        **kwargs,
    ):
        render_calls.append(dict(kwargs))
        return (
            np.zeros((512, 512, 3), dtype=np.uint8),
            {
                "stamp": 100.0,
                "candidates": [],
                "frontier_candidates": [],
                "center_x": 0.0,
                "center_y": 0.0,
                "view_range_m": 10.0,
            },
            {},
        )

    with patch(
        "vlm_pixel_shadow.render_hsgm_base",
        return_value=({}, {}, {}),
    ), patch(
        "vlm_pixel_shadow.build_geometric_frontier_candidates",
        return_value=[],
    ), patch(
        "vlm_pixel_shadow.render_hsgm_bev",
        side_effect=fake_render,
    ), patch.object(
        node,
        "panorama_road_geometric_projection",
        return_value=(None, {}),
    ), patch(
        "vlm_pixel_shadow.bgr_to_image_message",
        return_value="image-message",
    ):
        node.render_hsgm_view(force=True)

    assert len(render_calls) == 1
    assert render_calls[0]["target_world"] == [2.0, -3.0]
    assert render_calls[0]["target_label"] == "VLM POINT"
    assert render_calls[0]["title_text"] == "GEOMETRIC GLOBAL BEV"


def test_vlm_maps_current_panorama_road_mask_to_geometry_grid():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.args = SimpleNamespace(
        panorama_road_max_mask_age=0.75,
        panorama_road_map_max_range_m=8.0,
        panorama_road_map_sample_width=320,
        panorama_road_map_grid_size=101,
    )
    calibration_matrix = np.eye(4, dtype=np.float64)
    calibration_matrix[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    calibration_matrix[:3, 3] = [0.0, 0.0, 0.45]
    calibration = PanoramaCalibration(
        width=360,
        height=180,
        forward_column=180.0,
        horizon_row=90.0,
        horizontal_fov_deg=360.0,
        vertical_fov_deg=180.0,
        body_from_panorama=calibration_matrix,
    )
    u, v, valid = project_body_points_to_panorama(
        calibration,
        [[2.0, 0.0, -0.45]],
    )
    assert valid[0]
    road_mask = np.zeros((180, 360), dtype=bool)
    center_u = int(round(float(u[0])))
    center_v = int(round(float(v[0])))
    road_mask[
        center_v - 2:center_v + 3,
        center_u - 2:center_u + 3,
    ] = True
    road_result = SimpleNamespace(
        mask=road_mask,
        sequence=12,
        source_stamp_ns=1_000_000_000,
        source_monotonic=10.0,
    )
    node.panorama_road_segmenter = SimpleNamespace(
        latest_result=lambda **kwargs: road_result
    )
    node.candidate_panorama_calibration = lambda: calibration
    node.latest_fused_ground_height_m = -0.45

    overlay, summary = node.panorama_road_geometric_projection(
        {
            "center_x": 0.0,
            "center_y": 0.0,
            "view_range_m": 10.0,
            "robot_x": 0.0,
            "robot_y": 0.0,
            "robot_yaw": 0.0,
        },
        now=10.1,
    )

    assert overlay is not None
    assert np.any(overlay)
    assert overlay[50, 70]
    assert summary["available"] is True
    assert summary["visual_overlay_only"] is True
    assert summary["does_not_modify_navigation_masks"] is True
    assert summary["road_mask_sequence"] == 12
    assert summary["projection"]["mapped_points"] > 0
    assert summary["rasterization"]["points_in_map"] > 0
    assert summary["overlay_map_pixels"] > 0
