from pathlib import Path
import hashlib
import socket
import sys
import threading
import time

import pytest


TOOLS = Path(__file__).resolve().parents[4] / "tools"
sys.path.insert(0, str(TOOLS))

from scan_wifi_bridge import (  # noqa: E402
    ClientSession,
    DOWNLINK,
    EncodedFrame,
    PRIORITY_FAST_TOPICS,
    SCAN_RVIZ_TOPICS,
    UDP_HEAVY_TOPIC_NAMES,
    UDP_REALTIME_TOPIC_NAMES,
    UDP_FRAGMENT_HEADER,
    UDP_FRAGMENT_SIZE,
    UPLINK,
    decode_frame_bytes,
    decode_udp_fragment,
    encode_frame,
    is_heavy_topic,
    recv_exact,
    split_client_topics,
    split_heavy_transports,
    split_realtime_transports,
    udp_frame_fragments,
)


def test_task_cancel_is_forwarded_from_workstation_to_go2():
    assert any(
        topic.name == "/planning/task_cancel"
        and topic.type_name == "std_msgs/msg/Bool"
        for topic in DOWNLINK
    )


def test_rviz_profile_includes_rendered_occupancy_and_inflation_maps():
    assert "/LIO/clouds_lidar" in SCAN_RVIZ_TOPICS
    assert "/LIO/odom_vehicle" in SCAN_RVIZ_TOPICS
    assert "/LIO/pose_reset_epoch" in SCAN_RVIZ_TOPICS
    assert "/LIO/pose_reset_epoch" in PRIORITY_FAST_TOPICS
    assert "/LIO/pgo/pose_reset_epoch" in SCAN_RVIZ_TOPICS
    assert "/LIO/pgo/pose_reset_epoch" in PRIORITY_FAST_TOPICS
    assert "/LIO/pgo/map_correction" in SCAN_RVIZ_TOPICS
    assert "/LIO/pgo/map_correction" in PRIORITY_FAST_TOPICS
    assert "/grid_map/occupancy" in SCAN_RVIZ_TOPICS
    assert "/grid_map/occupancy_inflate" in SCAN_RVIZ_TOPICS


def test_lidar_cloud_uses_udp_while_visual_frames_leave_state_stream():
    fast, heavy = split_client_topics(SCAN_RVIZ_TOPICS)
    cloud = next(
        topic for topic in UPLINK
        if topic.name == "/LIO/clouds_lidar"
    )
    occupancy = next(
        topic for topic in UPLINK
        if topic.name == "/grid_map/occupancy"
    )
    inflated = next(
        topic for topic in UPLINK
        if topic.name == "/grid_map/occupancy_inflate"
    )

    expected_visual = {
        "/LIO/clouds_lidar",
        "/grid_map/occupancy",
        "/grid_map/occupancy_inflate",
        "/grid_map/sliding_map_bbox",
        "/goal_point",
        "/self_inflation",
        "/global_list",
        "/optimal_list",
        "/quad_0/path",
    }
    assert heavy == expected_visual
    assert UDP_HEAVY_TOPIC_NAMES == {"/LIO/clouds_lidar"}
    assert "/LIO/odom_vehicle" in fast
    assert "/tf" in fast
    assert PRIORITY_FAST_TOPICS <= fast
    assert not (fast & heavy)
    assert cloud.interval <= 0.20
    assert cloud.compress is True
    assert occupancy.compress is True
    assert inflated.interval >= 1.0
    assert inflated.compress is True

    udp, tcp = split_heavy_transports(heavy, "udp")
    assert udp == {"/LIO/clouds_lidar"}
    assert tcp == expected_visual - {"/LIO/clouds_lidar"}
    assert split_heavy_transports(heavy, "tcp") == (
        set(),
        heavy,
    )
    assert is_heavy_topic("/quad_0/path") is True
    assert is_heavy_topic("/LIO/odom_vehicle") is False


def test_realtime_pose_streams_use_udp_without_weakening_latched_state():
    fast, heavy = split_client_topics(SCAN_RVIZ_TOPICS)

    realtime, tcp_state = split_realtime_transports(
        fast,
        "udp",
    )

    assert UDP_REALTIME_TOPIC_NAMES == {
        "/LIO/odom_vehicle",
        "/tf",
    }
    assert realtime == UDP_REALTIME_TOPIC_NAMES
    assert realtime <= fast
    assert not (realtime & heavy)
    assert "/tf_static" in tcp_state
    assert "/LIO/pose_reset_epoch" in tcp_state
    assert "/LIO/pgo/map_correction" in tcp_state
    assert "/go2/battery_percent" in tcp_state
    assert split_realtime_transports(fast, "tcp") == (
        set(),
        fast,
    )


def test_control_state_is_written_before_visual_frames():
    session = ClientSession(None, ("127.0.0.1", 1))
    visual = EncodedFrame("/quad_0/path", b"visual", True)
    other = EncodedFrame("/robot_description", b"description", False)
    odometry = EncodedFrame("/LIO/odom_vehicle", b"odom", False)
    session.offer(visual)
    session.offer(other)
    session.offer(odometry)

    assert session.pop(0.0) == odometry
    assert session.pop(0.0) == other
    assert session.pop(0.0) == visual


def test_receive_deadline_preserves_partial_frames_but_detects_outage():
    left, right = socket.socketpair()
    left.settimeout(0.05)
    sender = threading.Thread(
        target=lambda: (
            time.sleep(0.12),
            right.sendall(b"complete"),
        ),
        daemon=True,
    )
    sender.start()
    assert recv_exact(
        left,
        len(b"complete"),
        time.monotonic() + 1.0,
    ) == b"complete"

    with pytest.raises(TimeoutError):
        recv_exact(
            left,
            1,
            time.monotonic() + 0.15,
        )

    left.close()
    right.close()


def test_compressed_cloud_frame_round_trips_through_udp_fragments():
    payload = b"".join(
        hashlib.sha256(index.to_bytes(4, "big")).digest()
        for index in range(300)
    )
    wire = encode_frame(
        "/LIO/clouds_lidar",
        "sensor_msgs/msg/PointCloud2",
        payload,
        compress=True,
    )
    datagrams = udp_frame_fragments(17, wire)

    assert len(datagrams) > 1
    assert all(
        len(datagram) <= UDP_FRAGMENT_SIZE + UDP_FRAGMENT_HEADER.size
        for datagram in datagrams
    )

    decoded = [decode_udp_fragment(item) for item in datagrams]
    assert {item[0] for item in decoded} == {17}
    fragments = {
        index: fragment
        for _, index, _, _, fragment in decoded
    }
    rebuilt = b"".join(
        fragments[index]
        for index in range(len(fragments))
    )
    topic, type_name, result = decode_frame_bytes(rebuilt)

    assert topic == "/LIO/clouds_lidar"
    assert type_name == "sensor_msgs/msg/PointCloud2"
    assert result == payload
