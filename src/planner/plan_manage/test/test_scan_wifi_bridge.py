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
    DOWNLINK,
    SCAN_RVIZ_TOPICS,
    UDP_HEAVY_TOPIC_NAMES,
    UDP_FRAGMENT_HEADER,
    UDP_FRAGMENT_SIZE,
    UPLINK,
    decode_frame_bytes,
    decode_udp_fragment,
    encode_frame,
    recv_exact,
    split_client_topics,
    split_heavy_transports,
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
    assert "/grid_map/occupancy" in SCAN_RVIZ_TOPICS
    assert "/grid_map/occupancy_inflate" in SCAN_RVIZ_TOPICS


def test_lidar_cloud_uses_udp_while_large_maps_stay_reliable():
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

    assert heavy == {
        "/LIO/clouds_lidar",
        "/grid_map/occupancy",
        "/grid_map/occupancy_inflate",
    }
    assert UDP_HEAVY_TOPIC_NAMES == {"/LIO/clouds_lidar"}
    assert "/LIO/odom_vehicle" in fast
    assert not (fast & heavy)
    assert cloud.interval <= 0.20
    assert cloud.compress is True
    assert occupancy.compress is True
    assert inflated.interval >= 1.0
    assert inflated.compress is True

    udp, tcp = split_heavy_transports(heavy, "udp")
    assert udp == {"/LIO/clouds_lidar"}
    assert tcp == {
        "/grid_map/occupancy",
        "/grid_map/occupancy_inflate",
    }
    assert split_heavy_transports(heavy, "tcp") == (
        set(),
        heavy,
    )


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
