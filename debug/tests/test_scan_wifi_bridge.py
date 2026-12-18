"""Unit tests for the pure bridge state and queue logic."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import scan_wifi_bridge as bridge  # noqa: E402


def _session(peer, subscriptions):
    return bridge.ClientSession(None, peer, subscriptions)


def test_rviz_profile_excludes_eager_subscription_topics():
    assert bridge.parse_topic_filter("rviz") == set(
        bridge.SCAN_RVIZ_TOPICS
    )
    assert bridge.parse_topic_filter("all") is None
    assert bridge.parse_topic_filter("none") == set()

    for topic in (
        "/joint_states",
        "/go2/imu_yaw",
        "/gnss",
        "/LIO/odom_imu",
        "/LIO/relocalized/odom_vehicle",
        "/planning/cautious_mode",
        "/relocalization/map",
        "/relocalization/status",
        "/relocalization/fitness",
    ):
        assert topic not in bridge.SCAN_RVIZ_TOPICS

    for topic in (
        "/robot_description",
        "/tf",
        "/tf_static",
        "/LIO/clouds_lidar",
        "/LIO/odom_vehicle",
        "/go2/battery_percent",
        "/grid_map/occupancy",
        "/grid_map/occupancy_inflate",
        "/grid_map/sliding_map_bbox",
        "/goal_point",
        "/self_inflation",
        "/global_list",
        "/optimal_list",
        "/quad_0/path",
        "/planning/navigation_status",
    ):
        assert topic in bridge.SCAN_RVIZ_TOPICS


def test_heavy_topics_are_all_pointclouds():
    assert bridge.is_heavy_topic("/LIO/clouds_lidar")
    assert bridge.is_heavy_topic("/grid_map/occupancy")
    assert bridge.is_heavy_topic("/grid_map/occupancy_inflate")
    assert not bridge.is_heavy_topic("/LIO/odom_vehicle")
    assert not bridge.is_heavy_topic("/goal_point")


def test_frame_store_uses_reference_counts_for_client_union():
    known = {"/tf", "/goal_point", "/LIO/clouds_lidar"}
    store = bridge.FrameStore(known)
    first = _session("one", {"/tf", "/goal_point"})
    second = _session("two", {"/goal_point", "/LIO/clouds_lidar"})

    assert store.add_client(first) == {"/tf", "/goal_point"}
    assert store.add_client(second) == {"/LIO/clouds_lidar"}
    assert store.wants("/tf")
    assert store.wants("/goal_point")
    assert store.wants("/LIO/clouds_lidar")

    assert store.remove_client(first) == {"/tf"}
    assert not store.wants("/tf")
    assert store.wants("/goal_point")
    assert store.remove_client(second) == {
        "/goal_point",
        "/LIO/clouds_lidar",
    }
    assert not store.wants("/goal_point")
    assert not store.wants("/LIO/clouds_lidar")


def test_all_subscription_uses_known_topic_set():
    known = {"/tf", "/goal_point"}
    store = bridge.FrameStore(known)
    session = _session("all", None)

    assert store.add_client(session) == known
    assert store.wants("/tf")
    assert store.remove_client(session) == known
    assert not store.wants("/tf")


def test_client_session_prioritizes_fast_frames_and_shares_encoded_bytes():
    session = _session("queue", None)
    heavy = bridge.EncodedFrame(
        "/LIO/clouds_lidar",
        b"cloud-wire-frame",
        True,
    )
    fast = bridge.EncodedFrame(
        "/LIO/odom_vehicle",
        b"odom-wire-frame",
        False,
    )
    other = _session("other", None)

    session.offer(heavy)
    session.offer(fast)
    other.offer(heavy)
    other.offer(fast)

    assert session.pop(0.0) is fast
    assert session.pop(0.0) is heavy
    assert other.pop(0.0) is fast
    assert other.pop(0.0) is heavy


def test_client_session_keeps_only_latest_frame_per_topic():
    session = _session("latest", None)
    old = bridge.EncodedFrame("/LIO/odom_vehicle", b"old", False)
    new = bridge.EncodedFrame("/LIO/odom_vehicle", b"new", False)

    session.offer(old)
    session.offer(new)

    assert session.pop(0.0) is new
    assert session.pop(0.0) is None
