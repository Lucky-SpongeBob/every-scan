#!/usr/bin/env python3
"""Bridge the SCAN visualization graph across the Go2 Wi-Fi link.

The Go2 runs this file with --server and keeps its ROS graph on eth0.  The
workstation runs --client with its ROS graph on lo.  Only selected state topics
cross the Wi-Fi link.  Reliable state and goals use TCP; continuous odometry/TF
and large point-cloud frames use separate fragmented UDP channels. The server
supports multiple concurrent clients with per-client topic filters.
"""

import argparse
import collections
import json
import os
import select
import socket
import struct
import threading
import time
import traceback
import zlib
from urllib.request import urlopen

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message, serialize_message

from geometry_msgs.msg import (
    PointStamped,
    PoseStamped,
    PoseWithCovarianceStamped,
    TransformStamped,
    Twist,
)
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Bool, Float32, String, UInt64
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker

MAGIC = b"SCWB"
VERSION = 4
FLAG_ZLIB = 1
HEADER = struct.Struct("!4sBBHHI")
MAX_PAYLOAD = 128 * 1024 * 1024
CLOCK_PROBE = "__scan_wifi_clock_probe__"
CLOCK_ACK = "__scan_wifi_clock_ack__"
CLOCK_APPLY = "__scan_wifi_clock_apply__"
UDP_FRAGMENT_MAGIC = b"SCWU"
UDP_FRAGMENT_HEADER = struct.Struct("!4sIHHI")
UDP_FRAGMENT_SIZE = 1200
UDP_HEAVY_SEND_BUFFER_BYTES = 128 * 1024
UDP_REALTIME_SEND_BUFFER_BYTES = 64 * 1024
UDP_RECEIVE_BUFFER_BYTES = 1024 * 1024
UDP_REALTIME_RECEIVE_BUFFER_BYTES = 256 * 1024
TCP_SOCKET_BUFFER_BYTES = 64 * 1024
TCP_NOTSENT_LOWAT_BYTES = 8 * 1024
UDP_SUBSCRIPTION_KEY = "scan_wifi_udp_v1"
ENABLE_COMPRESSION = False
BATTERY_TOPIC = "/go2/battery_percent"
BATTERY_STATE_URL = os.environ.get(
    "SCAN_BATTERY_STATE_URL",
    "http://192.168.123.18:8766/state.json",
)


class Topic:
    def __init__(
        self, name, type_name, message_cls, profile="reliable", interval=0.0, compress=False
    ):
        self.name = name
        self.type_name = type_name
        self.message_cls = message_cls
        self.profile = profile
        self.interval = interval
        self.compress = compress


UPLINK = [
    Topic("/robot_description", "std_msgs/msg/String", String, "latched"),
    Topic("/joint_states", "sensor_msgs/msg/JointState", JointState, "sensor", 0.05),
    Topic("/tf", "tf2_msgs/msg/TFMessage", TFMessage, "tf"),
    Topic("/tf_static", "tf2_msgs/msg/TFMessage", TFMessage, "latched"),
    Topic("/LIO/odom_vehicle", "nav_msgs/msg/Odometry", Odometry, "sensor"),
    Topic(
        "/LIO/pose_reset_epoch",
        "std_msgs/msg/UInt64",
        UInt64,
        "latched",
    ),
    Topic(
        "/LIO/pgo/pose_reset_epoch",
        "std_msgs/msg/UInt64",
        UInt64,
        "latched",
    ),
    Topic(
        "/LIO/pgo/map_correction",
        "geometry_msgs/msg/TransformStamped",
        TransformStamped,
        "latched",
    ),
    Topic("/go2/imu_yaw", "std_msgs/msg/Float32", Float32, "sensor", 0.02),
    Topic(
        BATTERY_TOPIC,
        "std_msgs/msg/Float32",
        Float32,
        "sensor",
        0.0,
    ),
    Topic("/LIO/odom_imu", "nav_msgs/msg/Odometry", Odometry, "sensor"),
    Topic(
        "/LIO/relocalized/odom_vehicle",
        "nav_msgs/msg/Odometry",
        Odometry,
        "sensor",
    ),
    Topic(
        "/LIO/clouds_lidar",
        "sensor_msgs/msg/PointCloud2",
        PointCloud2,
        "cloud",
        0.18,
        True,
    ),
    Topic("/relocalization/map", "sensor_msgs/msg/PointCloud2", PointCloud2, "latched"),
    Topic("/relocalization/status", "std_msgs/msg/String", String, "latched"),
    Topic("/relocalization/fitness", "std_msgs/msg/Float32", Float32, "latched"),
    Topic(
        "/planning/navigation_status",
        "std_msgs/msg/String",
        String,
        "latched",
    ),
    Topic("/planning/cautious_mode", "std_msgs/msg/Bool", Bool, "latched"),
    Topic(
        "/grid_map/occupancy",
        "sensor_msgs/msg/PointCloud2",
        PointCloud2,
        "cloud",
        0.50,
        True,
    ),
    Topic(
        "/grid_map/occupancy_inflate",
        "sensor_msgs/msg/PointCloud2",
        PointCloud2,
        "cloud",
        1.0,
        True,
    ),
    Topic("/grid_map/sliding_map_bbox", "visualization_msgs/msg/Marker", Marker, "reliable", 0.50),
    Topic("/goal_point", "visualization_msgs/msg/Marker", Marker, "reliable", 0.50),
    Topic("/self_inflation", "visualization_msgs/msg/Marker", Marker, "reliable", 0.50),
    Topic("/global_list", "visualization_msgs/msg/Marker", Marker, "reliable", 0.50),
    Topic("/optimal_list", "visualization_msgs/msg/Marker", Marker, "reliable", 0.50),
    Topic("/quad_0/path", "nav_msgs/msg/Path", Path, "reliable", 0.50),
]

DOWNLINK = [
    Topic("/move_base_simple/goal", "geometry_msgs/msg/PoseStamped", PoseStamped),
    Topic("/planning/mission_goal", "geometry_msgs/msg/PoseStamped", PoseStamped),
    Topic("/planning/navigation_command", "std_msgs/msg/String", String),
    Topic("/clicked_point", "geometry_msgs/msg/PointStamped", PointStamped),
    Topic("/cmd_vel", "geometry_msgs/msg/Twist", Twist),
    Topic("/planning/go2_execution_pause", "std_msgs/msg/Bool", Bool),
    Topic("/planning/task_cancel", "std_msgs/msg/Bool", Bool),
    Topic(
        "/initialpose",
        "geometry_msgs/msg/PoseWithCovarianceStamped",
        PoseWithCovarianceStamped,
    ),
]

TYPE_MAP = {topic.type_name: topic.message_cls for topic in UPLINK + DOWNLINK}
HEAVY_TOPIC_NAMES = frozenset(
    topic.name
    for topic in UPLINK
    if topic.message_cls in (PointCloud2, Path, Marker)
)
UDP_HEAVY_TOPIC_NAMES = frozenset({"/LIO/clouds_lidar"})
PRIORITY_FAST_TOPICS = frozenset(
    {
        "/tf",
        "/tf_static",
        "/LIO/odom_vehicle",
        "/LIO/pose_reset_epoch",
        "/LIO/pgo/pose_reset_epoch",
        "/LIO/pgo/map_correction",
        BATTERY_TOPIC,
        "/planning/navigation_status",
    }
)
UDP_REALTIME_TOPIC_NAMES = frozenset(
    {
        "/tf",
        "/LIO/odom_vehicle",
    }
)
SCAN_RVIZ_TOPICS = frozenset(
    {
        "/robot_description",
        "/tf",
        "/tf_static",
        "/LIO/odom_vehicle",
        "/LIO/pose_reset_epoch",
        "/LIO/pgo/pose_reset_epoch",
        "/LIO/pgo/map_correction",
        BATTERY_TOPIC,
        "/planning/navigation_status",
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
)
RELOCALIZATION_TOPICS = frozenset(
    {
        "/robot_description",
        "/tf",
        "/tf_static",
        "/LIO/odom_vehicle",
        "/LIO/odom_imu",
        "/LIO/relocalized/odom_vehicle",
        "/LIO/clouds_lidar",
        "/relocalization/map",
        "/relocalization/status",
        "/relocalization/fitness",
        "/grid_map/occupancy",
        "/goal_point",
        "/optimal_list",
        "/quad_0/path",
    }
)
TOPIC_PROFILES = {
    "rviz": SCAN_RVIZ_TOPICS,
    "relocalization": RELOCALIZATION_TOPICS,
}


def is_heavy_topic(topic):
    return topic in HEAVY_TOPIC_NAMES


def is_priority_fast_topic(topic):
    return topic in PRIORITY_FAST_TOPICS


EncodedFrame = collections.namedtuple(
    "EncodedFrame",
    ("topic", "wire", "heavy"),
)


def make_qos(profile):
    if profile == "latched":
        return QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
    if profile == "tf":
        return QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
    if profile == "sensor":
        return QoSProfile(depth=3, reliability=ReliabilityPolicy.BEST_EFFORT)
    if profile == "cloud":
        return QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    return QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)


def output_qos(profile):
    if profile == "latched":
        return make_qos("latched")
    if profile == "cloud" or profile == "sensor":
        if profile == "cloud":
            return QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        return QoSProfile(depth=3, reliability=ReliabilityPolicy.RELIABLE)
    if profile == "reliable":
        return make_qos("latched")
    return make_qos(profile)


def encode_frame(topic, type_name, payload, compress=False):
    flags = 0
    if (ENABLE_COMPRESSION or compress) and len(payload) > 512:
        compressed = zlib.compress(payload, 1)
        if len(compressed) < len(payload):
            payload = compressed
            flags |= FLAG_ZLIB
    topic_bytes = topic.encode("utf-8")
    type_bytes = type_name.encode("utf-8")
    if len(topic_bytes) > 65535 or len(type_bytes) > 65535:
        raise ValueError("topic/type name too long")
    return (
        HEADER.pack(MAGIC, VERSION, flags, len(type_bytes), len(topic_bytes), len(payload))
        + type_bytes
        + topic_bytes
        + payload
    )


def recv_exact(sock, size, deadline=None):
    chunks = []
    remaining = size
    while remaining:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("bridge receive timed out")
        try:
            chunk = sock.recv(remaining)
        except socket.timeout:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("bridge receive timed out")
            continue
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(sock, deadline=None):
    header = recv_exact(sock, HEADER.size, deadline)
    if header is None:
        return None
    magic, version, flags, type_size, topic_size, payload_size = HEADER.unpack(header)
    if magic != MAGIC or version != VERSION or payload_size > MAX_PAYLOAD:
        raise ValueError("invalid bridge frame")
    type_bytes = recv_exact(sock, type_size, deadline)
    topic_bytes = recv_exact(sock, topic_size, deadline)
    payload = recv_exact(sock, payload_size, deadline)
    if type_bytes is None or topic_bytes is None or payload is None:
        return None
    if flags & FLAG_ZLIB:
        payload = zlib.decompress(payload)
    return topic_bytes.decode("utf-8"), type_bytes.decode("utf-8"), payload


def decode_frame_bytes(wire):
    """Decode one complete bridge frame received as a UDP byte string."""
    if len(wire) < HEADER.size:
        raise ValueError("short bridge frame")
    magic, version, flags, type_size, topic_size, payload_size = (
        HEADER.unpack_from(wire)
    )
    if magic != MAGIC or version != VERSION or payload_size > MAX_PAYLOAD:
        raise ValueError("invalid bridge frame")
    offset = HEADER.size
    type_end = offset + type_size
    topic_end = type_end + topic_size
    payload_end = topic_end + payload_size
    if payload_end != len(wire):
        raise ValueError("bridge frame length mismatch")
    type_name = wire[offset:type_end].decode("utf-8")
    topic = wire[type_end:topic_end].decode("utf-8")
    payload = wire[topic_end:payload_end]
    if flags & FLAG_ZLIB:
        payload = zlib.decompress(payload)
    return topic, type_name, payload


def udp_frame_fragments(sequence, wire):
    """Split one encoded bridge frame into MTU-safe UDP datagrams."""
    fragments = [
        wire[offset:offset + UDP_FRAGMENT_SIZE]
        for offset in range(0, len(wire), UDP_FRAGMENT_SIZE)
    ]
    if not fragments or len(fragments) > 65535:
        raise ValueError("bridge frame cannot be UDP-fragmented")
    return [
        UDP_FRAGMENT_HEADER.pack(
            UDP_FRAGMENT_MAGIC,
            int(sequence) & 0xFFFFFFFF,
            index,
            len(fragments),
            len(wire),
        ) + fragment
        for index, fragment in enumerate(fragments)
    ]


def decode_udp_fragment(datagram):
    """Return sequence, index, count, total size and payload for one slice."""
    if len(datagram) <= UDP_FRAGMENT_HEADER.size:
        raise ValueError("short UDP bridge fragment")
    magic, sequence, index, count, total_size = (
        UDP_FRAGMENT_HEADER.unpack_from(datagram)
    )
    if (
        magic != UDP_FRAGMENT_MAGIC
        or count <= 0
        or index >= count
        or total_size > MAX_PAYLOAD
    ):
        raise ValueError("invalid UDP bridge fragment")
    return (
        sequence,
        index,
        count,
        total_size,
        datagram[UDP_FRAGMENT_HEADER.size:],
    )


def tune_udp_socket(
    sock,
    *,
    send_buffer_bytes=UDP_HEAVY_SEND_BUFFER_BYTES,
    receive_buffer_bytes=UDP_RECEIVE_BUFFER_BYTES,
):
    """Bound queued stale traffic while retaining one complete frame."""
    for option, value in (
        (socket.SO_SNDBUF, send_buffer_bytes),
        (socket.SO_RCVBUF, receive_buffer_bytes),
    ):
        try:
            sock.setsockopt(
                socket.SOL_SOCKET,
                option,
                int(value),
            )
        except OSError:
            pass


def tune_tcp_socket(sock):
    """Keep stale reliable-frame queues small and detect dead peers."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(
                socket.SOL_SOCKET,
                option,
                TCP_SOCKET_BUFFER_BYTES,
            )
        except OSError:
            pass
    try:
        sock.setsockopt(
            socket.IPPROTO_TCP,
            getattr(socket, "TCP_NOTSENT_LOWAT", 25),
            TCP_NOTSENT_LOWAT_BYTES,
        )
    except OSError:
        pass
    for option_name, value in (
        ("TCP_KEEPIDLE", 10),
        ("TCP_KEEPINTVL", 3),
        ("TCP_KEEPCNT", 3),
    ):
        option = getattr(socket, option_name, None)
        if option is None:
            continue
        try:
            sock.setsockopt(socket.IPPROTO_TCP, option, value)
        except OSError:
            pass


class ClientSession:
    def __init__(self, conn, peer, subscriptions=None):
        self.conn = conn
        self.peer = peer
        self.subscriptions = subscriptions
        self.stop_event = threading.Event()
        self._condition = threading.Condition()
        self._priority_pending = collections.OrderedDict()
        self._fast_pending = collections.OrderedDict()
        self._heavy_pending = collections.OrderedDict()
        self._fast_burst = 0
        self._fast_burst_limit = 8
        self._writer = None
        self.sent = 0

    def accepts(self, topic):
        return self.subscriptions is None or topic in self.subscriptions

    def offer(self, frame):
        if not self.accepts(frame.topic):
            return
        with self._condition:
            if self.stop_event.is_set():
                return
            if frame.heavy:
                pending = self._heavy_pending
            elif is_priority_fast_topic(frame.topic):
                pending = self._priority_pending
            else:
                pending = self._fast_pending
            pending[frame.topic] = frame
            pending.move_to_end(frame.topic)
            self._condition.notify()

    def pop(self, timeout):
        with self._condition:
            if (
                not self._priority_pending
                and not self._fast_pending
                and not self._heavy_pending
                and not self.stop_event.is_set()
            ):
                self._condition.wait(timeout)
            if (
                not self._priority_pending
                and not self._fast_pending
                and not self._heavy_pending
            ):
                return None
            # Odometry, TF and battery must never sit behind RViz markers or
            # a long planner path in the TCP writer.
            if self._priority_pending:
                return self._priority_pending.popitem(last=False)[1]
            send_fast = bool(self._fast_pending) and (
                not self._heavy_pending
                or self._fast_burst < self._fast_burst_limit
            )
            if send_fast:
                self._fast_burst += 1
                return self._fast_pending.popitem(last=False)[1]
            self._fast_burst = 0
            return self._heavy_pending.popitem(last=False)[1]

    def start(self):
        self._writer = threading.Thread(
            target=self._write_loop,
            name="bridge-client-%s" % (self.peer,),
            daemon=True,
        )
        self._writer.start()

    def _write_loop(self):
        while not self.stop_event.is_set() and rclpy.ok():
            item = self.pop(0.5)
            if item is None:
                continue
            try:
                self.conn.sendall(item.wire)
                self.sent += 1
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
        self.close()

    def close(self):
        self.stop_event.set()
        with self._condition:
            self._priority_pending.clear()
            self._fast_pending.clear()
            self._heavy_pending.clear()
            self._condition.notify_all()


class UdpClientSession:
    """Stateless latest-frame UDP sender for one heavy-topic client."""

    def __init__(self, sock, peer, subscriptions):
        self.sock = sock
        self.peer = peer
        self.subscriptions = set(subscriptions)
        self.last_seen = time.monotonic()
        self.sent = 0
        self.dropped_frames = 0
        self._sequence = 0
        self._send_lock = threading.Lock()
        self._closed = False

    def accepts(self, topic):
        return topic in self.subscriptions

    def offer(self, frame):
        if self._closed or not self.accepts(frame.topic):
            return
        self._sequence = (self._sequence + 1) & 0xFFFFFFFF
        if self._sequence == 0:
            self._sequence = 1
        try:
            fragments = udp_frame_fragments(
                self._sequence,
                frame.wire,
            )
            with self._send_lock:
                for datagram in fragments:
                    self.sock.sendto(datagram, self.peer)
            self.sent += 1
        except (OSError, ValueError):
            self.dropped_frames += 1

    def close(self):
        self._closed = True


class FrameStore:
    SNAPSHOT_MAX_AGE = 2.0

    def __init__(self, known_topics=()):
        self._lock = threading.Lock()
        self._latest = collections.OrderedDict()
        self._sessions = set()
        self._known_topics = frozenset(known_topics)
        self._topic_clients = {}

    def wants(self, topic):
        with self._lock:
            return self._topic_clients.get(topic, 0) > 0

    def add_client(self, session):
        with self._lock:
            if session in self._sessions:
                return set()
            self._sessions.add(session)
            topics = (
                self._known_topics
                if session.subscriptions is None
                else session.subscriptions & self._known_topics
            )
            added = set()
            for topic in topics:
                count = self._topic_clients.get(topic, 0)
                if count == 0:
                    added.add(topic)
                self._topic_clients[topic] = count + 1
            return added

    def remove_client(self, session):
        with self._lock:
            if session not in self._sessions:
                return set()
            self._sessions.discard(session)
            topics = (
                self._known_topics
                if session.subscriptions is None
                else session.subscriptions & self._known_topics
            )
            removed = set()
            for topic in topics:
                count = self._topic_clients.get(topic, 0)
                if count <= 1:
                    self._topic_clients.pop(topic, None)
                    removed.add(topic)
                else:
                    self._topic_clients[topic] = count - 1
            return removed

    def snapshot(self, session):
        now = time.monotonic()
        with self._lock:
            items = list(self._latest.values())
        return [
            item
            for timestamp, item, persistent in items
            if session.accepts(item.topic)
            and (persistent or now - timestamp <= self.SNAPSHOT_MAX_AGE)
        ]

    def push(self, frame, persistent=False):
        topic = frame.topic
        with self._lock:
            self._latest[topic] = (time.monotonic(), frame, persistent)
            self._latest.move_to_end(topic)
            sessions = tuple(self._sessions)
        for session in sessions:
            session.offer(frame)


def clock_frame(topic, value):
    return encode_frame(topic, "clock", ("%.9f" % value).encode("ascii"))


def clock_ack_frame(value, topics):
    payload = json.dumps(
        {
            "time": value,
            "topics": None if topics is None else sorted(topics),
        },
        separators=(",", ":"),
    ).encode("ascii")
    return encode_frame(CLOCK_ACK, "clock", payload)


def clock_ack_value(payload):
    data = json.loads(payload.decode("ascii"))
    topics = data.get("topics")
    if topics is None:
        return float(data["time"]), None
    if not isinstance(topics, list):
        raise ValueError("clock topic filter must be a list")
    return float(data["time"]), {str(topic) for topic in topics}


def synchronize_clock(conn):
    probe_sent = time.time()
    conn.sendall(clock_frame(CLOCK_PROBE, probe_sent))
    frame = recv_frame(conn, time.monotonic() + 5.0)
    if frame is None:
        raise ConnectionError("Wi-Fi client disconnected during clock sync")
    topic, type_name, payload = frame
    if topic != CLOCK_ACK or type_name != "clock":
        raise ValueError("unexpected clock response %s (%s)" % (topic, type_name))
    _, subscriptions = clock_ack_value(payload)
    conn.sendall(clock_frame(CLOCK_APPLY, 0.0))
    return subscriptions


class ServerNode(Node):
    def __init__(self):
        super().__init__("scan_wifi_state_server")
        self._uplink_specs = {topic.name: topic for topic in UPLINK}
        self.store = FrameStore(self._uplink_specs)
        self.last_emit = {}
        self._persistent_payloads = {}
        self._subscription_lock = threading.RLock()
        self._callback_group = ReentrantCallbackGroup()
        self._uplink_subscriptions = {}
        self.battery_spec = next(
            topic for topic in UPLINK if topic.name == BATTERY_TOPIC
        )
        self._battery_stop = threading.Event()
        self._last_battery_error = 0.0
        self._downlink_lock = threading.Lock()
        self.downlink = {topic.name: topic for topic in DOWNLINK}
        self.downlink_publishers = {
            topic.name: self.create_publisher(topic.message_cls, topic.name, make_qos("reliable"))
            for topic in DOWNLINK
        }
        threading.Thread(
            target=self.battery_loop,
            name="go2-battery-poller",
            daemon=True,
        ).start()
        self.get_logger().info(
            "SCAN Wi-Fi state server ready (lazy uplink subscriptions)"
        )

    def activate_subscriptions(self, topics):
        activate = sorted(
            topic
            for topic in topics
            if topic != BATTERY_TOPIC and topic in self._uplink_specs
        )
        if not activate:
            return
        with self._subscription_lock:
            for name in activate:
                if name in self._uplink_subscriptions:
                    continue
                spec = self._uplink_specs[name]
                self._uplink_subscriptions[name] = self.create_subscription(
                    spec.message_cls,
                    spec.name,
                    lambda payload, topic=spec: self.on_uplink(topic, payload),
                    make_qos(spec.profile),
                    callback_group=self._callback_group,
                    raw=True,
                )
        self.get_logger().info(
            "active uplink subscriptions: %s" % ", ".join(activate)
        )

    def register_client(self, session):
        with self._subscription_lock:
            added = self.store.add_client(session)
            self.activate_subscriptions(added)

    def unregister_client(self, session):
        with self._subscription_lock:
            released = self.store.remove_client(session)
            self.deactivate_subscriptions(released)

    def deactivate_subscriptions(self, topics):
        release = sorted(
            topic
            for topic in topics
            if topic != BATTERY_TOPIC
        )
        if not release:
            return
        with self._subscription_lock:
            for name in release:
                subscription = self._uplink_subscriptions.pop(name, None)
                if subscription is not None:
                    self.destroy_subscription(subscription)
                    self.last_emit.pop(name, None)
        self.get_logger().info(
            "released uplink subscriptions: %s" % ", ".join(release)
        )

    def battery_loop(self):
        while not self._battery_stop.is_set() and rclpy.ok():
            if self.store.wants(BATTERY_TOPIC):
                try:
                    with urlopen(BATTERY_STATE_URL, timeout=0.8) as response:
                        state = json.loads(response.read(16384))
                    battery = Float32()
                    battery.data = float(
                        max(0.0, min(100.0, float(state["battery_soc"])))
                    )
                    self.on_uplink(self.battery_spec, battery)
                except Exception as exc:
                    now = time.monotonic()
                    if now - self._last_battery_error >= 30.0:
                        self._last_battery_error = now
                        self.get_logger().warning(
                            "battery state unavailable: %s" % exc
                        )
            self._battery_stop.wait(1.0)

    def stop(self):
        self._battery_stop.set()

    def on_uplink(self, spec, msg):
        persistent = spec.profile == "latched"
        if not persistent and not self.store.wants(spec.name):
            return
        now = time.monotonic()
        if spec.interval > 0.0 and now - self.last_emit.get(spec.name, 0.0) < spec.interval:
            return
        self.last_emit[spec.name] = now
        try:
            if isinstance(msg, (bytes, bytearray, memoryview)):
                payload = bytes(msg)
            else:
                payload = serialize_message(msg)
            if persistent:
                if self._persistent_payloads.get(spec.name) == payload:
                    return
                self._persistent_payloads[spec.name] = payload
            frame = EncodedFrame(
                spec.name,
                encode_frame(
                    spec.name,
                    spec.type_name,
                    payload,
                    spec.compress,
                ),
                is_heavy_topic(spec.name),
            )
            self.store.push(frame, persistent)
        except Exception:
            self.get_logger().error("serialize failed for %s\n%s" % (spec.name, traceback.format_exc()))

    def publish_downlink(self, topic, type_name, payload):
        spec = self.downlink.get(topic)
        if spec is None or spec.type_name != type_name:
            self.get_logger().warning("drop unknown downlink %s (%s)" % (topic, type_name))
            return
        try:
            message = deserialize_message(payload, spec.message_cls)
            with self._downlink_lock:
                self.downlink_publishers[topic].publish(message)
            if topic != "/cmd_vel":
                self.get_logger().info("downlink %s -> dog graph" % topic)
        except Exception:
            self.get_logger().error("downlink failed for %s\n%s" % (topic, traceback.format_exc()))


def serve_connection(conn, peer, node, allowed_topics=None):
    tune_tcp_socket(conn)
    conn.settimeout(10.0)
    node.get_logger().info("Wi-Fi client connected: %s" % (peer,))
    try:
        subscriptions = synchronize_clock(conn)
    except Exception:
        node.get_logger().warning("Wi-Fi clock sync failed: %s" % traceback.format_exc())
        conn.close()
        return

    known = {topic.name for topic in UPLINK}
    allowed = (
        None
        if allowed_topics is None
        else set(allowed_topics) & known
    )
    if subscriptions is not None:
        unknown = subscriptions - known
        if unknown:
            node.get_logger().warning(
                "client %s requested unknown topics: %s"
                % (peer, ", ".join(sorted(unknown)))
            )
        subscriptions &= known
    if allowed is not None:
        subscriptions = (
            set(allowed)
            if subscriptions is None
            else subscriptions & allowed
        )

    session = ClientSession(conn, peer, subscriptions)
    node.get_logger().info(
        "Wi-Fi client %s on port %d: native timestamps, topics=%s"
        % (
            peer,
            conn.getsockname()[1],
            "all" if subscriptions is None else len(subscriptions),
        )
    )
    for frame in node.store.snapshot(session):
        session.offer(frame)
    node.register_client(session)
    session.start()
    try:
        conn.settimeout(30.0)
        while not session.stop_event.is_set() and rclpy.ok():
            readable, _, _ = select.select([conn], [], [], 1.0)
            if not readable:
                continue
            frame = recv_frame(conn, time.monotonic() + 5.0)
            if frame is None:
                break
            node.publish_downlink(*frame)
    except (ConnectionResetError, OSError, ValueError):
        if rclpy.ok():
            node.get_logger().warning(
                "Wi-Fi client %s read failed: %s"
                % (peer, traceback.format_exc())
            )
    finally:
        node.unregister_client(session)
        session.close()
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        conn.close()
        node.get_logger().info(
            "Wi-Fi client %s disconnected (sent=%d)" % (peer, session.sent)
        )


def serve_udp_stateless(
    sock,
    node,
    stop_event,
    allowed_topics,
    role,
):
    """Maintain latest-frame UDP subscriptions for loss-tolerant streams."""
    allowed = set(allowed_topics)
    sessions = {}
    expires_after = 8.0
    last_expiry = time.monotonic()
    try:
        while not stop_event.is_set() and rclpy.ok():
            readable, _, _ = select.select([sock], [], [], 0.2)
            if readable:
                while True:
                    try:
                        datagram, peer = sock.recvfrom(4096)
                    except BlockingIOError:
                        break
                    try:
                        request = json.loads(
                            datagram.decode("utf-8")
                        )
                    except (UnicodeDecodeError, ValueError):
                        continue
                    if request.get("bridge") != UDP_SUBSCRIPTION_KEY:
                        continue
                    requested = {
                        str(topic)
                        for topic in (request.get("topics") or [])
                    }
                    subscriptions = requested & allowed
                    if not subscriptions:
                        continue
                    now = time.monotonic()
                    existing = sessions.get(peer)
                    if (
                        existing is not None
                        and existing.subscriptions == subscriptions
                    ):
                        existing.last_seen = now
                        continue
                    if existing is not None:
                        node.unregister_client(existing)
                        existing.close()
                    session = UdpClientSession(
                        sock,
                        peer,
                        subscriptions,
                    )
                    session.last_seen = now
                    sessions[peer] = session
                    node.register_client(session)
                    node.get_logger().info(
                        "UDP %s client %s: topics=%s"
                        % (
                            role,
                            peer,
                            ", ".join(sorted(subscriptions)),
                        )
                    )
            now = time.monotonic()
            if now - last_expiry < 1.0:
                continue
            last_expiry = now
            expired = [
                peer
                for peer, session in sessions.items()
                if now - session.last_seen > expires_after
            ]
            for peer in expired:
                session = sessions.pop(peer)
                node.unregister_client(session)
                session.close()
                node.get_logger().info(
                    "UDP %s client %s expired "
                    "(sent=%d, dropped=%d)"
                    % (
                        role,
                        peer,
                        session.sent,
                        session.dropped_frames,
                    )
                )
    finally:
        for peer, session in list(sessions.items()):
            node.unregister_client(session)
            session.close()
            node.get_logger().info(
                "UDP %s client %s disconnected "
                "(sent=%d, dropped=%d)"
                % (
                    role,
                    peer,
                    session.sent,
                    session.dropped_frames,
                )
            )


def run_server(args):
    rclpy.init()
    node = ServerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    heavy_port = int(getattr(args, "heavy_port", 0))
    if heavy_port < 0:
        heavy_port = args.port + 1
    listener_specs = [(args.port, None)]
    if heavy_port > 0 and heavy_port != args.port:
        listener_specs.append((heavy_port, HEAVY_TOPIC_NAMES))
    listeners = []
    for port, allowed_topics in listener_specs:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.bind, port))
        listener.listen(8)
        listener.settimeout(0.2)
        listeners.append((listener, allowed_topics))
    udp_stop = threading.Event()
    udp_sockets = []
    udp_threads = []
    realtime_port = int(getattr(args, "realtime_port", 0))
    udp_channels = {}
    if heavy_port > 0 and heavy_port != args.port:
        udp_channels[heavy_port] = [
            set(HEAVY_TOPIC_NAMES),
            "heavy",
            UDP_HEAVY_SEND_BUFFER_BYTES,
        ]
    if realtime_port > 0 and realtime_port != args.port:
        if realtime_port in udp_channels:
            udp_channels[realtime_port][0].update(
                UDP_REALTIME_TOPIC_NAMES
            )
            udp_channels[realtime_port][1] = "heavy+realtime"
            udp_channels[realtime_port][2] = (
                UDP_REALTIME_SEND_BUFFER_BYTES
            )
        else:
            udp_channels[realtime_port] = [
                set(UDP_REALTIME_TOPIC_NAMES),
                "realtime",
                UDP_REALTIME_SEND_BUFFER_BYTES,
            ]
    for port, (topics, role, send_buffer_bytes) in sorted(
        udp_channels.items()
    ):
        udp_socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM,
        )
        tune_udp_socket(
            udp_socket,
            send_buffer_bytes=send_buffer_bytes,
            receive_buffer_bytes=TCP_SOCKET_BUFFER_BYTES,
        )
        udp_socket.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1,
        )
        udp_socket.bind((args.bind, port))
        udp_socket.setblocking(False)
        udp_sockets.append(udp_socket)
        udp_thread = threading.Thread(
            target=serve_udp_stateless,
            args=(udp_socket, node, udp_stop, topics, role),
            name="bridge-udp-%s" % role,
            daemon=True,
        )
        udp_threads.append(udp_thread)
        udp_thread.start()
    node.get_logger().info(
        "listening on %s state=TCP%d heavy=UDP+TCP%d "
        "realtime=UDP%d "
        "(per-topic compression=%s, multi-client)"
        % (
            args.bind,
            args.port,
            heavy_port,
            realtime_port,
            "on" if ENABLE_COMPRESSION else "per-topic",
        )
    )
    client_threads = set()
    try:
        while rclpy.ok():
            for listener, allowed_topics in listeners:
                try:
                    conn, peer = listener.accept()
                except socket.timeout:
                    continue
                client_threads = {
                    thread for thread in client_threads
                    if thread.is_alive()
                }
                thread = threading.Thread(
                    target=serve_connection,
                    args=(conn, peer, node, allowed_topics),
                    name="bridge-client-%s" % (peer,),
                    daemon=True,
                )
                client_threads.add(thread)
                thread.start()
    except KeyboardInterrupt:
        pass
    finally:
        udp_stop.set()
        for udp_thread in udp_threads:
            udp_thread.join(timeout=1.0)
        for udp_socket in udp_sockets:
            udp_socket.close()
        for listener, _ in listeners:
            listener.close()
        for thread in client_threads:
            thread.join(timeout=1.0)
        node.stop()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


class BoundedQueue:
    def __init__(self, max_items):
        self._condition = threading.Condition()
        self._items = collections.deque()
        self._max_items = max_items
        self._closed = False

    def put(self, item):
        with self._condition:
            if self._closed:
                return
            if len(self._items) >= self._max_items:
                self._items.popleft()
            self._items.append(item)
            self._condition.notify()

    def get(self, timeout):
        with self._condition:
            if not self._items and not self._closed:
                self._condition.wait(timeout)
            if not self._items:
                return None
            return self._items.popleft()

    def clear(self):
        with self._condition:
            self._items.clear()

    def close(self):
        with self._condition:
            self._closed = True
            self._items.clear()
            self._condition.notify_all()


class ClientNode(Node):
    def __init__(self):
        super().__init__("scan_wifi_state_client")
        self._connection = None
        self._connection_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._publisher_lock = threading.Lock()
        self._topic_publishers = {}
        self._priority_queue = BoundedQueue(32)
        self._cloud_queue = BoundedQueue(1)
        self._fast_queue = BoundedQueue(64)
        self._heavy_queue = BoundedQueue(1)
        for topic in DOWNLINK:
            group = ReentrantCallbackGroup()
            self.create_subscription(
                topic.message_cls,
                topic.name,
                lambda msg, spec=topic: self.on_downlink(spec, msg),
                make_qos("reliable"),
                callback_group=group,
            )
        for queue in (
            self._priority_queue,
            self._cloud_queue,
            self._fast_queue,
            self._heavy_queue,
        ):
            threading.Thread(
                target=self.publish_loop,
                args=(queue,),
                daemon=True,
            ).start()
        self.get_logger().info("SCAN Wi-Fi state client ready")

    def enqueue_uplink(self, frame):
        if frame[0] in UDP_HEAVY_TOPIC_NAMES:
            queue = self._cloud_queue
        elif is_heavy_topic(frame[0]):
            queue = self._heavy_queue
        elif is_priority_fast_topic(frame[0]):
            queue = self._priority_queue
        else:
            queue = self._fast_queue
        queue.put(frame)

    def clear_fast_queue(self):
        self._priority_queue.clear()
        self._fast_queue.clear()

    def clear_heavy_queue(self):
        self._heavy_queue.clear()

    def publish_loop(self, queue):
        while rclpy.ok():
            frame = queue.get(0.5)
            if frame is None:
                continue
            try:
                self.publish_uplink(*frame)
            except Exception:
                self.get_logger().error(
                    "uplink publish failed for %s\n%s"
                    % (frame[0], traceback.format_exc())
                )

    def close_publishers(self):
        self._priority_queue.close()
        self._cloud_queue.close()
        self._fast_queue.close()
        self._heavy_queue.close()

    def attach(self, conn):
        with self._connection_lock:
            self._connection = conn

    def detach(self):
        with self._connection_lock:
            self._connection = None

    def on_downlink(self, spec, msg):
        frame = encode_frame(spec.name, spec.type_name, serialize_message(msg))
        with self._connection_lock:
            conn = self._connection
            if conn is None:
                self.get_logger().warning("drop %s: Go2 Wi-Fi bridge disconnected" % spec.name)
                return
            try:
                with self._send_lock:
                    conn.sendall(frame)
                if spec.name != "/cmd_vel":
                    self.get_logger().info("downlink %s -> Go2" % spec.name)
            except OSError as exc:
                self.get_logger().error("send %s failed: %s" % (spec.name, exc))

    def publish_uplink(self, topic, type_name, payload):
        message_cls = TYPE_MAP.get(type_name)
        if message_cls is None:
            self.get_logger().warning("unknown message type %s" % type_name)
            return
        with self._publisher_lock:
            publisher = self._topic_publishers.get(topic)
            if publisher is None:
                spec = next((item for item in UPLINK if item.name == topic), None)
                profile = spec.profile if spec is not None else "reliable"
                qos = output_qos(profile)
                if message_cls is Marker:
                    qos.depth = 10
                publisher = self.create_publisher(message_cls, topic, qos)
                self._topic_publishers[topic] = publisher
        message = deserialize_message(payload, message_cls)
        publisher.publish(message)


def parse_topic_filter(value):
    value = (value or "").strip()
    if not value or value == "all":
        return None
    if value == "none":
        return set()
    if value in TOPIC_PROFILES:
        return set(TOPIC_PROFILES[value])
    return {item.strip() for item in value.split(",") if item.strip()}


def split_client_topics(requested_topics):
    """Separate state/control traffic from large point-cloud frames."""
    known = {topic.name for topic in UPLINK}
    selected = (
        set(known)
        if requested_topics is None
        else set(requested_topics) & known
    )
    heavy = selected & HEAVY_TOPIC_NAMES
    fast = selected - heavy
    return fast, heavy


def split_heavy_transports(heavy_topics, transport):
    """Keep live scans lossy/UDP while sending large maps reliably."""
    if transport == "udp":
        udp_topics = set(heavy_topics) & UDP_HEAVY_TOPIC_NAMES
        return udp_topics, set(heavy_topics) - udp_topics
    return set(), set(heavy_topics)


def split_realtime_transports(fast_topics, transport):
    """Move continuously refreshed pose streams off reliable TCP."""
    selected = set(fast_topics) & UDP_REALTIME_TOPIC_NAMES
    if transport == "udp":
        return selected, set(fast_topics) - selected
    return set(), set(fast_topics)


def run_client(args):
    rclpy.init()
    node = ClientNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    requested_topics = parse_topic_filter(args.topics)
    if requested_topics is not None:
        unknown = requested_topics - {topic.name for topic in UPLINK}
        if unknown:
            node.get_logger().warning(
                "ignoring unknown uplink topics: %s"
                % ", ".join(sorted(unknown))
            )
        requested_topics &= {topic.name for topic in UPLINK}
    fast_topics, heavy_topics = split_client_topics(requested_topics)
    heavy_port = int(getattr(args, "heavy_port", -1))
    if heavy_port < 0:
        heavy_port = args.port + 1
    if heavy_port <= 0:
        fast_topics |= heavy_topics
        heavy_topics = set()
    heavy_transport = str(
        getattr(args, "heavy_transport", "udp")
    ).strip().lower()
    if heavy_transport not in ("udp", "tcp"):
        raise ValueError(
            "heavy transport must be udp or tcp"
        )
    realtime_transport = str(
        getattr(args, "realtime_transport", "udp")
    ).strip().lower()
    if realtime_transport not in ("udp", "tcp"):
        raise ValueError(
            "realtime transport must be udp or tcp"
        )
    udp_realtime_topics, fast_topics = (
        split_realtime_transports(
            fast_topics,
            realtime_transport,
        )
    )
    realtime_port = int(getattr(args, "realtime_port", -1))
    if realtime_port < 0:
        realtime_port = args.port + 2
    if realtime_port <= 0 or realtime_port == args.port:
        fast_topics |= udp_realtime_topics
        udp_realtime_topics = set()

    channels = [
        ("state", args.port, fast_topics, True),
    ]
    udp_heavy_topics, tcp_heavy_topics = split_heavy_transports(
        heavy_topics,
        heavy_transport,
    )
    if tcp_heavy_topics:
        channels.append(
            ("heavy", heavy_port, tcp_heavy_topics, False)
        )
    node.get_logger().info(
        "requested uplink topics: %d state + %d heavy + "
        "%d realtime (%d heavy UDP, %d heavy TCP, "
        "%d realtime UDP)"
        % (
            len(fast_topics),
            len(udp_heavy_topics) + len(tcp_heavy_topics),
            len(udp_realtime_topics),
            len(udp_heavy_topics),
            len(tcp_heavy_topics),
            len(udp_realtime_topics),
        )
    )

    idle_timeout = max(
        3.0,
        float(getattr(args, "channel_idle_timeout", 12.0)),
    )
    stop_event = threading.Event()
    active_lock = threading.Lock()
    active_connections = {}
    stats_lock = threading.Lock()
    counters = {"frames": 0, "reported": 0}

    def record_frame():
        with stats_lock:
            counters["frames"] += 1

    def report_loop():
        while not stop_event.wait(10.0):
            with stats_lock:
                total = counters["frames"]
                delta = total - counters["reported"]
                counters["reported"] = total
            node.get_logger().info(
                "uplink frames=%d (+%d in 10s)" % (total, delta)
            )

    def run_channel(role, port, topics, primary):
        while rclpy.ok() and not stop_event.is_set():
            try:
                conn = socket.create_connection(
                    (args.host, port),
                    timeout=5.0,
                )
            except OSError as exc:
                node.get_logger().warning(
                    "waiting for Go2 Wi-Fi bridge %s:%d (%s)"
                    % (args.host, port, exc)
                )
                stop_event.wait(2.0)
                continue
            tune_tcp_socket(conn)
            conn.settimeout(1.0)
            with active_lock:
                active_connections[role] = conn
            node.get_logger().info(
                "connected %s channel to Go2 Wi-Fi bridge %s:%d"
                % (role, args.host, port)
            )
            try:
                while rclpy.ok() and not stop_event.is_set():
                    # A sparse visual/heavy topic can legitimately stay idle
                    # for more than ten seconds.  TCP keepalive detects a
                    # dead link; an idle-but-healthy socket must stay open so
                    # Go2 does not churn subscriptions or drop critical state.
                    frame = recv_frame(conn, None)
                    if frame is None:
                        break
                    topic, type_name, payload = frame
                    if topic == CLOCK_PROBE and type_name == "clock":
                        conn.sendall(
                            clock_ack_frame(time.time(), topics)
                        )
                        continue
                    if topic == CLOCK_APPLY and type_name == "clock":
                        if primary:
                            node.attach(conn)
                        node.get_logger().info(
                            "%s channel timestamps: native Go2 time"
                            % role
                        )
                        continue
                    node.enqueue_uplink((topic, type_name, payload))
                    record_frame()
            except (ConnectionResetError, OSError, ValueError) as exc:
                if rclpy.ok() and not stop_event.is_set():
                    node.get_logger().warning(
                        "%s channel disconnected: %s"
                        % (role, exc)
                    )
            finally:
                with active_lock:
                    if active_connections.get(role) is conn:
                        active_connections.pop(role, None)
                if primary:
                    node.detach()
                    node.clear_fast_queue()
                else:
                    node.clear_heavy_queue()
                try:
                    conn.close()
                except OSError:
                    pass
            stop_event.wait(1.0)

    def run_udp_channel(port, topics, role):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tune_udp_socket(
            sock,
            send_buffer_bytes=UDP_REALTIME_SEND_BUFFER_BYTES,
            receive_buffer_bytes=(
                UDP_RECEIVE_BUFFER_BYTES
                if role == "heavy"
                else UDP_REALTIME_RECEIVE_BUFFER_BYTES
            ),
        )
        sock.bind(("", 0))
        sock.settimeout(0.5)
        expected_host = socket.gethostbyname(args.host)
        subscription = json.dumps(
            {
                "bridge": UDP_SUBSCRIPTION_KEY,
                "topics": sorted(topics),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        node.get_logger().info(
            "subscribing UDP %s channel to Go2 Wi-Fi bridge "
            "%s:%d (%s)"
            % (
                role,
                args.host,
                port,
                ", ".join(sorted(topics)),
            )
        )
        assemblies = collections.OrderedDict()
        next_subscription = 0.0
        last_complete = time.monotonic()
        last_warning = 0.0
        subscription_ok = False
        try:
            while rclpy.ok() and not stop_event.is_set():
                now = time.monotonic()
                if now >= next_subscription:
                    try:
                        sock.sendto(
                            subscription,
                            (expected_host, port),
                        )
                    except OSError as exc:
                        if now - last_warning >= 5.0:
                            node.get_logger().warning(
                                "UDP %s subscription failed: %s"
                                % (role, exc)
                            )
                            last_warning = now
                    next_subscription = now + 2.0
                try:
                    datagram, peer = sock.recvfrom(65535)
                except socket.timeout:
                    if (
                        now - last_complete > idle_timeout
                        and now - last_warning >= 5.0
                    ):
                        node.get_logger().warning(
                            "no complete UDP %s frame for %.1fs"
                            % (role, now - last_complete)
                        )
                        last_warning = now
                    continue
                except OSError as exc:
                    if not stop_event.is_set():
                        node.get_logger().warning(
                            "UDP %s receive failed: %s"
                            % (role, exc)
                        )
                    break
                if (
                    peer[0] != expected_host
                    or peer[1] != port
                ):
                    continue
                if not subscription_ok:
                    subscription_ok = True
                    node.get_logger().info(
                        "UDP %s channel is receiving from %s:%d"
                        % (role, expected_host, port)
                    )
                try:
                    (
                        sequence,
                        index,
                        count,
                        total_size,
                        fragment,
                    ) = decode_udp_fragment(datagram)
                except ValueError:
                    continue
                entry = assemblies.get(sequence)
                if entry is None:
                    entry = {
                        "count": count,
                        "total_size": total_size,
                        "fragments": {},
                        "updated": now,
                    }
                    assemblies[sequence] = entry
                    while len(assemblies) > 8:
                        assemblies.popitem(last=False)
                elif (
                    entry["count"] != count
                    or entry["total_size"] != total_size
                ):
                    continue
                entry["fragments"][index] = fragment
                entry["updated"] = now
                if len(entry["fragments"]) != count:
                    continue
                assemblies.pop(sequence, None)
                wire = b"".join(
                    entry["fragments"][part]
                    for part in range(count)
                )
                if len(wire) != total_size:
                    continue
                try:
                    frame = decode_frame_bytes(wire)
                except (ValueError, zlib.error):
                    continue
                node.enqueue_uplink(frame)
                record_frame()
                last_complete = now
                for old_sequence in [
                    key
                    for key, value in assemblies.items()
                    if now - value["updated"] > 2.0
                ]:
                    assemblies.pop(old_sequence, None)
        finally:
            sock.close()

    threads = []
    for role, port, topics, primary in channels:
        thread = threading.Thread(
            target=run_channel,
            args=(role, port, topics, primary),
            name="bridge-%s-client" % role,
            daemon=True,
        )
        threads.append(thread)
        thread.start()
    if udp_heavy_topics:
        thread = threading.Thread(
            target=run_udp_channel,
            args=(heavy_port, udp_heavy_topics, "heavy"),
            name="bridge-heavy-udp-client",
            daemon=True,
        )
        threads.append(thread)
        thread.start()
    if udp_realtime_topics:
        thread = threading.Thread(
            target=run_udp_channel,
            args=(
                realtime_port,
                udp_realtime_topics,
                "realtime",
            ),
            name="bridge-realtime-udp-client",
            daemon=True,
        )
        threads.append(thread)
        thread.start()
    reporter = threading.Thread(
        target=report_loop,
        name="bridge-stats-client",
        daemon=True,
    )
    reporter.start()
    try:
        while rclpy.ok():
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        with active_lock:
            connections = list(active_connections.values())
        for conn in connections:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for thread in threads:
            thread.join(timeout=1.5)
        node.close_publishers()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    global ENABLE_COMPRESSION
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--server", action="store_true")
    mode.add_argument("--client", action="store_true")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument(
        "--host", default=os.environ.get("GO2_WIFI_HOST", "192.168.76.1")
    )
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument(
        "--heavy-port",
        type=int,
        default=-1,
        help=(
            "separate point-cloud channel port; default is --port + 1; "
            "set 0 to multiplex heavy frames onto the state channel"
        ),
    )
    parser.add_argument(
        "--heavy-transport",
        choices=("udp", "tcp"),
        default="udp",
        help=(
            "transport for point-cloud frames; UDP uses sequenced "
            "MTU-safe fragments"
        ),
    )
    parser.add_argument(
        "--realtime-port",
        type=int,
        default=-1,
        help=(
            "separate UDP odometry/TF channel port; default is "
            "--port + 2; set 0 to force realtime state onto TCP"
        ),
    )
    parser.add_argument(
        "--realtime-transport",
        choices=("udp", "tcp"),
        default="udp",
        help=(
            "transport for continuously refreshed odometry/TF; "
            "UDP drops stale frames instead of blocking later poses"
        ),
    )
    parser.add_argument(
        "--channel-idle-timeout",
        type=float,
        default=12.0,
        help=(
            "seconds without a complete frame before a client channel "
            "reconnects; protects against USB/Wi-Fi adapter resets"
        ),
    )
    # Accept legacy launch commands without restoring their single-IP restriction.
    parser.add_argument("--allow-client", default="", help=argparse.SUPPRESS)
    parser.add_argument(
        "--topics",
        default="rviz",
        help=(
            "client uplink topic profile: rviz (default), relocalization, "
            "all, none, or comma-separated topic names"
        ),
    )
    parser.add_argument("--compress", action="store_true")
    args = parser.parse_args()
    if args.heavy_port < 0:
        args.heavy_port = args.port + 1
    if args.realtime_port < 0:
        args.realtime_port = args.port + 2
    ENABLE_COMPRESSION = args.compress
    if args.server:
        run_server(args)
    else:
        run_client(args)


if __name__ == "__main__":
    main()
