#!/usr/bin/env python3
"""Bridge the SCAN visualization graph across the Go2 Wi-Fi link over TCP.

The Go2 runs this file with --server and keeps its ROS graph on eth0.  The
workstation runs --client with its ROS graph on lo.  Only selected state topics
cross the Wi-Fi link; goals are sent back on the same TCP connection. The
server supports multiple concurrent clients with per-client topic filters.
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
    Twist,
)
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Bool, Float32, String
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker

MAGIC = b"SCWB"
VERSION = 3
FLAG_ZLIB = 1
HEADER = struct.Struct("!4sBBHHI")
MAX_PAYLOAD = 128 * 1024 * 1024
CLOCK_PROBE = "__scan_wifi_clock_probe__"
CLOCK_ACK = "__scan_wifi_clock_ack__"
CLOCK_APPLY = "__scan_wifi_clock_apply__"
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
    Topic("/go2/imu_yaw", "std_msgs/msg/Float32", Float32, "sensor", 0.02),
    Topic("/gnss", "std_msgs/msg/String", String, "sensor", 0.10),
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
    Topic("/LIO/clouds_lidar", "sensor_msgs/msg/PointCloud2", PointCloud2, "cloud", 0.20),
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
    Topic("/grid_map/occupancy", "sensor_msgs/msg/PointCloud2", PointCloud2, "cloud", 0.50),
    Topic(
        "/grid_map/occupancy_inflate",
        "sensor_msgs/msg/PointCloud2",
        PointCloud2,
        "cloud",
        1.0,
        True,
    ),
    Topic("/grid_map/sliding_map_bbox", "visualization_msgs/msg/Marker", Marker, "reliable", 0.20),
    Topic("/goal_point", "visualization_msgs/msg/Marker", Marker, "reliable", 0.20),
    Topic("/self_inflation", "visualization_msgs/msg/Marker", Marker, "reliable", 0.20),
    Topic("/global_list", "visualization_msgs/msg/Marker", Marker, "reliable", 0.20),
    Topic("/optimal_list", "visualization_msgs/msg/Marker", Marker, "reliable", 0.20),
    Topic("/quad_0/path", "nav_msgs/msg/Path", Path, "reliable", 0.20),
]

DOWNLINK = [
    Topic("/move_base_simple/goal", "geometry_msgs/msg/PoseStamped", PoseStamped),
    Topic("/planning/mission_goal", "geometry_msgs/msg/PoseStamped", PoseStamped),
    Topic("/planning/navigation_command", "std_msgs/msg/String", String),
    Topic("/clicked_point", "geometry_msgs/msg/PointStamped", PointStamped),
    Topic("/cmd_vel", "geometry_msgs/msg/Twist", Twist),
    Topic("/planning/go2_execution_pause", "std_msgs/msg/Bool", Bool),
    Topic(
        "/initialpose",
        "geometry_msgs/msg/PoseWithCovarianceStamped",
        PoseWithCovarianceStamped,
    ),
]

TYPE_MAP = {topic.type_name: topic.message_cls for topic in UPLINK + DOWNLINK}
HEAVY_TOPIC_NAMES = frozenset(
    topic.name for topic in UPLINK if topic.message_cls is PointCloud2
)
SCAN_RVIZ_TOPICS = frozenset(
    {
        "/robot_description",
        "/tf",
        "/tf_static",
        "/LIO/odom_vehicle",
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
            if deadline is not None:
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


class ClientSession:
    def __init__(self, conn, peer, subscriptions=None):
        self.conn = conn
        self.peer = peer
        self.subscriptions = subscriptions
        self.stop_event = threading.Event()
        self._condition = threading.Condition()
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
            pending = (
                self._heavy_pending if frame.heavy else self._fast_pending
            )
            pending[frame.topic] = frame
            pending.move_to_end(frame.topic)
            self._condition.notify()

    def pop(self, timeout):
        with self._condition:
            if (
                not self._fast_pending
                and not self._heavy_pending
                and not self.stop_event.is_set()
            ):
                self._condition.wait(timeout)
            if not self._fast_pending and not self._heavy_pending:
                return None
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
            self._fast_pending.clear()
            self._heavy_pending.clear()
            self._condition.notify_all()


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


def serve_connection(conn, peer, node):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    conn.settimeout(10.0)
    node.get_logger().info("Wi-Fi client connected: %s" % (peer,))
    try:
        subscriptions = synchronize_clock(conn)
    except Exception:
        node.get_logger().warning("Wi-Fi clock sync failed: %s" % traceback.format_exc())
        conn.close()
        return

    if subscriptions is not None:
        known = {topic.name for topic in UPLINK}
        unknown = subscriptions - known
        if unknown:
            node.get_logger().warning(
                "client %s requested unknown topics: %s"
                % (peer, ", ".join(sorted(unknown)))
            )
        subscriptions &= known

    session = ClientSession(conn, peer, subscriptions)
    node.get_logger().info(
        "Wi-Fi client %s: native timestamps, topics=%s"
        % (
            peer,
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


def run_server(args):
    rclpy.init()
    node = ServerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.bind, args.port))
    server.listen(8)
    server.settimeout(1.0)
    node.get_logger().info(
        "listening on %s:%d (compression=%s, multi-client)"
        % (args.bind, args.port, "on" if ENABLE_COMPRESSION else "off")
    )
    client_threads = set()
    try:
        while rclpy.ok():
            try:
                conn, peer = server.accept()
            except socket.timeout:
                continue
            client_threads = {thread for thread in client_threads if thread.is_alive()}
            thread = threading.Thread(
                target=serve_connection,
                args=(conn, peer, node),
                name="bridge-client-%s" % (peer,),
                daemon=True,
            )
            client_threads.add(thread)
            thread.start()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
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
        for queue in (self._fast_queue, self._heavy_queue):
            threading.Thread(
                target=self.publish_loop,
                args=(queue,),
                daemon=True,
            ).start()
        self.get_logger().info("SCAN Wi-Fi state client ready")

    def enqueue_uplink(self, frame):
        queue = (
            self._heavy_queue
            if is_heavy_topic(frame[0])
            else self._fast_queue
        )
        queue.put(frame)

    def clear_queues(self):
        self._fast_queue.clear()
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


def run_client(args):
    rclpy.init()
    node = ClientNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    count = 0
    last_report = time.monotonic()
    requested_topics = parse_topic_filter(args.topics)
    if requested_topics is not None:
        unknown = requested_topics - {topic.name for topic in UPLINK}
        if unknown:
            node.get_logger().warning(
                "ignoring unknown uplink topics: %s"
                % ", ".join(sorted(unknown))
            )
        requested_topics &= {topic.name for topic in UPLINK}
    node.get_logger().info(
        "requested uplink topics: %s"
        % ("all" if requested_topics is None else len(requested_topics))
    )
    try:
        while rclpy.ok():
            try:
                conn = socket.create_connection((args.host, args.port), timeout=5.0)
            except OSError as exc:
                node.get_logger().warning(
                    "waiting for Go2 Wi-Fi bridge %s:%d (%s)" % (args.host, args.port, exc)
                )
                time.sleep(2.0)
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            conn.settimeout(30.0)
            node.get_logger().info("connected to Go2 Wi-Fi bridge %s:%d" % (args.host, args.port))
            try:
                while rclpy.ok():
                    frame = recv_frame(conn)
                    if frame is None:
                        break
                    topic, type_name, payload = frame
                    if topic == CLOCK_PROBE and type_name == "clock":
                        conn.sendall(
                            clock_ack_frame(time.time(), requested_topics)
                        )
                        continue
                    if topic == CLOCK_APPLY and type_name == "clock":
                        node.attach(conn)
                        node.get_logger().info(
                            "Wi-Fi timestamps: native Go2 time (no offset)"
                        )
                        continue
                    node.enqueue_uplink((topic, type_name, payload))
                    count += 1
                    now = time.monotonic()
                    if now - last_report >= 10.0:
                        node.get_logger().info("uplink frames=%d" % count)
                        last_report = now
            except (ConnectionResetError, OSError, ValueError) as exc:
                if rclpy.ok():
                    node.get_logger().warning("Go2 Wi-Fi bridge disconnected: %s" % exc)
            finally:
                node.detach()
                node.clear_queues()
                conn.close()
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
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
    ENABLE_COMPRESSION = args.compress
    if args.server:
        run_server(args)
    else:
        run_client(args)


if __name__ == "__main__":
    main()
