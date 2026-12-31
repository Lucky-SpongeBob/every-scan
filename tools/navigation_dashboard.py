#!/usr/bin/env python3
"""Local web dashboard for diagnosing autonomous navigation decisions."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import threading
import time
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as RosPath
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import Marker, MarkerArray

from navigation_dashboard_state import (
    DashboardState,
    IMAGE_KEYS,
    build_bev_waypoint_route,
    image_content_type,
    parse_json_object,
    quaternion_to_yaw,
)

cv2.setNumThreads(1)


DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "dashboard"
STATIC_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/assets/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/assets/style.css": ("style.css", "text/css; charset=utf-8"),
    "/assets/bjtu-emblem.png": ("assets/bjtu-emblem.png", "image/png"),
}


class ActionError(Exception):
    """A bounded client-facing error for an invalid dashboard action."""

    def __init__(self, message, *, status=400, code="invalid_action"):
        super(ActionError, self).__init__(message)
        self.message = str(message)
        self.status = int(status)
        self.code = str(code)


def header_stamp_seconds(message):
    try:
        stamp = message.header.stamp
        value = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        return value if value > 0.0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def _json_response(handler, payload, status=200):
    data = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-store, max-age=0")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    handler.wfile.write(data)


def _text_response(handler, text, status=200):
    data = str(text).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/plain; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-store, max-age=0")
    handler.end_headers()
    handler.wfile.write(data)


def request_is_same_origin(headers):
    """Reject browser cross-origin mutations while allowing local CLI clients."""
    origin = str(headers.get("Origin") or "").strip()
    if not origin:
        return True
    host = str(headers.get("Host") or "").strip().lower()
    if not host:
        return False
    parsed = urlsplit(origin)
    return (
        parsed.scheme in ("http", "https")
        and parsed.netloc.lower() == host
    )


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """Small dependency-free HTTP handler for the dashboard."""

    dashboard_state = None
    command_handler = None
    static_dir = DEFAULT_STATIC_DIR
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        parsed = urlsplit(self.path)
        path = parsed.path

        if path == "/api/snapshot":
            query = parse_qs(parsed.query)
            after_seq = self._query_int(query, "after_seq", 0)
            limit = self._query_int(query, "limit", 250)
            _json_response(
                self,
                self.dashboard_state.snapshot(
                    after_seq=after_seq,
                    limit=limit,
                ),
            )
            return

        if path == "/api/health":
            snapshot = self.dashboard_state.snapshot(
                after_seq=snapshot_sequence(self.dashboard_state),
                limit=1,
            )
            _json_response(
                self,
                {
                    "ok": True,
                    "images": snapshot["images"],
                    "navigation": snapshot["navigation"],
                },
            )
            return

        if path.startswith("/api/image/"):
            key = path[len("/api/image/"):]
            if key not in IMAGE_KEYS:
                _json_response(
                    self,
                    {"ok": False, "error": "unknown image key"},
                    status=404,
                )
                return
            image = self.dashboard_state.get_image(key)
            if image is None:
                _json_response(
                    self,
                    {"ok": False, "error": "image unavailable"},
                    status=404,
                )
                return
            data = image["data"]
            self.send_response(200)
            self.send_header(
                "Content-Type",
                image_content_type(data, image["content_type"]),
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        asset = STATIC_ASSETS.get(path)
        if asset is not None:
            filename, content_type = asset
            file_path = self.static_dir / filename
            try:
                data = file_path.read_bytes()
            except OSError:
                _text_response(self, "dashboard asset missing", status=503)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; "
                "style-src 'self'; script-src 'self'",
            )
            self.end_headers()
            self.wfile.write(data)
            return

        _json_response(
            self,
            {"ok": False, "error": "not found"},
            status=404,
        )

    def do_POST(self):
        path = urlsplit(self.path).path
        if not request_is_same_origin(self.headers):
            _json_response(
                self,
                {
                    "ok": False,
                    "error": "拒绝跨站控制请求",
                    "error_code": "cross_origin_rejected",
                },
                status=403,
            )
            return
        if path == "/api/clear":
            self.dashboard_state.clear_events()
            _json_response(self, {"ok": True})
            return
        if path == "/api/action":
            try:
                payload = self._read_json_body()
                if self.command_handler is None:
                    raise ActionError(
                        "控制接口尚未初始化",
                        status=503,
                        code="command_handler_unavailable",
                    )
                result = self.command_handler(payload)
            except ActionError as exc:
                _json_response(
                    self,
                    {
                        "ok": False,
                        "error": exc.message,
                        "error_code": exc.code,
                    },
                    status=exc.status,
                )
                return
            _json_response(self, result)
            return
        _json_response(
            self,
            {"ok": False, "error": "not found"},
            status=404,
        )

    def _read_json_body(self):
        content_type = (
            str(self.headers.get("Content-Type") or "")
            .split(";", 1)[0]
            .strip()
            .lower()
        )
        if content_type != "application/json":
            raise ActionError(
                "控制请求必须使用 application/json",
                status=415,
                code="unsupported_content_type",
            )
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            raise ActionError(
                "请求长度无效",
                code="invalid_content_length",
            )
        if length <= 0 or length > 65536:
            raise ActionError(
                "请求内容为空或过大",
                status=413,
                code="invalid_request_size",
            )
        try:
            payload = json.loads(
                self.rfile.read(length).decode("utf-8")
            )
        except (UnicodeDecodeError, ValueError):
            raise ActionError(
                "请求 JSON 无法解析",
                code="invalid_json",
            )
        if not isinstance(payload, dict):
            raise ActionError(
                "请求 JSON 必须是对象",
                code="invalid_json_object",
            )
        return payload

    @staticmethod
    def _query_int(query, key, default):
        values = query.get(key)
        if not values:
            return default
        try:
            return int(values[0])
        except (TypeError, ValueError):
            return default

    def log_message(self, *_args):
        pass


class DashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def snapshot_sequence(state):
    """Return the current sequence without adding an event."""
    return int(state.snapshot(after_seq=0, limit=1)["event_sequence"])


class ImageEncoder(object):
    """Encode the newest ROS Image frame at a bounded, shared frame rate."""

    def __init__(
        self,
        state,
        logger,
        *,
        max_fps=15.0,
        max_width=1280,
        jpeg_quality=80,
    ):
        self.state = state
        self.logger = logger
        self.max_fps = max(0.5, float(max_fps))
        self.max_width = max(0, int(max_width))
        self.jpeg_quality = max(40, min(95, int(jpeg_quality)))
        self._condition = threading.Condition()
        self._frames = {}
        self._versions = {}
        self._encoded_versions = {}
        # Two slots per live camera and one for the geometric map. At 15 fps
        # this allows both cameras to approach their 5 Hz source rate while
        # refreshing the map about 3 times per second.
        self._scan_order = (
            "front_overlay",
            "panorama_overlay",
            "geometric_map",
            "topology_overlay",
            "front_overlay",
            "panorama_overlay",
        )
        self._next_scan_index = 0
        self._stop = threading.Event()
        self._thread = None
        self._last_error = ""

    def start(self):
        self._thread = threading.Thread(
            target=self._run,
            name="navigation-dashboard-image-encoder",
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def submit(self, key, message, topic=""):
        data = bytes(message.data)
        frame = {
            "data": data,
            "topic": str(topic or ""),
            "encoding": str(message.encoding or ""),
            "width": int(message.width),
            "height": int(message.height),
            "step": int(message.step),
            "source_stamp": header_stamp_seconds(message),
        }
        with self._condition:
            self._versions[key] = self._versions.get(key, 0) + 1
            frame["version"] = self._versions[key]
            self._frames[key] = frame
            self._condition.notify()

    def _select_pending_locked(self):
        """Select the next pending frame with weighted round-robin fairness."""
        for offset in range(len(self._scan_order)):
            index = (
                self._next_scan_index + offset
            ) % len(self._scan_order)
            key = self._scan_order[index]
            frame = self._frames.get(key)
            if (
                frame is not None
                and frame["version"]
                != self._encoded_versions.get(key, 0)
            ):
                self._next_scan_index = (
                    index + 1
                ) % len(self._scan_order)
                return key, frame
        return None

    def _run(self):
        interval = 1.0 / self.max_fps
        next_encode = 0.0
        while not self._stop.is_set():
            selected = None
            with self._condition:
                while not self._stop.is_set():
                    selected = self._select_pending_locked()
                    if selected is not None:
                        break
                    self._condition.wait(timeout=0.5)
                if self._stop.is_set():
                    break
            if selected is None:
                continue
            now = time.monotonic()
            delay = next_encode - now
            if delay > 0.0:
                time.sleep(min(delay, 0.25))
            key, frame = selected
            try:
                encoded = self._encode(frame)
            except Exception as exc:
                message = "%s: %s" % (type(exc).__name__, exc)
                if message != self._last_error:
                    self._last_error = message
                    self.logger.warning(
                        "Navigation dashboard could not encode %s: %s"
                        % (key, message)
                    )
                with self._condition:
                    self._encoded_versions[key] = frame["version"]
                continue
            self.state.set_image(
                key,
                encoded,
                content_type="image/jpeg",
                topic=frame["topic"],
                source_stamp=frame["source_stamp"],
                width=frame["width"],
                height=frame["height"],
                encoding=frame["encoding"],
            )
            with self._condition:
                self._encoded_versions[key] = frame["version"]
            next_encode = time.monotonic() + interval

    def _encode(self, frame):
        channels_by_encoding = {
            "bgr8": 3,
            "rgb8": 3,
            "bgra8": 4,
            "rgba8": 4,
            "mono8": 1,
        }
        encoding = str(frame["encoding"]).lower()
        channels = channels_by_encoding.get(encoding)
        if channels is None:
            raise ValueError("unsupported image encoding %r" % encoding)
        width = int(frame["width"])
        height = int(frame["height"])
        step = int(frame["step"])
        if width <= 0 or height <= 0 or step < width * channels:
            raise ValueError("invalid image dimensions")
        row = np.frombuffer(frame["data"], dtype=np.uint8).reshape(
            height,
            step,
        )
        pixels = row[:, : width * channels].reshape(
            height,
            width,
            channels,
        )
        if encoding == "bgr8":
            image = pixels
        elif encoding == "rgb8":
            image = pixels[:, :, ::-1]
        elif encoding == "bgra8":
            image = pixels[:, :, :3]
        elif encoding == "rgba8":
            image = pixels[:, :, 2::-1]
        else:
            image = np.repeat(pixels, 3, axis=2)
        if self.max_width > 0 and image.shape[1] > self.max_width:
            scale = self.max_width / float(image.shape[1])
            image = cv2.resize(
                image,
                (
                    self.max_width,
                    max(1, int(round(image.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        image = np.ascontiguousarray(image)
        ok, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return encoded.tobytes()


class NavigationDashboardNode(Node):
    """ROS subscriptions that feed the dashboard state."""

    def __init__(self, args, state):
        super().__init__("navigation_dashboard")
        self.args = args
        self.state = state
        self._bev_click_publish_lock = threading.Lock()
        self._ignore_own_bev_click_until = 0.0
        self.encoder = ImageEncoder(
            state,
            self.get_logger(),
            max_fps=args.image_max_fps,
            max_width=args.max_image_width,
            jpeg_quality=args.jpeg_quality,
        )
        image_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        map_image_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        status_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.command_pub = self.create_publisher(
            String,
            args.vlm_command_topic,
            10,
        )
        self.task_cancel_pub = self.create_publisher(
            Bool,
            args.task_cancel_topic,
            10,
        )
        self.goal_pub = self.create_publisher(
            PoseStamped,
            args.goal_topic,
            10,
        )
        self.bev_clicked_goal_pub = self.create_publisher(
            PoseStamped,
            args.bev_clicked_goal_topic,
            10,
        )
        self.bev_plan_request_pub = self.create_publisher(
            PoseStamped,
            args.bev_plan_request_topic,
            10,
        )
        self.bev_plan_control_pub = self.create_publisher(
            String,
            args.bev_plan_control_topic,
            10,
        )
        self.bev_goal_marker_pub = self.create_publisher(
            MarkerArray,
            args.bev_goal_marker_topic,
            marker_qos,
        )

        self._subscribe_compressed(
            args.front_raw_topic,
            "front_raw",
            image_qos,
        )
        self._subscribe_image(
            args.front_overlay_topic,
            "front_overlay",
            image_qos,
        )
        self._subscribe_compressed(
            args.panorama_raw_topic,
            "panorama_raw",
            image_qos,
        )
        self._subscribe_image(
            args.panorama_overlay_topic,
            "panorama_overlay",
            image_qos,
        )
        self._subscribe_image(
            args.geometric_map_topic,
            "geometric_map",
            map_image_qos,
        )
        self._subscribe_image(
            args.topology_overlay_topic,
            "topology_overlay",
            image_qos,
        )
        self.create_subscription(
            String,
            args.topology_summary_topic,
            self._topology_summary_callback,
            10,
        )
        self.create_subscription(
            String,
            args.decision_events_topic,
            self._decision_event_callback,
            50,
        )
        self.create_subscription(
            String,
            args.reasoning_topic,
            self._reasoning_callback,
            status_qos,
        )
        self.create_subscription(
            String,
            args.result_topic,
            self._result_callback,
            status_qos,
        )
        self.create_subscription(
            String,
            args.auto_status_topic,
            self._auto_status_callback,
            status_qos,
        )
        self.create_subscription(
            String,
            args.tasks_topic,
            self._tasks_callback,
            status_qos,
        )
        self.create_subscription(
            String,
            args.geometric_meta_topic,
            self._geometric_meta_callback,
            status_qos,
        )
        self.create_subscription(
            String,
            args.bev_plan_status_topic,
            self._bev_plan_status_callback,
            10,
        )
        self.create_subscription(
            RosPath,
            args.bev_plan_path_topic,
            self._bev_plan_path_callback,
            10,
        )
        self.create_subscription(
            RosPath,
            args.bev_waypoint_path_topic,
            self._bev_waypoint_path_callback,
            10,
        )
        self.create_subscription(
            PoseStamped,
            args.bev_clicked_goal_topic,
            self._bev_clicked_goal_callback,
            10,
        )
        self.create_subscription(
            Float32,
            args.battery_topic,
            self._battery_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry,
            args.odom_topic,
            self._odometry_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            String,
            args.navigation_status_topic,
            self._navigation_status_callback,
            10,
        )
        self.encoder.start()

    def _subscribe_compressed(self, topic, key, qos):
        def callback(message):
            data = bytes(message.data)
            declared = str(message.format or "").lower()
            guessed = "image/png" if "png" in declared else "image/jpeg"
            self.state.set_image(
                key,
                data,
                content_type=image_content_type(data, guessed),
                topic=topic,
                source_stamp=header_stamp_seconds(message),
                width=None,
                height=None,
                encoding=str(message.format or ""),
            )

        self.create_subscription(
            CompressedImage,
            topic,
            callback,
            qos,
        )

    def _subscribe_image(self, topic, key, qos):
        def callback(message):
            self.encoder.submit(key, message, topic=topic)

        self.create_subscription(Image, topic, callback, qos)

    def _decision_event_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.ingest_decision_event(payload)

    def _reasoning_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.ingest_reasoning(payload)

    def _result_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.update_latest_status(payload)
        self.state.ingest_result(payload)

    def _auto_status_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.ingest_auto_status(payload)

    def _tasks_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.ingest_instruction_tasks(payload)

    def _geometric_meta_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.ingest_map_meta("geometric", payload)

    def _topology_summary_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.ingest_topology_summary(payload)

    def _bev_plan_status_callback(self, message):
        payload = parse_json_object(message.data)
        self.state.ingest_bev_plan_status(payload)

    @staticmethod
    def _path_points(message):
        points = []
        for pose in list(message.poses or [])[:2000]:
            points.append(
                [
                    float(pose.pose.position.x),
                    float(pose.pose.position.y),
                ]
            )
        return points

    def _bev_plan_path_callback(self, message):
        self.state.ingest_bev_path("path", self._path_points(message))

    def _bev_waypoint_path_callback(self, message):
        self.state.ingest_bev_path(
            "waypoints",
            self._path_points(message),
        )

    def _bev_clicked_goal_callback(self, message):
        with self._bev_click_publish_lock:
            if time.monotonic() <= self._ignore_own_bev_click_until:
                return
        x = float(message.pose.position.x)
        y = float(message.pose.position.y)
        map_key = "geometric"
        target = self.state.select_bev_target(
            map_key,
            x,
            y,
            source="rviz_bev",
        )
        if target is not None:
            self.state.record_command(
                "bev_select",
                "已同步 RViz/BEV  viewer 点击目标 [%.3f, %.3f]"
                % (x, y),
                accepted=True,
                details=target,
            )

    def _battery_callback(self, message):
        self.state.ingest_battery(float(message.data))

    def _odometry_callback(self, message):
        pose = message.pose.pose
        twist = message.twist.twist
        yaw = quaternion_to_yaw(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        linear_speed = (
            float(twist.linear.x) ** 2
            + float(twist.linear.y) ** 2
        ) ** 0.5
        self.state.ingest_odometry(
            x=float(pose.position.x),
            y=float(pose.position.y),
            z=float(pose.position.z),
            yaw=yaw,
            linear_speed=linear_speed,
            yaw_rate=float(twist.angular.z),
            source_stamp=header_stamp_seconds(message),
        )
        advance = self.state.advance_bev_navigation(
            float(pose.position.x),
            float(pose.position.y),
            linear_speed=linear_speed,
            yaw_rate=float(twist.angular.z),
        )
        next_xy = advance.get("next_xy")
        if next_xy:
            self._publish_goal(next_xy[0], next_xy[1])
            self.state.record_command(
                "bev_route_waypoint",
                "BEV 航点队列继续发送 [%.3f, %.3f]"
                % (next_xy[0], next_xy[1]),
                accepted=True,
                details={"target_xy": next_xy},
            )
        elif advance.get("completed"):
            self.state.record_command(
                "bev_route_completed",
                "BEV 点选导航已到达目标附近并停稳",
                accepted=True,
            )

    def _navigation_status_callback(self, message):
        payload = parse_json_object(message.data)
        if not payload:
            payload = {"message": str(message.data)}
        self.state.ingest_navigation_status(payload)

    @staticmethod
    def _normalize_map_key(value):
        key = str(value or "geometric").strip().lower()
        aliases = {
            "geometric": "geometric",
            "geometry": "geometric",
            "geometry_map": "geometric",
        }
        if key not in aliases:
            raise ActionError(
                "地图类型必须是 geometric",
                code="invalid_map",
            )
        return aliases[key]

    def _map_target_from_request(self, payload):
        map_key = self._normalize_map_key(payload.get("map"))
        try:
            norm_x = float(payload.get("norm_x"))
            norm_y = float(payload.get("norm_y"))
        except (TypeError, ValueError, OverflowError):
            raise ActionError(
                "地图点击坐标无效",
                code="invalid_map_coordinates",
            )
        if not (
            np.isfinite(norm_x)
            and np.isfinite(norm_y)
            and 0.0 <= norm_x <= 1.0
            and 0.0 <= norm_y <= 1.0
        ):
            raise ActionError(
                "地图点击位置不在有效地图框内",
                code="invalid_map_coordinates",
            )
        resolved = self.state.world_from_normalized_map(
            map_key,
            norm_x,
            norm_y,
        )
        if resolved is None:
            raise ActionError(
                "当前地图尚未就绪，无法换算世界坐标",
                status=409,
                code="map_metadata_unavailable",
            )
        return {
            "map": map_key,
            "norm_x": norm_x,
            "norm_y": norm_y,
            "world_x": float(resolved["x"]),
            "world_y": float(resolved["y"]),
        }

    def _goal_message(self, world_x, world_y):
        goal = PoseStamped()
        goal.header.frame_id = "world"
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = float(world_x)
        goal.pose.position.y = float(world_y)
        goal.pose.position.z = 0.0
        goal.pose.orientation.w = 1.0
        return goal

    def _publish_goal(self, world_x, world_y):
        goal = self._goal_message(world_x, world_y)
        self.goal_pub.publish(goal)
        return goal

    def _clear_bev_marker(self):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        self.bev_goal_marker_pub.publish(markers)

    def _publish_bev_marker(
        self,
        world_x,
        world_y,
        label="WEB BEV GOAL",
    ):
        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        base = Marker()
        base.header.frame_id = "world"
        base.header.stamp = stamp
        base.ns = "bev_click_goal"
        base.id = 1
        base.type = Marker.CYLINDER
        base.action = Marker.ADD
        base.pose.position.x = float(world_x)
        base.pose.position.y = float(world_y)
        base.pose.position.z = 0.025
        base.pose.orientation.w = 1.0
        base.scale.x = 0.32
        base.scale.y = 0.32
        base.scale.z = 0.04
        base.color.r = 1.0
        base.color.g = 0.42
        base.color.b = 0.04
        base.color.a = 0.95
        markers.markers.append(base)

        head = Marker()
        head.header.frame_id = "world"
        head.header.stamp = stamp
        head.ns = "bev_click_goal"
        head.id = 2
        head.type = Marker.SPHERE
        head.action = Marker.ADD
        head.pose.position.x = float(world_x)
        head.pose.position.y = float(world_y)
        head.pose.position.z = 0.92
        head.pose.orientation.w = 1.0
        head.scale.x = 0.24
        head.scale.y = 0.24
        head.scale.z = 0.24
        head.color.r = 1.0
        head.color.g = 0.42
        head.color.b = 0.04
        head.color.a = 0.98
        markers.markers.append(head)

        text = Marker()
        text.header.frame_id = "world"
        text.header.stamp = stamp
        text.ns = "bev_click_goal"
        text.id = 3
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = float(world_x)
        text.pose.position.y = float(world_y)
        text.pose.position.z = 1.18
        text.pose.orientation.w = 1.0
        text.scale.z = 0.20
        text.color.r = 1.0
        text.color.g = 0.52
        text.color.b = 0.08
        text.color.a = 0.98
        text.text = "%s [%.2f, %.2f]" % (
            str(label),
            float(world_x),
            float(world_y),
        )
        markers.markers.append(text)
        self.bev_goal_marker_pub.publish(markers)

    def _clear_bev_plan(self):
        self.bev_plan_control_pub.publish(String(data="clear"))
        self._clear_bev_marker()

    def execute_command(self, payload):
        """Dispatch one whitelisted dashboard command to ROS."""
        if not isinstance(payload, dict):
            raise ActionError("指令格式无效", code="invalid_action")
        action = str(payload.get("action") or "").strip().lower()
        allowed = {
            "mission_start",
            "task_cancel",
            "vlm_approve",
            "backup",
            "rotate_left_30",
            "rotate_right_30",
            "bev_select",
            "bev_plan",
            "bev_execute",
            "bev_clear",
        }
        if action not in allowed:
            raise ActionError(
                "不支持的页面指令：%s" % action,
                code="unsupported_action",
            )

        if action == "mission_start":
            instruction = " ".join(
                str(payload.get("instruction") or "").split()
            )[:240]
            if not instruction:
                raise ActionError(
                    "请先输入自然语言导航指令",
                    code="empty_instruction",
                )
            if self.state.interaction_snapshot()["controls"]["auto_active"]:
                raise ActionError(
                    "自主导航正在运行，请先结束当前任务",
                    status=409,
                    code="navigation_already_active",
                )
            command = json.dumps(
                {
                    "command": "mission_start",
                    "instruction": instruction,
                },
                ensure_ascii=False,
            )
            self.command_pub.publish(String(data=command))
            message = "已提交自主导航指令：%s" % instruction
            self.state.record_command(
                action,
                message,
                details={"instruction": instruction},
            )
            return {
                "ok": True,
                "message": message,
                "instruction": instruction,
            }

        if action == "task_cancel":
            self.task_cancel_pub.publish(Bool(data=True))
            self._clear_bev_plan()
            self.state.clear_bev_target()
            message = "已结束当前任务并清除 BEV 目标"
            self.state.record_command(action, message)
            return {"ok": True, "message": message}

        if action == "vlm_approve":
            controls = self.state.interaction_snapshot()["controls"]
            if not controls["can_approve"]:
                raise ActionError(
                    "当前没有等待批准的 VLM 候选或动作",
                    status=409,
                    code="no_pending_approval",
                )
            self.command_pub.publish(String(data="approve"))
            message = "已%s" % controls["approve_label"]
            self.state.record_command(
                action,
                message,
                details={
                    "approve_action": controls["approve_action"],
                },
            )
            return {
                "ok": True,
                "message": message,
                "approve_action": controls["approve_action"],
            }

        if action in (
            "backup",
            "rotate_left_30",
            "rotate_right_30",
        ):
            self.command_pub.publish(String(data=action))
            messages = {
                "backup": "已请求按后方净空限制准备后退",
                "rotate_left_30": "已请求左转 30°",
                "rotate_right_30": "已请求右转 30°",
            }
            message = messages[action]
            self.state.record_command(action, message)
            return {"ok": True, "message": message}

        if action == "bev_select":
            target = self._map_target_from_request(payload)
            selected = self.state.select_bev_target(
                target["map"],
                target["world_x"],
                target["world_y"],
                source="web_bev",
            )
            if selected is None:
                raise ActionError(
                    "无法保存 BEV 目标",
                    code="bev_target_rejected",
                )
            self.bev_plan_control_pub.publish(String(data="clear"))
            with self._bev_click_publish_lock:
                self._ignore_own_bev_click_until = (
                    time.monotonic() + 0.5
                )
                self.bev_clicked_goal_pub.publish(
                    self._goal_message(
                        target["world_x"],
                        target["world_y"],
                    )
                )
            self._publish_bev_marker(
                target["world_x"],
                target["world_y"],
                label="WEB BEV GOAL",
            )
            message = (
                "已选择 BEV 目标 [%.3f, %.3f]，请执行全局 A* 规划"
                % (target["world_x"], target["world_y"])
            )
            self.state.record_command(
                action,
                message,
                details=target,
            )
            return {"ok": True, "message": message, "target": target}

        if action == "bev_plan":
            interaction = self.state.interaction_snapshot()
            target = interaction["bev"]["target"]
            if target is None:
                raise ActionError(
                    "请先在几何地图上选择目标",
                    status=409,
                    code="no_bev_target",
                )
            if not self.state.mark_bev_planning():
                raise ActionError(
                    "无法启动 BEV 全局规划",
                    status=409,
                    code="bev_planning_unavailable",
                )
            self.bev_plan_request_pub.publish(
                self._goal_message(
                    target["world_x"],
                    target["world_y"],
                )
            )
            message = (
                "已请求 BEV 全局 A* 规划，目标 [%.3f, %.3f]"
                % (target["world_x"], target["world_y"])
            )
            self.state.record_command(
                action,
                message,
                details=target,
            )
            return {"ok": True, "message": message}

        if action == "bev_execute":
            interaction = self.state.interaction_snapshot()
            target = interaction["bev"]["target"]
            plan_status = interaction["bev"]["plan_status"]
            plan_matches_target = bool(
                target is not None
                and plan_status.get("ok")
                and abs(
                    float(plan_status.get("goal_x", float("nan")))
                    - target["world_x"]
                )
                <= 1e-3
                and abs(
                    float(plan_status.get("goal_y", float("nan")))
                    - target["world_y"]
                )
                <= 1e-3
            )
            if not plan_matches_target:
                raise ActionError(
                    "BEV 全局路径尚未规划成功",
                    status=409,
                    code="bev_plan_not_ready",
                )
            split_waypoints = payload.get("split_waypoints", True)
            if not isinstance(split_waypoints, bool):
                raise ActionError(
                    "split_waypoints 必须是布尔值",
                    code="invalid_split_waypoints",
                )
            goal = (target["world_x"], target["world_y"])
            if split_waypoints:
                odometry = interaction["odometry"]
                robot_xy = (
                    (odometry["x"], odometry["y"])
                    if (
                        odometry.get("available")
                        and odometry.get("x") is not None
                        and odometry.get("y") is not None
                    )
                    else None
                )
                route = build_bev_waypoint_route(
                    interaction["bev"]["path_world_xy"],
                    interaction["bev"]["waypoints_world_xy"],
                    robot_xy,
                    goal,
                )
            else:
                route = [goal]
            started = self.state.start_bev_navigation(
                route,
                goal,
                split_waypoints=split_waypoints,
            )
            if started is None:
                raise ActionError(
                    "BEV 路径为空，无法执行",
                    status=409,
                    code="empty_bev_route",
                )
            first = started["first_waypoint"]
            self._publish_goal(first[0], first[1])
            message = (
                "已批准 BEV 路径并发送 %d 个航点，最终目标 [%.3f, %.3f]"
                % (
                    started["waypoint_count"],
                    goal[0],
                    goal[1],
                )
                if split_waypoints
                else "已批准并发送 BEV 最终目标 [%.3f, %.3f]"
                % (goal[0], goal[1])
            )
            self.state.record_command(
                action,
                message,
                details=started,
            )
            return {
                "ok": True,
                "message": message,
                "execution": started,
            }

        if action == "bev_clear":
            self._clear_bev_plan()
            self.state.clear_bev_target()
            message = "已取消 BEV 目标、规划路径和航点队列"
            self.state.record_command(action, message)
            return {"ok": True, "message": message}

    def stop(self):
        self.encoder.stop()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("SCAN_DASHBOARD_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SCAN_DASHBOARD_PORT", "8080")),
    )
    parser.add_argument(
        "--static-dir",
        default=str(DEFAULT_STATIC_DIR),
    )
    parser.add_argument("--event-limit", type=int, default=1000)
    parser.add_argument("--image-max-fps", type=float, default=15.0)
    parser.add_argument("--max-image-width", type=int, default=1280)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--stale-after", type=float, default=3.0)
    parser.add_argument(
        "--map-stale-after",
        type=float,
        default=300.0,
        help=(
            "age after which a static geometry map is shown as stale; "
            "maps are not continuously republished while the robot is still"
        ),
    )
    parser.add_argument(
        "--front-raw-topic",
        default="/go2/front_camera/image_raw/compressed",
    )
    parser.add_argument(
        "--front-overlay-topic",
        default="/go2/front_camera/vlm_point_overlay",
    )
    parser.add_argument(
        "--panorama-raw-topic",
        default="/go2/panorama/image_raw/compressed",
    )
    parser.add_argument(
        "--panorama-overlay-topic",
        default="/go2/panorama/vlm_candidate_overlay",
    )
    parser.add_argument(
        "--geometric-map-topic",
        default="/bev_map/hsgm_geometry_image",
    )
    parser.add_argument(
        "--topology-overlay-topic",
        default="/semantic_topology/overlay",
    )
    parser.add_argument(
        "--topology-summary-topic",
        default="/semantic_topology/summary",
    )
    parser.add_argument(
        "--decision-events-topic",
        default="/vlm_pixel_shadow/decision_events",
    )
    parser.add_argument(
        "--reasoning-topic",
        default="/vlm_pixel_shadow/vlm_reasoning",
    )
    parser.add_argument(
        "--result-topic",
        default="/vlm_pixel_shadow/status",
    )
    parser.add_argument(
        "--auto-status-topic",
        default="/vlm_pixel_shadow/auto_status",
    )
    parser.add_argument(
        "--tasks-topic",
        default="/vlm_pixel_shadow/instruction_tasks",
    )
    parser.add_argument(
        "--vlm-command-topic",
        default="/go2/vlm_approval",
    )
    parser.add_argument(
        "--task-cancel-topic",
        default="/planning/task_cancel",
    )
    parser.add_argument(
        "--goal-topic",
        default="/move_base_simple/goal",
    )
    parser.add_argument(
        "--geometric-meta-topic",
        default="/bev_map/hsgm_geometry_meta",
    )
    parser.add_argument(
        "--bev-clicked-goal-topic",
        default="/bev_map/clicked_goal",
    )
    parser.add_argument(
        "--bev-plan-request-topic",
        default="/bev_map/plan_request",
    )
    parser.add_argument(
        "--bev-plan-control-topic",
        default="/bev_map/plan_control",
    )
    parser.add_argument(
        "--bev-plan-status-topic",
        default="/bev_map/global_plan_status",
    )
    parser.add_argument(
        "--bev-plan-path-topic",
        default="/bev_map/global_plan",
    )
    parser.add_argument(
        "--bev-waypoint-path-topic",
        default="/bev_map/global_waypoints",
    )
    parser.add_argument(
        "--bev-goal-marker-topic",
        default="/bev_map/clicked_goal_marker",
    )
    parser.add_argument(
        "--battery-topic",
        default="/go2/battery_percent",
    )
    parser.add_argument(
        "--odom-topic",
        default="/LIO/odom_vehicle",
    )
    parser.add_argument(
        "--navigation-status-topic",
        default="/planning/navigation_status",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    state = DashboardState(
        event_limit=args.event_limit,
        stale_after_s=args.stale_after,
        map_stale_after_s=args.map_stale_after,
    )

    rclpy.init(args=[])
    node = NavigationDashboardNode(args, state)

    handler = type(
        "ConfiguredDashboardRequestHandler",
        (DashboardRequestHandler,),
        {
            "dashboard_state": state,
            "command_handler": node.execute_command,
            "static_dir": Path(args.static_dir).expanduser(),
        },
    )
    server = DashboardHTTPServer((args.host, args.port), handler)
    server_thread = threading.Thread(
        target=lambda: server.serve_forever(poll_interval=0.05),
        name="navigation-dashboard-http",
        daemon=True,
    )
    server_thread.start()
    print(
        "Autonomous navigation dashboard: http://%s:%d"
        % (args.host, server.server_address[1]),
        flush=True,
    )

    stop_requested = threading.Event()

    def request_stop(_signum, _frame):
        stop_requested.set()

    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    try:
        while rclpy.ok() and not stop_requested.is_set():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        server.shutdown()
        server.server_close()
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

