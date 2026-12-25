#!/usr/bin/env python3
"""Subscribe to the SuperMap timed panorama TCP/UDP stream and publish ROS 2 images."""

import argparse
from array import array
from collections import OrderedDict
import json
import math
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


MAGIC = 0x53555046
VERSION = 2
LEGACY_VERSION = 1
CODEC_RAW_RGBA = 0
CODEC_JPEG = 1
PREFIX = struct.Struct(">IHH")
TIMING_FIELDS = struct.Struct(">8q")
HEADER_V2 = struct.Struct(">IHH8qII")
UDP_SUBSCRIPTION_PACKET = b"SUPF\x00\x03\xff\xff"
UDP_VERSION = 3
UDP_HEADER = struct.Struct(">4sHHQIIII8q")
UDP_MAX_FRAGMENT = 1200
UDP_SUBSCRIPTION_INTERVAL = 1.0
MAX_RAW_FRAME = 64 * 1024 * 1024
MAX_COMPRESSED_FRAME = 16 * 1024 * 1024


def panorama_source_age_s(timing, now=None):
    """Return seconds since the source host stamped a panorama frame."""
    try:
        host_ns = int(timing.get("host_ns", 0))
    except (AttributeError, TypeError, ValueError):
        return math.inf
    if host_ns <= 0:
        return math.inf
    current = time.time() if now is None else float(now)
    return max(0.0, current - host_ns * 1e-9)


def panorama_endpoints(
    host,
    port,
    fallback_host=None,
    fallback_port=0,
):
    """Return unique primary/fallback panorama endpoints in preference order."""
    endpoints = []
    for candidate_host, candidate_port in (
        (host, port),
        (fallback_host, fallback_port),
    ):
        candidate_host = str(candidate_host or "").strip()
        try:
            candidate_port = int(candidate_port)
        except (TypeError, ValueError):
            candidate_port = 0
        if not candidate_host or candidate_port <= 0:
            continue
        endpoint = (candidate_host, candidate_port)
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    return endpoints


class TimedPanoramaUdpAssembler:
    """Reassemble the SuperMap SUPF v3 JPEG-over-UDP frame fragments."""

    def __init__(self, max_pending=6, stale_after=5.0):
        self.max_pending = max(1, int(max_pending))
        self.stale_after = max(0.5, float(stale_after))
        self.frames = OrderedDict()

    def offer(self, datagram, now=None):
        if len(datagram) <= UDP_HEADER.size:
            return None
        try:
            values = UDP_HEADER.unpack_from(datagram)
        except struct.error:
            return None
        (
            magic,
            version,
            codec,
            sequence,
            index,
            count,
            total_size,
            _reserved,
            width,
            height,
            media_ms,
            host_ns,
            go2_ns,
            exposure_ms,
            duration_ns,
            rtt_ns,
        ) = values
        if (
            magic != b"SUPF"
            or version != UDP_VERSION
            or not (1 <= width <= 8192 and 1 <= height <= 8192)
            or count <= 0
            or index >= count
            or count > 16384
            or len(datagram) - UDP_HEADER.size > UDP_MAX_FRAGMENT
        ):
            return None
        if codec == CODEC_RAW_RGBA:
            expected = width * height * 4
            if total_size != expected or expected > MAX_RAW_FRAME:
                return None
        elif codec == CODEC_JPEG:
            if not 1 <= total_size <= MAX_COMPRESSED_FRAME:
                return None
        else:
            return None

        current = time.monotonic() if now is None else float(now)
        stale_sequences = [
            key
            for key, entry in self.frames.items()
            if current - entry["updated"] > self.stale_after
        ]
        for key in stale_sequences:
            self.frames.pop(key, None)

        # Every fragment of one frame shares all fields except the chunk index.
        header = values[:4] + values[5:]
        entry = self.frames.get(sequence)
        if entry is None:
            entry = {
                "header": header,
                "fragments": {},
                "updated": current,
            }
            self.frames[sequence] = entry
            while len(self.frames) > self.max_pending:
                self.frames.popitem(last=False)
        elif entry["header"] != header:
            self.frames.pop(sequence, None)
            return None

        entry["fragments"][index] = datagram[UDP_HEADER.size:]
        entry["updated"] = current
        if len(entry["fragments"]) != count:
            return None
        payload = b"".join(
            entry["fragments"][part]
            for part in range(count)
        )
        self.frames.pop(sequence, None)
        if len(payload) != total_size:
            return None
        timing = {
            "width": width,
            "height": height,
            "media_ms": media_ms,
            "host_ns": host_ns,
            "go2_ns": go2_ns,
            "exposure_ms": exposure_ms,
            "duration_ns": duration_ns,
            "rtt_ns": rtt_ns,
            "codec": "jpeg" if codec == CODEC_JPEG else "rgba",
            "payload_size": total_size,
        }
        return payload, timing, codec


class TimedPanoramaClient:
    """Protocol-compatible client for the SuperMap panorama server."""

    def __init__(self, host, port, timeout):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket = None

    def connect(self):
        self.close()
        sock = socket.create_connection(
            (self.host, self.port),
            self.timeout,
        )
        sock.settimeout(self.timeout)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        self.socket = sock

    def _read_packet(self):
        if self.socket is None:
            self.connect()
        prefix = self._receive(PREFIX.size)
        magic, version, codec = PREFIX.unpack(prefix)
        if magic != MAGIC:
            raise ValueError("invalid timed panorama stream header")
        if version == LEGACY_VERSION:
            if codec != CODEC_RAW_RGBA:
                raise ValueError("invalid legacy panorama codec")
            fields = TIMING_FIELDS.unpack(
                self._receive(TIMING_FIELDS.size)
            )
            payload_size = fields[0] * fields[1] * 4
            codec = CODEC_RAW_RGBA
        elif version == VERSION:
            values = HEADER_V2.unpack(
                prefix
                + self._receive(HEADER_V2.size - PREFIX.size)
            )
            fields = values[3:11]
            payload_size = values[11]
            flags = values[12]
            if flags != 0:
                raise ValueError("unsupported panorama stream flags")
        else:
            raise ValueError(
                "unsupported panorama stream version %s" % version
            )
        width, height = fields[0], fields[1]
        if not (1 <= width <= 8192 and 1 <= height <= 8192):
            raise ValueError("invalid panorama size %dx%d" % (width, height))
        if codec == CODEC_RAW_RGBA:
            expected = width * height * 4
            if payload_size != expected or expected > MAX_RAW_FRAME:
                raise ValueError("invalid raw panorama payload size")
        elif codec == CODEC_JPEG:
            if not (1 <= payload_size <= MAX_COMPRESSED_FRAME):
                raise ValueError("invalid JPEG panorama payload size")
        else:
            raise ValueError("unsupported panorama codec %s" % codec)
        payload = self._receive(payload_size)
        timing = {
            "width": width,
            "height": height,
            "media_ms": fields[2],
            "host_ns": fields[3],
            "go2_ns": fields[4],
            "exposure_ms": fields[5],
            "duration_ns": fields[6],
            "rtt_ns": fields[7],
            "codec": "jpeg" if codec == CODEC_JPEG else "rgba",
            "payload_size": payload_size,
        }
        return payload, timing, codec

    @staticmethod
    def decode_packet(payload, timing, codec):
        width = int(timing["width"])
        height = int(timing["height"])
        if codec == CODEC_JPEG:
            image = cv2.imdecode(
                np.frombuffer(payload, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                raise ValueError("invalid JPEG panorama")
            if image.shape != (height, width, 3):
                raise ValueError("decoded panorama dimensions mismatch")
        else:
            rgba = np.frombuffer(payload, dtype=np.uint8).reshape(
                height,
                width,
                4,
            )
            image = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        return image, timing

    def read(self):
        payload, timing, codec = self._read_packet()
        return self.decode_packet(payload, timing, codec)

    def read_encoded(self):
        payload, timing, codec = self._read_packet()
        if codec == CODEC_JPEG:
            return payload, timing
        image, timing = self.decode_packet(payload, timing, codec)
        ok, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not ok:
            raise ValueError("failed to encode legacy panorama")
        return encoded.tobytes(), timing

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None

    def _receive(self, size):
        chunks = bytearray()
        while len(chunks) < size:
            data = self.socket.recv(size - len(chunks))
            if not data:
                raise ConnectionError("timed panorama stream closed")
            chunks.extend(data)
        return bytes(chunks)


class TimedPanoramaUdpClient(TimedPanoramaClient):
    """Receive fragmented panorama frames using the SUPF v3 UDP protocol."""

    transport_name = "udp"

    def __init__(self, host, port, timeout):
        super().__init__(host, port, timeout)
        self._assembler = None
        self._next_subscription = 0.0

    def connect(self):
        self.close()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            try:
                sock.setsockopt(
                    socket.SOL_SOCKET,
                    option,
                    4 * 1024 * 1024,
                )
            except OSError:
                pass
        sock.connect((self.host, self.port))
        sock.settimeout(self.timeout)
        self.socket = sock
        self._assembler = TimedPanoramaUdpAssembler(
            stale_after=max(5.0, self.timeout * 2.0),
        )
        self._next_subscription = 0.0
        self._send_subscription()

    def _send_subscription(self):
        if self.socket is None:
            return
        self.socket.send(UDP_SUBSCRIPTION_PACKET)
        self._next_subscription = (
            time.monotonic()
            + min(
                UDP_SUBSCRIPTION_INTERVAL,
                max(0.25, self.timeout),
            )
        )

    def _read_packet(self):
        if self.socket is None:
            self.connect()
        deadline = time.monotonic() + max(2.0, self.timeout * 3.0)
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= self._next_subscription:
                self._send_subscription()
            try:
                datagram = self.socket.recv(65535)
            except socket.timeout:
                continue
            complete = self._assembler.offer(datagram, now=now)
            if complete is not None:
                return complete
        raise TimeoutError("timed panorama UDP frame timed out")


class AutoTimedPanoramaClient:
    """Use legacy TCP when listening, otherwise use the current UDP server."""

    def __init__(self, host, port, timeout, transport="auto"):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.transport = transport
        self.client = None

    @property
    def transport_name(self):
        if self.client is None:
            return self.transport
        return getattr(
            self.client,
            "transport_name",
            "tcp",
        )

    def connect(self):
        self.close()
        if self.transport in ("auto", "tcp"):
            tcp = TimedPanoramaClient(
                self.host,
                self.port,
                self.timeout,
            )
            try:
                tcp.connect()
            except OSError:
                if self.transport == "tcp":
                    raise
            else:
                self.client = tcp
                return
        udp = TimedPanoramaUdpClient(
            self.host,
            self.port,
            self.timeout,
        )
        udp.connect()
        self.client = udp

    def read(self):
        return self.client.read()

    def read_encoded(self):
        return self.client.read_encoded()

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None


class PanoramaCameraRelay(Node):
    def __init__(
        self,
        host,
        port,
        raw_topic,
        compressed_topic,
        meta_topic,
        frame_id,
        max_width,
        jpeg_quality,
        timeout,
        reconnect_delay,
        compressed_passthrough,
        max_source_age=1.0,
        fallback_host=None,
        fallback_port=0,
        transport="auto",
    ):
        super().__init__("go2_panorama_relay")
        self.host = host
        self.port = port
        self.frame_id = frame_id
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.timeout = timeout
        self.reconnect_delay = reconnect_delay
        self.compressed_passthrough = compressed_passthrough
        self.max_source_age = max_source_age
        self.fallback_host = fallback_host
        self.fallback_port = fallback_port
        self.transport = transport
        self.stop_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.pending_frame = None
        self.last_frame_log_at = 0.0
        self.last_publish_log_at = 0.0
        self.last_stale_log_at = 0.0
        self.published_frames = 0
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        compressed_qos = QoSProfile(
            depth=1,
            reliability=(
                ReliabilityPolicy.RELIABLE
                if compressed_passthrough
                else ReliabilityPolicy.BEST_EFFORT
            ),
        )
        self.raw_pub = (
            None
            if compressed_passthrough
            else self.create_publisher(Image, raw_topic, qos)
        )
        self.compressed_pub = self.create_publisher(
            CompressedImage,
            compressed_topic,
            compressed_qos,
        )
        self.meta_pub = self.create_publisher(String, meta_topic, 10)
        self.thread = threading.Thread(
            target=self._run,
            name="panorama-camera-relay",
            daemon=True,
        )
        self.thread.start()
        self.publish_timer = self.create_timer(
            0.01,
            self._publish_pending,
        )
        self.get_logger().info(
            "panorama stream %s:%d -> %s (%s, transport=%s)"
            % (
                host,
                port,
                compressed_topic if compressed_passthrough else raw_topic,
                "JPEG passthrough" if compressed_passthrough else "decoded",
                transport,
            )
        )

    @staticmethod
    def _stamp_message(stamp):
        stamp = float(stamp)
        sec = int(math.floor(stamp))
        nanosec = int(round((stamp - sec) * 1e9))
        if nanosec >= 1000000000:
            sec += 1
            nanosec -= 1000000000
        return sec, nanosec

    def _run(self):
        last_warning = 0.0
        endpoints = panorama_endpoints(
            self.host,
            self.port,
            self.fallback_host,
            self.fallback_port,
        )
        endpoint_index = 0
        while not self.stop_event.is_set() and rclpy.ok():
            host, port = endpoints[endpoint_index]
            client = AutoTimedPanoramaClient(
                host,
                port,
                self.timeout,
                self.transport,
            )
            try:
                client.connect()
                stale_frames = 0
                while not self.stop_event.is_set() and rclpy.ok():
                    if self.compressed_passthrough:
                        pending = client.read_encoded()
                    else:
                        pending = client.read()
                    _, timing = pending
                    now = time.monotonic()
                    source_age = panorama_source_age_s(timing)
                    if source_age > self.max_source_age:
                        stale_frames += 1
                        if now - self.last_stale_log_at >= 10.0:
                            self.get_logger().warning(
                                "discarding stale panorama frame from "
                                "%s:%d: "
                                "source_age=%.2fs limit=%.2fs"
                                % (
                                    host,
                                    port,
                                    source_age,
                                    self.max_source_age,
                                )
                            )
                            self.last_stale_log_at = now
                        if stale_frames >= 3:
                            raise ConnectionError(
                                "panorama source stayed stale"
                            )
                        continue
                    stale_frames = 0
                    with self.frame_lock:
                        self.pending_frame = pending
                    if now - self.last_frame_log_at >= 30.0:
                        self.get_logger().info(
                            "panorama frame received over %s: %dx%d "
                            "source_age=%.2fs"
                            % (
                                client.transport_name.upper(),
                                timing["width"],
                                timing["height"],
                                source_age,
                            )
                        )
                        self.last_frame_log_at = now
            except (
                OSError,
                ValueError,
                ConnectionError,
                struct.error,
                cv2.error,
            ) as exc:
                now = time.monotonic()
                if now - last_warning >= 10.0:
                    self.get_logger().warning(
                        "panorama stream %s:%d unavailable: %s"
                        % (host, port, exc)
                    )
                    last_warning = now
                if len(endpoints) > 1:
                    endpoint_index = (
                        endpoint_index + 1
                    ) % len(endpoints)
            finally:
                client.close()
            self.stop_event.wait(self.reconnect_delay)

    def _publish_pending(self):
        with self.frame_lock:
            pending = self.pending_frame
            self.pending_frame = None
        if pending is None:
            return
        first, timing = pending
        try:
            if self.compressed_passthrough:
                self.publish_compressed_frame(first, timing)
            else:
                self.publish_frame(first, timing)
            self.published_frames += 1
            now = time.monotonic()
            if now - self.last_publish_log_at >= 30.0:
                self.get_logger().info(
                    "panorama published on ROS: total=%d "
                    "source_age=%.2fs"
                    % (
                        self.published_frames,
                        max(
                            0.0,
                            time.time() - timing["host_ns"] * 1e-9,
                        ),
                    )
                )
                self.last_publish_log_at = now
        except Exception as exc:
            self.get_logger().warning(
                "failed to publish panorama frame: %s" % exc
            )

    def publish_compressed_frame(self, payload, timing):
        width = int(timing["width"])
        height = int(timing["height"])
        if self.max_width > 0 and width > self.max_width:
            image, _ = TimedPanoramaClient.decode_packet(
                payload,
                timing,
                CODEC_JPEG,
            )
            scale = self.max_width / float(width)
            width = self.max_width
            height = max(1, int(round(height * scale)))
            image = cv2.resize(
                image,
                (width, height),
                interpolation=cv2.INTER_AREA,
            )
            ok, encoded = cv2.imencode(
                ".jpg",
                image,
                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
            )
            if not ok:
                raise RuntimeError("failed to resize panorama JPEG")
            payload = encoded.tobytes()
        timestamp = timing["host_ns"] * 1e-9
        if timestamp <= 0.0:
            timestamp = time.time()
        sec, nanosec = self._stamp_message(timestamp)
        compressed = CompressedImage()
        compressed.header.stamp.sec = sec
        compressed.header.stamp.nanosec = nanosec
        compressed.header.frame_id = self.frame_id
        compressed.format = "jpeg"
        compressed.data = array("B", payload)
        self.compressed_pub.publish(compressed)
        meta = dict(timing)
        meta.update(
            {
                "host": self.host,
                "port": self.port,
                "published_width": width,
                "published_height": height,
                "header_stamp": sec + nanosec * 1e-9,
                "source_age_s": max(0.0, time.time() - timestamp),
                "passthrough": True,
            }
        )
        self.meta_pub.publish(String(data=json.dumps(meta)))

    def publish_frame(self, image, timing):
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
        timestamp = timing["host_ns"] * 1e-9
        if timestamp <= 0.0:
            timestamp = time.time()
        sec, nanosec = self._stamp_message(timestamp)
        raw = Image()
        raw.header.stamp.sec = sec
        raw.header.stamp.nanosec = nanosec
        raw.header.frame_id = self.frame_id
        raw.height = int(image.shape[0])
        raw.width = int(image.shape[1])
        raw.encoding = "bgr8"
        raw.is_bigendian = 0
        raw.step = raw.width * 3
        raw.data = array("B", np.ascontiguousarray(image).tobytes())
        self.raw_pub.publish(raw)

        if self.compressed_pub.get_subscription_count() > 0:
            ok, encoded = cv2.imencode(
                ".jpg",
                image,
                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
            )
        else:
            ok, encoded = False, None
        if ok and encoded is not None:
            compressed = CompressedImage()
            compressed.header = raw.header
            compressed.format = "jpeg"
            compressed.data = array("B", encoded.tobytes())
            self.compressed_pub.publish(compressed)
        meta = dict(timing)
        meta.update(
            {
                "host": self.host,
                "port": self.port,
                "published_width": raw.width,
                "published_height": raw.height,
                "header_stamp": sec + nanosec * 1e-9,
                "source_age_s": max(0.0, time.time() - timestamp),
            }
        )
        self.meta_pub.publish(String(data=json.dumps(meta)))

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--host",
        default=os.environ.get("SCAN_PANORAMA_HOST", "10.126.56.7"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SCAN_PANORAMA_PORT", "9997")),
    )
    parser.add_argument(
        "--raw-topic",
        default="/go2/panorama/image_raw",
    )
    parser.add_argument(
        "--compressed-topic",
        default="/go2/panorama/image_raw/compressed",
    )
    parser.add_argument(
        "--meta-topic",
        default="/go2/panorama/meta",
    )
    parser.add_argument(
        "--frame-id",
        default="go2_panorama_optical_frame",
    )
    parser.add_argument(
        "--compressed-passthrough",
        action="store_true",
        help=(
            "publish received JPEG bytes for image_transport to decode "
            "without decoding and republishing raw images in Python"
        ),
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=int(os.environ.get("SCAN_PANORAMA_MAX_WIDTH", "1920")),
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=int(os.environ.get("SCAN_PANORAMA_JPEG_QUALITY", "90")),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(
            os.environ.get(
                "SCAN_PANORAMA_STREAM_TIMEOUT",
                "1.0",
            )
        ),
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=float(
            os.environ.get(
                "SCAN_PANORAMA_RECONNECT_DELAY",
                "0.5",
            )
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "tcp", "udp"),
        default=os.environ.get("SCAN_PANORAMA_TRANSPORT", "auto"),
        help=(
            "panorama stream transport; auto uses TCP when listening "
            "and otherwise falls back to the current SUPF v3 UDP stream"
        ),
    )
    parser.add_argument(
        "--max-source-age",
        type=float,
        default=float(
            os.environ.get(
                "SCAN_PANORAMA_MAX_SOURCE_AGE",
                "1.0",
            )
        ),
        help="discard cached panorama frames older than this many seconds",
    )
    parser.add_argument(
        "--fallback-host",
        default=os.environ.get(
            "SCAN_PANORAMA_FALLBACK_HOST",
            "",
        ),
    )
    parser.add_argument(
        "--fallback-port",
        type=int,
        default=int(
            os.environ.get(
                "SCAN_PANORAMA_FALLBACK_PORT",
                "0",
            )
        ),
    )
    args = parser.parse_args()
    if (
        args.port <= 0
        or args.max_width < 0
        or not 1 <= args.jpeg_quality <= 100
        or args.timeout <= 0.0
        or args.reconnect_delay <= 0.0
        or args.max_source_age <= 0.0
        or args.fallback_port < 0
    ):
        parser.error("invalid panorama relay configuration")
    rclpy.init()
    node = PanoramaCameraRelay(
        args.host,
        args.port,
        args.raw_topic,
        args.compressed_topic,
        args.meta_topic,
        args.frame_id,
        args.max_width,
        args.jpeg_quality,
        args.timeout,
        args.reconnect_delay,
        args.compressed_passthrough,
        args.max_source_age,
        args.fallback_host,
        args.fallback_port,
        args.transport,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
