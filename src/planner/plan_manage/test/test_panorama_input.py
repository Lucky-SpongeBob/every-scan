from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np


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
    annotate_panorama_for_vlm,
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

    rule = node.append_vlm_panorama(
        query_images,
        SimpleNamespace(sec=101, nanosec=0),
    )

    assert len(query_images) == 3
    assert query_images[2]["label"].startswith("IMAGE 3 PANORAMA")
    assert "25%=left" in query_images[2]["label"]
    assert "360" in rule
    assert "不能替代 CURRENT_FRONT" in rule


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

    rule = node.append_vlm_panorama(
        query_images,
        SimpleNamespace(sec=101, nanosec=0),
    )

    assert rule == ""
    assert len(query_images) == 2
