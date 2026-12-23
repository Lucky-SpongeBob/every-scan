#!/usr/bin/env python3
"""Ask a VLM for one floor pixel and visualize its metric ground projection."""

import argparse
from array import array
from collections import deque
import json
import math
import os
import re
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Float32, Header, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from bev_astar import plan_bev_path
from hsgm_bev import (
    build_hsgm_candidates,
    extract_global_bev_masks,
    hsgm_pixel_to_world,
    render_hsgm_base,
    render_hsgm_bev,
    validate_hsgm_free_point,
    world_to_hsgm_pixel,
)
from local_bev_fusion import (
    FusedBranchStabilizer,
    FusedCandidateStabilizer,
    aggregate_candidates_by_branch,
    build_fused_local_bev,
    fused_direction_sector_count,
    render_fused_local_bev,
    world_xyz_to_robot_local,
)
from panorama_candidates import (
    annotate_panorama_candidates,
    build_panorama_candidates,
    estimate_panorama_bbox_lidar_range,
    load_panorama_calibration,
    panorama_bbox_to_local_ground,
    panorama_bbox_to_local_at_range,
    panorama_ground_evidence,
    project_panorama_candidates,
    transform_panorama_calibration,
)
from vlm_common import load_dotenv, query_json


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def odometry_motion_active(
    distance_m,
    yaw_change_rad,
    span_s,
    currently_moving=False,
    *,
    start_linear_speed_mps=0.08,
    stop_linear_speed_mps=0.05,
    start_yaw_rate_radps=0.12,
    stop_yaw_rate_radps=0.08,
):
    """Classify real motion while ignoring stationary odometry jitter."""
    span = float(span_s)
    if not math.isfinite(span) or span <= 1e-6:
        return False
    linear_speed = abs(float(distance_m)) / span
    yaw_rate = abs(float(yaw_change_rad)) / span
    if not (math.isfinite(linear_speed) and math.isfinite(yaw_rate)):
        return False
    if currently_moving:
        return (
            linear_speed > float(stop_linear_speed_mps)
            or yaw_rate > float(stop_yaw_rate_radps)
        )
    return (
        linear_speed > float(start_linear_speed_mps)
        or yaw_rate > float(start_yaw_rate_radps)
    )


def yaw_from_quaternion(quaternion):
    return math.atan2(
        2.0
        * (
            quaternion.w * quaternion.z
            + quaternion.x * quaternion.y
        ),
        1.0
        - 2.0
        * (
            quaternion.y * quaternion.y
            + quaternion.z * quaternion.z
        ),
    )


def image_message_to_bgr(message):
    if message.encoding not in ("bgr8", "rgb8"):
        raise ValueError("unsupported image encoding %s" % message.encoding)
    row = np.frombuffer(message.data, dtype=np.uint8).reshape(
        message.height, message.step
    )
    image = row[:, : message.width * 3].reshape(
        message.height, message.width, 3
    )
    if message.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image.copy()


def pointcloud_xyz(message):
    """Read an XYZ PointCloud2 directly as a NumPy array."""
    fields = {
        field.name: (field.offset, field.datatype)
        for field in message.fields
    }
    if not all(
        name in fields and fields[name][1] == 7
        for name in ("x", "y", "z")
    ):
        return None
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [
                fields["x"][0],
                fields["y"][0],
                fields["z"][0],
            ],
            "itemsize": int(message.point_step),
        }
    )
    count = int(message.width) * int(message.height)
    if count <= 0:
        return np.empty((0, 3), dtype=np.float64)
    try:
        cloud = np.frombuffer(
            message.data,
            dtype=dtype,
            count=count,
        )
    except (TypeError, ValueError):
        return None
    points = np.column_stack(
        (cloud["x"], cloud["y"], cloud["z"])
    ).astype(np.float64, copy=False)
    return points[np.isfinite(points).all(axis=1)]


def bgr_to_image_message(image, header):
    message = Image()
    message.header = header
    message.height = int(image.shape[0])
    message.width = int(image.shape[1])
    message.encoding = "bgr8"
    message.is_bigendian = 0
    message.step = message.width * 3
    message.data = array(
        "B",
        np.ascontiguousarray(image).tobytes(),
    )
    return message


def resize_display_image(image, max_width):
    if max_width <= 0 or image.shape[1] <= max_width:
        return image
    scale = max_width / float(image.shape[1])
    return cv2.resize(
        image,
        (
            max_width,
            max(1, int(round(image.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )


def parse_object_detections(payload):
    detections = []
    objects = payload.get("objects", [])
    if not isinstance(objects, list):
        return detections
    for item in objects:
        if not isinstance(item, dict):
            continue
        label = str(item.get("class", "")).strip()
        box = item.get("bbox")
        if not label or not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x, y, width, height = (int(round(float(value))) for value in box)
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        detections.append(
            {
                "label": label,
                "confidence": max(0.0, min(1.0, confidence)),
                "bbox": (x, y, width, height),
            }
        )
    return detections


def draw_object_detections(image, detections):
    height, width = image.shape[:2]
    for detection in detections:
        x, y, box_width, box_height = detection["bbox"]
        x1 = max(0, min(width - 1, x))
        y1 = max(0, min(height - 1, y))
        x2 = max(0, min(width - 1, x + box_width))
        y2 = max(0, min(height - 1, y + box_height))
        if x2 <= x1 or y2 <= y1:
            continue
        label = detection["label"]
        color_index = sum(
            (index + 1) * ord(character)
            for index, character in enumerate(label)
        ) % 6
        color = (
            (0, 210, 0),
            (0, 165, 255),
            (255, 100, 80),
            (80, 100, 255),
            (255, 210, 0),
            (220, 80, 220),
        )[color_index]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        text = "%s %.2f" % (label, detection["confidence"])
        scale = 0.62
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        label_height = text_height + baseline + 8
        label_top = y1 - label_height if y1 >= label_height else y1
        label_bottom = min(height - 1, label_top + label_height)
        label_left = max(0, min(x1, width - text_width - 10))
        label_right = min(width - 1, label_left + text_width + 8)
        cv2.rectangle(
            image,
            (label_left, label_top),
            (label_right, label_bottom),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            image,
            text,
            (label_left + 4, min(height - 4, label_top + text_height + 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return image


def world_target_to_bev(target, robot_origin, robot_yaw, range_m):
    dx = float(target[0]) - float(robot_origin[0])
    dy = float(target[1]) - float(robot_origin[1])
    cos_yaw = math.cos(float(robot_yaw))
    sin_yaw = math.sin(float(robot_yaw))
    forward = dx * cos_yaw + dy * sin_yaw
    left = -dx * sin_yaw + dy * cos_yaw
    bev_x = 0.5 - left / float(range_m)
    bev_y = 0.5 - forward / float(range_m)
    return bev_x, bev_y, forward, left


def draw_semantic_objects_on_bev(image, semantic_objects):
    if not semantic_objects:
        return image
    height, width = image.shape[:2]
    label_rows = []
    for index, item in enumerate(semantic_objects):
        bev_x = min(1.0, max(0.0, float(item["bev_x"])))
        bev_y = min(1.0, max(0.0, float(item["bev_y"])))
        u = int(round(bev_x * (width - 1)))
        v = int(round(bev_y * (height - 1)))
        label = str(item["label"])
        color_index = sum(
            (position + 1) * ord(character)
            for position, character in enumerate(label)
        ) % 6
        color = (
            (0, 210, 0),
            (0, 165, 255),
            (255, 100, 80),
            (80, 100, 255),
            (255, 210, 0),
            (220, 80, 220),
        )[color_index]
        radius = max(7, int(round(width * 0.012)))
        cv2.circle(image, (u, v), radius + 5, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.circle(image, (u, v), radius + 5, color, 2, cv2.LINE_AA)
        cv2.circle(image, (u, v), radius, color, -1, cv2.LINE_AA)
        cv2.putText(
            image,
            str(index + 1),
            (u - 5, v + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        text = "%d %s %.2f" % (
            index + 1,
            label,
            float(item["confidence"]),
        )
        label_rows.append((text, color, u, v))

    row_height = 24
    max_text_width = max(
        cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1
        )[0][0]
        for text, _, _, _ in label_rows
    )
    panel_width = min(width - 12, max_text_width + 20)
    panel_height = row_height * len(label_rows) + 38
    panel_left = max(6, width - panel_width - 6)
    panel_top = max(6, height - panel_height - 6)
    overlay = image.copy()
    cv2.rectangle(
        overlay,
        (panel_left, panel_top),
        (width - 6, height - 6),
        (18, 18, 18),
        cv2.FILLED,
    )
    cv2.addWeighted(overlay, 0.84, image, 0.16, 0.0, image)
    cv2.putText(
        image,
        "SEMANTIC INSTANCES",
        (panel_left + 8, panel_top + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for row, (text, color, _, _) in enumerate(label_rows):
        cv2.putText(
            image,
            text,
            (panel_left + 8, panel_top + 37 + row * row_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return image


class ObjectDetectionPoller:
    def __init__(self, url, interval=0.2, stale_after=0.8):
        self.url = url
        self.interval = interval
        self.stale_after = stale_after
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.detections = []
        self.updated_at = 0.0
        self.thread = threading.Thread(
            target=self._run, name="object-detection-poller", daemon=True
        )
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            try:
                with urlopen(self.url, timeout=0.8) as response:
                    payload = json.load(response)
                detections = parse_object_detections(payload)
                with self.lock:
                    self.detections = detections
                    self.updated_at = time.monotonic()
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def snapshot(self):
        with self.lock:
            if time.monotonic() - self.updated_at > self.stale_after:
                return []
            return list(self.detections)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)


def quaternion_matrix(quaternion):
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    scale = 2.0 / norm
    xx, yy, zz = x * x * scale, y * y * scale, z * z * scale
    xy, xz, yz = x * y * scale, x * z * scale, y * z * scale
    wx, wy, wz = w * x * scale, w * y * scale, w * z * scale
    return np.array(
        [
            [1.0 - yy - zz, xy - wz, xz + wy],
            [xy + wz, 1.0 - xx - zz, yz - wx],
            [xz - wy, yz + wx, 1.0 - xx - yy],
        ],
        dtype=np.float64,
    )


def apply_transform_to_xyz(points, transform):
    values = np.asarray(points, dtype=np.float64)
    rotation = quaternion_matrix(transform.rotation)
    translation = np.array(
        [
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
        ],
        dtype=np.float64,
    )
    return values @ rotation.T + translation


def annotate_query_image(image):
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for index in range(1, 10):
        x = int(width * index / 10.0)
        y = int(height * index / 10.0)
        cv2.line(annotated, (x, 0), (x, height), (205, 205, 205), 1)
        cv2.line(annotated, (0, y), (width, y), (205, 205, 205), 1)
    for index in range(10):
        x = int((width - 1) * index / 10.0)
        y = int((height - 1) * index / 10.0)
        cv2.putText(
            annotated,
            "%.1f" % (index / 10.0),
            (max(2, min(width - 42, x + 4)), 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 230, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "%.1f" % (index / 10.0),
            (4, min(height - 4, y + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 230, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def stamp_key(stamp):
    return int(stamp.sec), int(stamp.nanosec)


def stamp_ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


def format_stamp(stamp):
    milliseconds = int(stamp.nanosec) // 1000000
    return time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(int(stamp.sec))
    ) + ".%03d" % milliseconds


def annotate_temporal_image(image, label, stamp, age_s):
    annotated = annotate_query_image(image)
    text = "%s  %s  age=%.2fs" % (
        label,
        format_stamp(stamp),
        age_s,
    )
    cv2.rectangle(
        annotated,
        (0, 0),
        (min(annotated.shape[1] - 1, 760), 34),
        (18, 18, 18),
        -1,
    )
    cv2.putText(
        annotated,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (40, 230, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


_CJK_FONT_CANDIDATES = (
    (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        2,
    ),
    (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        2,
    ),
    # DroidSansFallbackFull contains CJK glyphs but lacks a complete Latin
    # alphabet and digits.  Keep it only as the final fallback; using it
    # first turns "TRACK" and "95%" into tofu boxes beside the Chinese label.
    (
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        0,
    ),
)


def _load_cjk_label_font(font_size):
    """Load a font whose base face covers Chinese, Latin and digits."""
    from PIL import ImageFont

    for path, face_index in _CJK_FONT_CANDIDATES:
        if not os.path.isfile(path):
            continue
        try:
            return ImageFont.truetype(
                path,
                int(font_size),
                index=int(face_index),
            )
        except (OSError, TypeError, ValueError):
            continue
    raise OSError("no mixed-script label font")


def _draw_unicode_label(image, text, origin, color_bgr, font_size=18):
    """Draw a compact label with non-ASCII class names when Pillow is present."""
    height, width = image.shape[:2]
    x = max(2, min(width - 8, int(round(origin[0]))))
    y = max(2, min(height - 8, int(round(origin[1]))))
    try:
        from PIL import Image as PillowImage
        from PIL import ImageDraw

        font = _load_cjk_label_font(font_size)
        text_width, text_height = font.getsize(str(text))
        panel_width = min(width - x, int(text_width) + 14)
        panel_height = min(height - y, int(text_height) + 10)
        panel_rgb = PillowImage.new(
            "RGB",
            (panel_width, panel_height),
            (18, 18, 20),
        )
        draw = ImageDraw.Draw(panel_rgb)
        rgb = tuple(int(value) for value in reversed(color_bgr))
        draw.text((7, 4), str(text), font=font, fill=rgb)
        panel = np.asarray(panel_rgb)[:, :, ::-1]
        image[y:y + panel_height, x:x + panel_width] = panel
        cv2.rectangle(
            image,
            (x, y),
            (x + panel_width - 1, y + panel_height - 1),
            color_bgr,
            1,
            cv2.LINE_AA,
        )
        return image
    except Exception:
        fallback = str(text).encode(
            "ascii",
            errors="replace",
        ).decode("ascii")
        fallback = fallback.replace("?", "").strip() or "TARGET"
        cv2.putText(
            image,
            fallback[:38],
            (x + 4, min(height - 4, y + int(font_size))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.42, float(font_size) / 34.0),
            color_bgr,
            2,
            cv2.LINE_AA,
        )
        return image


def annotate_panorama_for_vlm(
    image,
    stamp,
    age_s,
    candidates=None,
    selected_candidate=None,
    candidate_label_prefix="",
    target_boxes=None,
):
    annotated = image.copy()
    height, width = annotated.shape[:2]
    overlay = annotated.copy()
    for fraction in (0.25, 0.5, 0.75):
        x = int(round(fraction * (width - 1)))
        cv2.line(
            overlay,
            (x, 0),
            (x, height - 1),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    annotated = cv2.addWeighted(annotated, 0.86, overlay, 0.14, 0.0)
    bar_height = max(32, min(52, height // 12))
    cv2.rectangle(
        annotated,
        (0, 0),
        (width - 1, bar_height),
        (18, 18, 20),
        -1,
    )
    banner = (
        "360 PANORAMA %s age=%.2fs | CENTER=FORWARD | "
        "25%%=LEFT | 75%%=RIGHT | EDGES=REAR"
        % (format_stamp(stamp), age_s)
    )
    cv2.putText(
        annotated,
        banner[:118],
        (10, max(20, bar_height - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.42, min(0.62, width / 2500.0)),
        (40, 230, 255),
        2,
        cv2.LINE_AA,
    )
    label_y = min(height - 12, bar_height + 24)
    for fraction, text in (
        (0.01, "REAR"),
        (0.25, "LEFT 90"),
        (0.50, "FRONT"),
        (0.75, "RIGHT 90"),
        (0.91, "REAR"),
    ):
        x = int(round(fraction * (width - 1)))
        cv2.putText(
            annotated,
            text,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (250, 250, 250),
            2,
            cv2.LINE_AA,
        )
    for target in target_boxes or []:
        if not isinstance(target, dict):
            continue
        bbox = target.get(
            "bbox_norm",
            target.get("bbox"),
        )
        try:
            left, top, right, bottom = (
                float(value) for value in bbox
            )
        except (TypeError, ValueError):
            continue
        if not all(
            math.isfinite(value)
            for value in (left, top, right, bottom)
        ):
            continue
        if right <= left or bottom <= top:
            continue
        x1 = int(round(min(1.0, max(0.0, left)) * (width - 1)))
        y1 = int(round(min(1.0, max(0.0, top)) * (height - 1)))
        x2 = int(round(min(1.0, max(0.0, right)) * (width - 1)))
        y2 = int(round(min(1.0, max(0.0, bottom)) * (height - 1)))
        if x2 <= x1 or y2 <= y1:
            continue
        color = (
            (40, 225, 80)
            if target.get("tracked", False)
            else (35, 190, 255)
        )
        thickness = 3 if width >= 900 else 2
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (15, 15, 18),
            thickness + 3,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
            cv2.LINE_AA,
        )
        center_x = (x1 + x2) // 2
        cv2.drawMarker(
            annotated,
            (center_x, y2),
            color,
            cv2.MARKER_CROSS,
            max(12, min(24, width // 60)),
            thickness,
            cv2.LINE_AA,
        )
        label = str(
            target.get(
                "label",
                target.get("class", "target"),
            )
        )[:32]
        confidence = max(
            0.0,
            min(1.0, float(target.get("confidence", 0.0))),
        )
        prefix = "TRACK" if target.get("tracked", False) else "TARGET"
        text = "%s: %s %.0f%%" % (
            prefix,
            label,
            confidence * 100.0,
        )
        label_y = (
            y1 - 8
            if y1 > bar_height + 30
            else min(height - 30, y2 + 8)
        )
        _draw_unicode_label(
            annotated,
            text,
            (
                max(8, min(width - 260, x1)),
                max(bar_height + 4, label_y),
            ),
            color,
            font_size=max(16, min(22, width // 58)),
        )
    if candidates or selected_candidate:
        annotated = annotate_panorama_candidates(
            annotated,
            candidates,
            selected_candidate=selected_candidate,
            label_prefix=candidate_label_prefix,
        )
    return annotated


def annotate_hsgm_candidate_prefixes(
    image,
    candidates,
    prefix="H",
):
    """Prefix HSGM candidate IDs in the VLM copy without changing IDs."""
    if image is None:
        return image
    annotated = image.copy()
    for candidate in candidates or []:
        try:
            u = int(candidate["canvas_u"])
            v = int(candidate["canvas_v"])
            candidate_id = int(candidate["id"])
        except (KeyError, TypeError, ValueError):
            continue
        radius = 9
        cv2.circle(
            annotated,
            (u, v),
            radius,
            (18, 20, 24),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(
            annotated,
            (u, v),
            radius - 1,
            (255, 225, 30),
            -1,
            cv2.LINE_AA,
        )
        text = "%s%d" % (prefix, candidate_id)
        scale = 0.24 if len(text) > 2 else 0.30
        size = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            1,
        )[0]
        cv2.putText(
            annotated,
            text,
            (
                u - size[0] // 2,
                v + size[1] // 2,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (18, 20, 24),
            1,
            cv2.LINE_AA,
        )
    return annotated


def parse_agent_candidate_choice(decision):
    """Return a normalized (route_source, candidate_id) Agent choice."""
    if not isinstance(decision, dict):
        return "", None
    raw_source = decision.get(
        "route_source",
        decision.get(
            "map_source",
            decision.get("candidate_source", ""),
        ),
    )
    source = str(raw_source or "").strip().lower()
    source = re.sub(r"[^a-z]+", "_", source).strip("_")
    if source in {
        "hsgm",
        "global",
        "global_bev",
        "hsgm_global_bev",
        "hsgm_bev",
    }:
        source = "hsgm"
    elif source in {
        "panorama",
        "panoramic",
        "pano",
        "pano_candidates",
        "panorama_candidates",
        "fused",
        "fused_local_bev",
        "local",
        "local_bev",
    }:
        source = "panorama"
    elif source in {
        "geometric",
        "geometry",
        "geometric_bev",
        "geometric_global",
        "geometric_global_bev",
        "global_geometric",
        "global_geometric_bev",
        "map_click",
        "free_point",
    }:
        source = "geometric"
    else:
        source = ""

    raw_id = decision.get("candidate_id")
    candidate_id = None
    if isinstance(raw_id, (int, float)):
        if math.isfinite(float(raw_id)):
            candidate_id = int(raw_id)
    elif raw_id is not None:
        compact = (
            str(raw_id)
            .strip()
            .upper()
            .replace("#", "")
            .replace(" ", "")
        )
        match = re.fullmatch(
            r"(?:(H|HSGM|P|PANO|PANORAMA|FUSED)[:/_-]?)?(\d+)",
            compact,
        )
        if match:
            prefix, digits = match.groups()
            prefix_source = ""
            if prefix in {"H", "HSGM"}:
                prefix_source = "hsgm"
            elif prefix in {"P", "PANO", "PANORAMA", "FUSED"}:
                prefix_source = "panorama"
            if source and prefix_source and source != prefix_source:
                return "", int(digits)
            if prefix_source and not source:
                source = prefix_source
            candidate_id = int(digits)
        else:
            try:
                candidate_id = int(compact)
            except ValueError:
                candidate_id = None
    if source == "geometric":
        candidate_id = None
    return source, candidate_id


def parse_agent_geometric_point(decision):
    """Parse a point normalized inside the Geometric Global BEV map."""
    if not isinstance(decision, dict):
        return None, "invalid_geometric_decision"
    raw_point = decision.get("geometric_point")
    raw_x = None
    raw_y = None
    if isinstance(raw_point, dict):
        raw_x = raw_point.get("x")
        raw_y = raw_point.get("y")
    if raw_x is None:
        for key in (
            "geometric_x",
            "geometry_x",
            "map_x",
            "bev_x",
        ):
            if key in decision:
                raw_x = decision[key]
                break
    if raw_y is None:
        for key in (
            "geometric_y",
            "geometry_y",
            "map_y",
            "bev_y",
        ):
            if key in decision:
                raw_y = decision[key]
                break
    if raw_x is None or raw_y is None:
        return None, "missing_geometric_x_or_y"
    try:
        norm_x = float(raw_x)
        norm_y = float(raw_y)
    except (TypeError, ValueError):
        return None, "invalid_geometric_coordinates"
    if not (
        math.isfinite(norm_x)
        and math.isfinite(norm_y)
        and 0.0 <= norm_x <= 1.0
        and 0.0 <= norm_y <= 1.0
    ):
        return None, "geometric_coordinates_out_of_map"
    return (norm_x, norm_y), ""


def validate_agent_selection_decision(
    decision,
    hsgm_candidates,
    panorama_candidates,
    geometric_masks,
    geometric_meta,
    semantic_objects,
    *,
    min_geometric_range_m=0.35,
    max_geometric_range_m=5.5,
    geometric_clearance_m=0.28,
    geometric_semantic_clearance_m=0.5,
):
    """Validate one Agent route choice before action/coordinate handling."""
    route_source, candidate_id = parse_agent_candidate_choice(decision)
    result = {
        "route_source": route_source,
        "candidate_id": candidate_id,
        "candidate": None,
        "error": "",
    }
    if route_source in ("hsgm", "panorama"):
        candidates = (
            hsgm_candidates
            if route_source == "hsgm"
            else panorama_candidates
        )
        valid_ids = {
            int(item["id"])
            for item in candidates or []
            if item.get("id") is not None
        }
        if candidate_id is None:
            result["error"] = "没有返回 candidate_id"
        elif int(candidate_id) not in valid_ids:
            result["error"] = (
                "%s 候选 candidate_id=%s 不存在"
                % (route_source, candidate_id)
            )
        else:
            result["candidate"] = next(
                dict(item)
                for item in candidates
                if int(item["id"]) == int(candidate_id)
            )
        return result
    if route_source == "geometric":
        point, error = parse_agent_geometric_point(decision)
        if error:
            result["error"] = error
            return result
        candidate, error = validate_hsgm_free_point(
            geometric_masks,
            geometric_meta,
            point[0],
            point[1],
            semantic_objects=semantic_objects,
            min_range_m=min_geometric_range_m,
            max_range_m=max_geometric_range_m,
            clearance_m=geometric_clearance_m,
            semantic_clearance_m=geometric_semantic_clearance_m,
        )
        if candidate is not None and not error:
            try:
                road_mask = (
                    np.asarray(
                        geometric_masks["walkable"],
                        dtype=np.float32,
                    )
                    > 0
                )
                obstacle_mask = (
                    np.asarray(
                        geometric_masks["obstacle"],
                        dtype=np.float32,
                    )
                    > 0
                )
                unknown_mask = (
                    np.asarray(
                        geometric_masks.get(
                            "unknown",
                            np.zeros_like(road_mask),
                        ),
                        dtype=np.float32,
                    )
                    > 0
                )
                resolution = float(
                    geometric_meta["view_range_m"]
                ) / float(road_mask.shape[0])
                origin = (
                    float(geometric_meta["center_x"])
                    - float(geometric_meta["view_range_m"]) / 2.0,
                    float(geometric_meta["center_y"])
                    - float(geometric_meta["view_range_m"]) / 2.0,
                )
                points, waypoints, message = plan_bev_path(
                    np.flipud(road_mask).astype(np.float32),
                    np.flipud(obstacle_mask).astype(np.float32),
                    0.5,
                    0.5,
                    resolution,
                    origin,
                    (
                        float(geometric_meta["robot_x"]),
                        float(geometric_meta["robot_y"]),
                    ),
                    (
                        float(candidate["world_x"]),
                        float(candidate["world_y"]),
                    ),
                    unknown=np.flipud(unknown_mask).astype(
                        np.float32
                    ),
                )
            except (
                KeyError,
                TypeError,
                ValueError,
                ZeroDivisionError,
            ) as exc:
                points = None
                waypoints = None
                message = "BEV 全局 A* 参数无效: %s" % exc
            if points is None or waypoints is None:
                candidate = None
                error = "bev_global_astar_failed:%s" % message
            else:
                candidate["global_plan_waypoints"] = [
                    [
                        round(float(point[0]), 4),
                        round(float(point[1]), 4),
                    ]
                    for point in waypoints
                ]
                candidate["global_plan_points"] = len(points)
                candidate["global_plan_waypoint_count"] = len(
                    waypoints
                )
                length_m = 0.0
                for index in range(1, len(points)):
                    length_m += math.hypot(
                        float(points[index][0])
                        - float(points[index - 1][0]),
                        float(points[index][1])
                        - float(points[index - 1][1]),
                    )
                candidate["global_plan_length_m"] = round(
                    length_m, 3
                )
                candidate["global_plan_message"] = str(message)
        result["candidate"] = candidate
        result["error"] = error
        return result
    result["error"] = (
        "没有返回合法的 route_source；必须是 geometric、hsgm 或 panorama"
    )
    return result


def parse_panorama_target_detection(
    decision,
    image_width=None,
    image_height=None,
):
    """Normalize the VLM's optional detected object and panorama box."""
    if not isinstance(decision, dict):
        return None
    raw = None
    for key in (
        "detected_target",
        "target_detection",
        "detected_object",
    ):
        if key in decision:
            raw = decision[key]
            break
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return None

    label = str(
        raw.get(
            "label",
            raw.get("class", raw.get("name", "")),
        )
        or ""
    ).strip()
    if not label:
        return None
    label = " ".join(label.split())[:48]
    try:
        confidence = float(
            raw.get("confidence", raw.get("score", 0.0))
        )
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence):
        return None
    confidence = max(0.0, min(1.0, confidence))

    bbox = raw.get(
        "bbox_norm",
        raw.get("bbox_xyxy", raw.get("bbox")),
    )
    if isinstance(bbox, dict):
        left = bbox.get("left", bbox.get("x1"))
        top = bbox.get("top", bbox.get("y1"))
        right = bbox.get("right", bbox.get("x2"))
        bottom = bbox.get("bottom", bbox.get("y2"))
        bbox = [left, top, right, bottom]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        left, top, right, bottom = (
            float(value) for value in bbox
        )
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (left, top, right, bottom)
    ):
        return None
    if (
        max(left, top, right, bottom) > 1.0
        and image_width is not None
        and image_height is not None
    ):
        try:
            width = int(image_width)
            height = int(image_height)
        except (TypeError, ValueError):
            return None
        if width < 2 or height < 2:
            return None
        left /= float(width)
        right /= float(width)
        top /= float(height)
        bottom /= float(height)
    if any(
        value < -0.01 or value > 1.01
        for value in (left, top, right, bottom)
    ):
        return None
    left = min(1.0, max(0.0, left))
    top = min(1.0, max(0.0, top))
    right = min(1.0, max(0.0, right))
    bottom = min(1.0, max(0.0, bottom))
    if right - left < 0.005 or bottom - top < 0.005:
        return None
    detection = {
        "label": label,
        "confidence": round(confidence, 4),
        "bbox_norm": [
            round(left, 6),
            round(top, 6),
            round(right, 6),
            round(bottom, 6),
        ],
    }
    raw_distance = raw.get(
        "estimated_distance_m",
        raw.get("distance_to_robot_m"),
    )
    try:
        raw_distance = float(raw_distance)
    except (TypeError, ValueError):
        raw_distance = None
    if (
        raw_distance is not None
        and math.isfinite(raw_distance)
        and 0.05 <= raw_distance <= 50.0
    ):
        detection["estimated_distance_m"] = round(
            raw_distance,
            3,
        )
    return detection


def parse_object_search_response(
    decision,
    requested_name,
    image_width=None,
    image_height=None,
):
    """Validate the VLM's response to a one-shot object search.

    A positive answer is accepted only when it has a matching, usable
    panorama box.  A negative answer is rejected when it also fabricates a
    detection box.  This keeps the search result fail-closed instead of
    turning contradictory model output into a navigation target.
    """
    if not isinstance(decision, dict):
        return None
    requested = " ".join(str(requested_name or "").split())[:64]
    if not requested:
        return None

    exists_value = decision.get(
        "object_exists",
        decision.get("exists"),
    )
    if isinstance(exists_value, bool):
        object_exists = exists_value
    elif isinstance(exists_value, (int, float)) and math.isfinite(
        float(exists_value)
    ) and float(exists_value) in (0.0, 1.0):
        object_exists = bool(exists_value)
    elif isinstance(exists_value, str):
        normalized = exists_value.strip().lower()
        if normalized in ("true", "yes", "1", "存在"):
            object_exists = True
        elif normalized in ("false", "no", "0", "不存在"):
            object_exists = False
        else:
            return None
    else:
        return None

    try:
        confidence = float(decision.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence):
        return None
    confidence = max(0.0, min(1.0, confidence))
    reason = " ".join(
        str(decision.get("reason", "") or "").split()
    )[:180]

    detection = parse_panorama_target_detection(
        decision,
        image_width=image_width,
        image_height=image_height,
    )
    if not object_exists:
        if detection is not None:
            return None
        return {
            "object_exists": False,
            "answer": "不存在",
            "object_name": requested,
            "confidence": round(confidence, 4),
            "reason": reason or "当前全景中没有看到所查询的对象",
            "detected_target": None,
        }

    if detection is None:
        return None
    expected_label = "".join(requested.split()).casefold()
    detected_label = "".join(
        detection["label"].split()
    ).casefold()
    if detected_label != expected_label:
        return None

    estimated_distance_m = None
    raw_detection = decision.get("detected_target")
    for container in (decision, raw_detection):
        if not isinstance(container, dict):
            continue
        raw_distance = container.get(
            "estimated_distance_m",
            container.get("distance_to_robot_m"),
        )
        if raw_distance is None:
            continue
        try:
            value = float(raw_distance)
        except (TypeError, ValueError):
            continue
        if (
            math.isfinite(value)
            and 0.05 <= value <= 50.0
        ):
            estimated_distance_m = round(value, 3)
            break
    if estimated_distance_m is not None:
        detection["estimated_distance_m"] = estimated_distance_m

    # Prefer the conservative value when both the response and the nested
    # detection carry a confidence score.
    detection["confidence"] = round(
        min(confidence, float(detection["confidence"])),
        4,
    )
    return {
        "object_exists": True,
        "answer": "存在",
        "object_name": requested,
        "confidence": detection["confidence"],
        "reason": reason or "当前全景中可见所查询的对象",
        "detected_target": detection,
    }


def parse_instruction_decomposition(decision):
    """Normalize whether an instruction benefits from task decomposition."""
    if not isinstance(decision, dict):
        return {
            "decompose": False,
            "subtasks": [],
            "reason": "分解结果格式无效，改按完整指令直接执行",
        }

    flag_value = None
    for key in (
        "decompose",
        "needs_decomposition",
        "should_decompose",
        "requires_decomposition",
    ):
        if key in decision:
            flag_value = decision[key]
            break
    decompose_requested = None
    if isinstance(flag_value, bool):
        decompose_requested = flag_value
    elif isinstance(flag_value, (int, float)) and math.isfinite(
        float(flag_value)
    ):
        decompose_requested = bool(flag_value)
    elif flag_value is not None:
        normalized = str(flag_value).strip().lower()
        if normalized in {
            "true",
            "yes",
            "1",
            "需要",
            "是",
        }:
            decompose_requested = True
        elif normalized in {
            "false",
            "no",
            "0",
            "不需要",
            "否",
        }:
            decompose_requested = False

    raw_tasks = decision.get(
        "subtasks",
        decision.get("tasks", []),
    )
    tasks = []
    if isinstance(raw_tasks, list):
        for item in raw_tasks[:8]:
            if isinstance(item, dict):
                task = str(
                    item.get(
                        "task",
                        item.get("description", ""),
                    )
                ).strip()
                success = str(
                    item.get(
                        "success",
                        item.get("completion", ""),
                    )
                ).strip()
            else:
                task = str(item).strip()
                success = ""
            if not task:
                continue
            tasks.append(
                {
                    "id": len(tasks) + 1,
                    "task": task[:160],
                    "success": success[:120],
                }
            )

    reason = str(
        decision.get(
            "reason",
            decision.get("decomposition_reason", ""),
        )
    ).strip()[:120]
    if decompose_requested is False:
        return {
            "decompose": False,
            "subtasks": [],
            "reason": reason or "单一目标，不需要拆分",
        }
    if decompose_requested is True and len(tasks) < 2:
        return {
            "decompose": False,
            "subtasks": [],
            "reason": (
                reason
                or "未形成两个以上明确阶段，改按完整指令直接执行"
            ),
        }
    if len(tasks) >= 2:
        return {
            "decompose": True,
            "subtasks": tasks,
            "reason": reason or "包含多个可独立完成和验证的阶段",
        }
    return {
        "decompose": False,
        "subtasks": [],
        "reason": reason or "单一目标，不需要拆分",
    }


def fused_candidates_to_world(candidates, robot_pose):
    """Project fused-local candidate IDs into the world-aligned global frame."""
    if robot_pose is None:
        return []
    try:
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
    except (TypeError, ValueError):
        return []
    if not all(
        math.isfinite(value)
        for value in (robot_x, robot_y, robot_yaw)
    ):
        return []
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    world_candidates = []
    for item in candidates or []:
        try:
            candidate_id = int(item["id"])
            forward_m = float(item["forward_m"])
            left_m = float(item["left_m"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(forward_m)
            and math.isfinite(left_m)
        ):
            continue
        dx = forward_m * cos_yaw - left_m * sin_yaw
        dy = forward_m * sin_yaw + left_m * cos_yaw
        world_candidates.append(
            {
                "id": candidate_id,
                "world_x": round(robot_x + dx, 4),
                "world_y": round(robot_y + dy, 4),
                "world_z": 0.0,
                "forward_m": round(forward_m, 3),
                "left_m": round(left_m, 3),
                "radius_m": round(
                    math.hypot(forward_m, left_m),
                    3,
                ),
                "bearing_deg": round(
                    math.degrees(
                        math.atan2(left_m, forward_m)
                    ),
                    2,
                ),
                "sampling_sector": item.get("sampling_sector"),
                "candidate_source": "fused_local_bev",
            }
        )
    return world_candidates


def choose_safe_observation_candidate(
    candidates,
    robot_pose,
    target_world,
    *,
    standoff_m=1.10,
    min_target_clearance_m=None,
):
    """Choose a validated route candidate for safely observing a target.

    The target footprint is never used directly as an A* goal.  Instead, the
    ideal observation position is one standoff radius in front of the target
    on the robot-facing side, and the closest already validated, connected
    route candidate is selected.  When the target is beyond the local
    candidate horizon this naturally chooses the safe waypoint making the
    most useful progress toward it.
    """
    items = [
        dict(item)
        for item in (candidates or [])
        if isinstance(item, dict)
    ]
    try:
        reported_standoff = round(float(standoff_m), 3)
    except (TypeError, ValueError):
        reported_standoff = None
    summary = {
        "available": False,
        "reason": "no_candidates",
        "standoff_m": reported_standoff,
        "candidate_count": len(items),
        "selected_candidate_id": None,
        "target_distance_m": None,
        "ideal_observation_xyz": None,
    }
    if not items:
        return None, summary
    try:
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
        target_x, target_y = (
            float(target_world[0]),
            float(target_world[1]),
        )
        target_z = (
            float(target_world[2])
            if len(target_world) > 2
            else 0.0
        )
        standoff = float(standoff_m)
    except (IndexError, TypeError, ValueError):
        summary["reason"] = "invalid_pose_or_target"
        return None, summary
    if not all(
        math.isfinite(value)
        for value in (
            robot_x,
            robot_y,
            robot_yaw,
            target_x,
            target_y,
            target_z,
            standoff,
        )
    ) or standoff <= 0.0:
        summary["reason"] = "invalid_pose_or_target"
        return None, summary

    target_range = math.hypot(
        target_x - robot_x,
        target_y - robot_y,
    )
    if target_range <= 1e-4:
        summary["reason"] = "target_at_robot"
        return None, summary
    approach_x = (target_x - robot_x) / target_range
    approach_y = (target_y - robot_y) / target_range
    ideal_observation = np.array(
        [
            target_x - approach_x * standoff,
            target_y - approach_y * standoff,
            target_z,
        ],
        dtype=np.float64,
    )
    minimum_target_clearance = (
        max(0.60, standoff * 0.55)
        if min_target_clearance_m is None
        else max(0.0, float(min_target_clearance_m))
    )
    summary.update(
        {
            "available": True,
            "reason": "no_safe_candidate",
            "target_distance_m": round(target_range, 3),
            "minimum_target_clearance_m": round(
                minimum_target_clearance,
                3,
            ),
            "ideal_observation_xyz": [
                round(float(value), 4)
                for value in ideal_observation
            ],
        }
    )

    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    evaluated = []
    for item in items:
        try:
            if (
                item.get("world_x") is not None
                and item.get("world_y") is not None
            ):
                world_x = float(item["world_x"])
                world_y = float(item["world_y"])
            else:
                forward = float(item["forward_m"])
                left = float(item["left_m"])
                world_x = (
                    robot_x
                    + forward * cos_yaw
                    - left * sin_yaw
                )
                world_y = (
                    robot_y
                    + forward * sin_yaw
                    + left * cos_yaw
                )
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(world_x) or not math.isfinite(world_y):
            continue
        dx = world_x - robot_x
        dy = world_y - robot_y
        robot_distance = math.hypot(dx, dy)
        if robot_distance <= 0.16:
            continue
        progress = dx * approach_x + dy * approach_y
        lateral = abs(dx * approach_y - dy * approach_x)
        target_distance = math.hypot(
            world_x - target_x,
            world_y - target_y,
        )
        ideal_distance = math.hypot(
            world_x - float(ideal_observation[0]),
            world_y - float(ideal_observation[1]),
        )
        try:
            clearance = float(item.get("clearance_m", 0.0))
        except (TypeError, ValueError):
            clearance = 0.0
        if not math.isfinite(clearance):
            clearance = 0.0
        lateral_limit = max(0.55, 0.26 * target_range)
        excess_lateral = max(0.0, lateral - lateral_limit)
        backward_penalty = max(0.0, -progress) * 0.50
        behind_target_penalty = (
            max(0.0, progress - target_range) * 0.65
        )
        score = (
            ideal_distance
            + excess_lateral * 1.8
            + backward_penalty
            + behind_target_penalty
            - min(clearance, 1.0) * 0.20
        )
        evaluation = {
            "item": item,
            "world_x": world_x,
            "world_y": world_y,
            "distance_to_ideal_m": ideal_distance,
            "target_distance_m": target_distance,
            "progress_m": progress,
            "lateral_m": lateral,
            "clearance_m": clearance,
            "score": score,
            "safe_standoff": (
                target_distance >= minimum_target_clearance
                and robot_distance >= 0.20
            ),
        }
        if evaluation["safe_standoff"]:
            evaluated.append(evaluation)

    if not evaluated:
        summary["reason"] = "no_candidate_outside_target_clearance"
        return None, summary
    selected_evaluation = min(
        evaluated,
        key=lambda value: (
            value["score"],
            int(value["item"].get("id", 999999)),
        ),
    )
    selected = dict(selected_evaluation["item"])
    selected["observation_goal"] = True
    selected["observation_world_xy"] = [
        round(selected_evaluation["world_x"], 4),
        round(selected_evaluation["world_y"], 4),
    ]
    selected["observation_target_distance_m"] = round(
        selected_evaluation["target_distance_m"],
        3,
    )
    selected["observation_progress_m"] = round(
        selected_evaluation["progress_m"],
        3,
    )
    selected["observation_lateral_m"] = round(
        selected_evaluation["lateral_m"],
        3,
    )
    selected["observation_standoff_m"] = round(standoff, 3)
    summary.update(
        {
            "reason": "safe_observation_candidate",
            "selected_candidate_id": int(
                selected.get("id", -1)
            ),
            "selected_world_xyz": [
                round(selected_evaluation["world_x"], 4),
                round(selected_evaluation["world_y"], 4),
                round(target_z, 4),
            ],
            "selected_target_distance_m": round(
                selected_evaluation["target_distance_m"],
                3,
            ),
            "selected_ideal_distance_m": round(
                selected_evaluation["distance_to_ideal_m"],
                3,
            ),
            "selected_lateral_m": round(
                selected_evaluation["lateral_m"],
                3,
            ),
            "selected_clearance_m": round(
                selected_evaluation["clearance_m"],
                3,
            ),
        }
    )
    return selected, summary


def global_bev_local_sampling_mask(
    local_size,
    local_range_m,
    robot_pose,
    global_image,
    global_meta,
    obstacle_clearance_m=0.10,
):
    """Project the global known-obstacle gate into the local BEV grid.

    Local fusion remains the owner of the required robot clearance.  This mask
    only guides candidate sampling away from obstacles already confirmed in
    Geometric Global BEV, so a globally rejected point can be replaced by a
    nearby point in the same current reachable branch instead of deleting the
    entire direction.
    """
    try:
        size = int(local_size)
        local_range = float(local_range_m)
    except (TypeError, ValueError):
        return None
    if size < 16 or local_range <= 1e-6:
        return None
    if (
        global_image is None
        or not isinstance(global_image, np.ndarray)
        or global_image.ndim < 2
        or not isinstance(global_meta, dict)
    ):
        return None
    try:
        center_x = float(global_meta["center_x"])
        center_y = float(global_meta["center_y"])
        view_range = float(global_meta["view_range_m"])
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (
            center_x,
            center_y,
            view_range,
            robot_x,
            robot_y,
            robot_yaw,
        )
    ) or view_range <= 1e-6:
        return None

    _, blocked, _ = extract_global_bev_masks(global_image)
    height, width = blocked.shape[:2]
    pixels_per_m_x = float(width) / view_range
    pixels_per_m_y = float(height) / view_range
    clearance_m = max(0.0, float(obstacle_clearance_m))
    clearance_x = (
        max(1, int(math.ceil(clearance_m * pixels_per_m_x)))
        if clearance_m > 0.0
        else 0
    )
    clearance_y = (
        max(1, int(math.ceil(clearance_m * pixels_per_m_y)))
        if clearance_m > 0.0
        else 0
    )
    blocked_dilated = cv2.dilate(
        blocked.astype(np.uint8),
        np.ones(
            (clearance_y * 2 + 1, clearance_x * 2 + 1),
            dtype=np.uint8,
        ),
    ).astype(bool)
    globally_allowed = ~blocked_dilated

    center = size // 2
    yy, xx = np.indices((size, size), dtype=np.float64)
    pixels_per_m = float(size) / local_range
    forward = (float(center) - yy) / pixels_per_m
    left = (float(center) - xx) / pixels_per_m
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    world_x = (
        robot_x
        + forward * cos_yaw
        - left * sin_yaw
    )
    world_y = (
        robot_y
        + forward * sin_yaw
        + left * cos_yaw
    )
    global_u = np.rint(
        float(width // 2)
        + (world_x - center_x) * pixels_per_m_x
    ).astype(np.int32)
    global_v = np.rint(
        float(height // 2)
        - (world_y - center_y) * pixels_per_m_y
    ).astype(np.int32)
    valid = (
        (global_u >= 0)
        & (global_u < width)
        & (global_v >= 0)
        & (global_v < height)
    )
    allowed = np.zeros((size, size), dtype=bool)
    allowed[valid] = globally_allowed[
        global_v[valid],
        global_u[valid],
    ]
    return allowed


def filter_fused_candidates_with_global_bev(
    candidates,
    robot_pose,
    global_image,
    global_meta,
    obstacle_clearance_m=0.35,
):
    """Reject local candidates that hit known global-BEV obstacles.

    The fused current-frame map establishes connectivity and current safety.
    This second gate rejects points whose world projection is outside the
    Geometric Global BEV or inside a known global obstacle clearance zone.
    Global unknown cells remain allowed because they are commonly the next
    frontier and are already constrained by the current local evidence.  If
    the global map and metadata are not simultaneously available, candidates
    fail closed rather than bypassing the required second safety gate.
    """
    local_candidates = [
        dict(item) for item in (candidates or [])
    ]
    summary = {
        "available": False,
        "checked_count": 0,
        "kept_count": len(local_candidates),
        "rejected_count": 0,
        "obstacle_clearance_m": round(
            max(0.0, float(obstacle_clearance_m)),
            3,
        ),
        "rejected_candidates": [],
        "reason": "",
    }
    if not local_candidates:
        return [], summary
    geometry_ok = (
        global_image is not None
        and isinstance(global_image, np.ndarray)
        and global_image.ndim == 3
        and global_image.shape[0] > 0
        and global_image.shape[1] > 0
        and isinstance(global_meta, dict)
    )
    if geometry_ok:
        try:
            center_x = float(global_meta["center_x"])
            center_y = float(global_meta["center_y"])
            view_range = float(global_meta["view_range_m"])
        except (KeyError, TypeError, ValueError):
            geometry_ok = False
        else:
            geometry_ok = (
                math.isfinite(center_x)
                and math.isfinite(center_y)
                and math.isfinite(view_range)
                and view_range > 1e-6
            )
    if not geometry_ok:
        summary["kept_count"] = 0
        summary["rejected_count"] = len(local_candidates)
        summary["reason"] = "geometric_global_bev_unavailable"
        return [], summary

    projected = {
        int(item["id"]): dict(item)
        for item in fused_candidates_to_world(
            local_candidates,
            robot_pose,
        )
    }
    if not projected:
        summary.update(
            {
                "available": True,
                "checked_count": len(local_candidates),
                "kept_count": 0,
                "rejected_count": len(local_candidates),
                "reason": "candidate_world_projection_unavailable",
            }
        )
        return [], summary

    height, width = global_image.shape[:2]
    pixels_per_m_x = float(width) / view_range
    pixels_per_m_y = float(height) / view_range
    center_u = width // 2
    center_v = height // 2
    clearance_m = max(0.0, float(obstacle_clearance_m))
    clearance_px_x = max(
        1,
        int(math.ceil(clearance_m * pixels_per_m_x)),
    )
    clearance_px_y = max(
        1,
        int(math.ceil(clearance_m * pixels_per_m_y)),
    )
    _, global_obstacle, _ = extract_global_bev_masks(global_image)
    kept = []
    rejected = []
    for candidate in local_candidates:
        try:
            candidate_id = int(candidate["id"])
        except (KeyError, TypeError, ValueError):
            rejected.append(
                {
                    "id": None,
                    "reason": "invalid_candidate_id",
                }
            )
            continue
        world_candidate = projected.get(candidate_id)
        if world_candidate is None:
            rejected.append(
                {
                    "id": candidate_id,
                    "reason": "world_projection_unavailable",
                }
            )
            continue
        world_x = float(world_candidate["world_x"])
        world_y = float(world_candidate["world_y"])
        u_float = (
            center_u
            + (world_x - center_x) * pixels_per_m_x
        )
        v_float = (
            center_v
            - (world_y - center_y) * pixels_per_m_y
        )
        if not (
            math.isfinite(u_float)
            and math.isfinite(v_float)
            and 0 <= u_float < width
            and 0 <= v_float < height
        ):
            rejected.append(
                {
                    "id": candidate_id,
                    "world_x": round(world_x, 4),
                    "world_y": round(world_y, 4),
                    "reason": "outside_geometric_global_bev",
                }
            )
            continue
        u = int(round(u_float))
        v = int(round(v_float))
        y0 = max(0, v - clearance_px_y)
        y1 = min(height, v + clearance_px_y + 1)
        x0 = max(0, u - clearance_px_x)
        x1 = min(width, u + clearance_px_x + 1)
        if bool(global_obstacle[y0:y1, x0:x1].any()):
            rejected.append(
                {
                    "id": candidate_id,
                    "world_x": round(world_x, 4),
                    "world_y": round(world_y, 4),
                    "reason": "geometric_global_bev_obstacle",
                }
            )
            continue
        safe = dict(candidate)
        safe["geometric_global_bev_checked"] = True
        safe["geometric_global_bev_clearance_m"] = round(
            clearance_m,
            3,
        )
        kept.append(safe)

    summary.update(
        {
            "available": True,
            "checked_count": len(local_candidates),
            "kept_count": len(kept),
            "rejected_count": len(rejected),
            "rejected_candidates": rejected[:12],
            "reason": (
                "all_candidates_rejected"
                if not kept
                else "ok"
            ),
        }
    )
    return kept, summary


def _candidate_sector_from_bearing(bearing_deg, sector_count=12):
    sector_count = max(1, int(sector_count))
    bearing = math.radians(float(bearing_deg))
    return int(
        math.floor(
            (bearing + math.pi)
            / (2.0 * math.pi)
            * float(sector_count)
        )
    ) % int(sector_count)


def _fused_candidate_pixel(forward_m, left_m, result):
    if not isinstance(result, dict):
        return None
    try:
        size = int(result["size"])
        range_m = float(result["range_m"])
    except (KeyError, TypeError, ValueError):
        return None
    if size <= 0 or range_m <= 1e-6:
        return None
    pixels_per_m = float(size) / range_m
    center = size // 2
    u = int(round(center - float(left_m) * pixels_per_m))
    v = int(round(center - float(forward_m) * pixels_per_m))
    if not (0 <= u < size and 0 <= v < size):
        return None
    return u, v


def _fused_candidate_hits_local_obstacle(
    pixel,
    result,
    margin_px=2,
):
    if pixel is None or not isinstance(result, dict):
        return False
    u, v = int(pixel[0]), int(pixel[1])
    for key in ("obstacle_mask", "safety_obstacle_mask"):
        mask = result.get(key)
        if (
            mask is None
            or getattr(mask, "shape", None) is None
            or mask.shape[:2] != (
                int(result.get("size", 0)),
                int(result.get("size", 0)),
            )
        ):
            continue
        height, width = mask.shape[:2]
        y0 = max(0, v - margin_px)
        y1 = min(height, v + margin_px + 1)
        x0 = max(0, u - margin_px)
        x1 = min(width, u + margin_px + 1)
        if bool(mask[y0:y1, x0:x1].any()):
            return True
    return False


def merge_hsgm_fallback_candidates(
    primary_candidates,
    hsgm_candidates,
    robot_pose,
    result,
    *,
    min_range_m,
    preferred_max_range_m,
    fallback_max_range_m,
    min_spacing_m,
    max_candidates,
    sector_count=12,
):
    """Fill missing fused-BEV sectors with globally validated HSGM points."""
    merged = [
        dict(item) for item in (primary_candidates or [])
    ]
    summary = {
        "available": False,
        "input_count": len(hsgm_candidates or []),
        "preferred_added": 0,
        "emergency_added": 0,
        "rejected_local_obstacle": 0,
        "rejected_outside_local_free": 0,
        "rejected_spacing": 0,
        "reason": "",
    }
    if not hsgm_candidates:
        summary["reason"] = "hsgm_candidates_unavailable"
        return merged, summary
    try:
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
    except (TypeError, ValueError):
        summary["reason"] = "robot_pose_unavailable"
        return merged, summary
    if not all(
        math.isfinite(value)
        for value in (robot_x, robot_y, robot_yaw)
    ):
        summary["reason"] = "robot_pose_unavailable"
        return merged, summary

    summary["available"] = True
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    used_sectors = set()
    for item in merged:
        try:
            used_sectors.add(int(item["sampling_sector"]))
        except (KeyError, TypeError, ValueError):
            try:
                used_sectors.add(
                    _candidate_sector_from_bearing(
                        item["bearing_deg"],
                        sector_count=sector_count,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue

    proposals = []
    for item in hsgm_candidates:
        if not isinstance(item, dict):
            continue
        try:
            world_x = float(item["world_x"])
            world_y = float(item["world_y"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(world_x)
            and math.isfinite(world_y)
        ):
            continue
        dx = world_x - robot_x
        dy = world_y - robot_y
        forward = dx * cos_yaw + dy * sin_yaw
        left = -dx * sin_yaw + dy * cos_yaw
        radius = math.hypot(forward, left)
        if not (
            min_range_m <= radius <= fallback_max_range_m
        ):
            continue
        bearing_deg = math.degrees(math.atan2(left, forward))
        sector = _candidate_sector_from_bearing(
            bearing_deg,
            sector_count=sector_count,
        )
        if sector in used_sectors:
            continue
        pixel = _fused_candidate_pixel(forward, left, result)
        if pixel is None:
            continue
        free_mask = result.get("free_mask")
        if (
            free_mask is not None
            and free_mask.shape[:2]
            == (
                int(result.get("size", free_mask.shape[0])),
                int(result.get("size", free_mask.shape[1])),
            )
            and not bool(free_mask[int(pixel[1]), int(pixel[0])])
        ):
            summary["rejected_outside_local_free"] += 1
            continue
        if _fused_candidate_hits_local_obstacle(pixel, result):
            summary["rejected_local_obstacle"] += 1
            continue
        proposals.append(
            {
                "id": sector + 1,
                "forward_m": round(forward, 3),
                "left_m": round(left, 3),
                "radius_m": round(radius, 3),
                "bearing_deg": round(bearing_deg, 2),
                "sampling_sector": sector,
                "fused_bev_pixel": [int(pixel[0]), int(pixel[1])],
                "fused_bev_x": round(
                    float(pixel[0]) / max(1.0, float(result["size"] - 1)),
                    6,
                ),
                "fused_bev_y": round(
                    float(pixel[1]) / max(1.0, float(result["size"] - 1)),
                    6,
                ),
                "clearance_m": round(
                    float(item.get("clearance_m", 0.0)),
                    3,
                ),
                "candidate_source": "hsgm_global_bev_fallback",
                "hsgm_candidate_id": item.get("id"),
                "global_fallback": True,
                "distance_fallback": (
                    radius > preferred_max_range_m
                ),
            }
        )

    def spacing_conflict(candidate):
        return any(
            math.hypot(
                float(candidate["forward_m"])
                - float(existing["forward_m"]),
                float(candidate["left_m"])
                - float(existing["left_m"]),
            )
            < min_spacing_m
            for existing in merged
        )

    proposals.sort(
        key=lambda item: (
            bool(item["distance_fallback"]),
            float(item["radius_m"]),
            -float(item["clearance_m"]),
        )
    )
    for allow_emergency in (False, True):
        for candidate in proposals:
            if len(merged) >= int(max_candidates):
                break
            is_emergency = bool(candidate["distance_fallback"])
            if is_emergency != allow_emergency:
                continue
            sector = int(candidate["sampling_sector"])
            if sector in used_sectors:
                continue
            if is_emergency and merged:
                continue
            if spacing_conflict(candidate):
                summary["rejected_spacing"] += 1
                continue
            merged.append(dict(candidate))
            used_sectors.add(sector)
            if is_emergency:
                summary["emergency_added"] += 1
            else:
                summary["preferred_added"] += 1
        if merged:
            break
    summary["reason"] = "ok" if merged else "no_safe_hsgm_fallback"
    return sorted(
        merged,
        key=lambda item: float(item.get("bearing_deg", 0.0)),
    ), summary


def merge_panorama_ground_fallback_candidates(
    primary_candidates,
    panorama_candidates,
    result,
    *,
    min_spacing_m,
    max_candidates,
    sector_count=12,
):
    """Use panorama ground regions only when geometric candidates are empty."""
    merged = [
        dict(item) for item in (primary_candidates or [])
    ]
    summary = {
        "available": bool(panorama_candidates),
        "input_count": len(panorama_candidates or []),
        "added": 0,
        "rejected_local_obstacle": 0,
        "reason": "",
    }
    if merged:
        summary["reason"] = "primary_candidates_available"
        return merged, summary
    if not panorama_candidates:
        summary["reason"] = "panorama_ground_candidates_empty"
        return merged, summary

    used_sectors = set()
    proposals = sorted(
        (dict(item) for item in panorama_candidates),
        key=lambda item: (
            float(item.get("radius_m", 0.0)),
            -float(item.get("visual_ground_support", 0.0)),
        ),
    )
    for item in proposals:
        if len(merged) >= int(max_candidates):
            break
        try:
            forward = float(item["forward_m"])
            left = float(item["left_m"])
        except (KeyError, TypeError, ValueError):
            continue
        bearing_deg = math.degrees(math.atan2(left, forward))
        sector = _candidate_sector_from_bearing(
            bearing_deg,
            sector_count=sector_count,
        )
        if sector in used_sectors:
            continue
        pixel = _fused_candidate_pixel(forward, left, result)
        if pixel is None:
            continue
        if _fused_candidate_hits_local_obstacle(pixel, result):
            summary["rejected_local_obstacle"] += 1
            continue
        if any(
            math.hypot(
                forward - float(existing["forward_m"]),
                left - float(existing["left_m"]),
            )
            < min_spacing_m
            for existing in merged
        ):
            continue
        item.update(
            {
                "id": sector + 1,
                "sampling_sector": sector,
                "fused_bev_pixel": [int(pixel[0]), int(pixel[1])],
                "fused_bev_x": round(
                    float(pixel[0]) / max(1.0, float(result["size"] - 1)),
                    6,
                ),
                "fused_bev_y": round(
                    float(pixel[1]) / max(1.0, float(result["size"] - 1)),
                    6,
                ),
                "panorama_visual_support": round(
                    float(item.get("visual_ground_support", 0.0)),
                    3,
                ),
                "candidate_source": "panorama_ground_fallback",
                "panorama_ground_fallback": True,
            }
        )
        merged.append(item)
        used_sectors.add(sector)
        summary["added"] += 1
    summary["reason"] = "ok" if merged else "no_safe_panorama_fallback"
    return sorted(
        merged,
        key=lambda item: float(item.get("bearing_deg", 0.0)),
    ), summary


def filter_agent_candidates_with_spatial_memory(
    hsgm_candidates,
    panorama_candidates,
    memory,
    robot_pose,
    *,
    recent_count=8,
    repeat_radius_m=1.0,
    visited_radius_m=0.75,
):
    """Annotate and suppress candidates that return to visited goal cells."""
    robot_xy = None
    if robot_pose is not None:
        try:
            robot_x, robot_y = (
                float(robot_pose[0]),
                float(robot_pose[1]),
            )
            if math.isfinite(robot_x) and math.isfinite(robot_y):
                robot_xy = robot_x, robot_y
        except (TypeError, ValueError, IndexError):
            robot_xy = None

    recent = list((memory or [])[-max(1, int(recent_count)):])
    visited_goals = []
    for item in recent:
        if not isinstance(item, dict):
            continue
        try:
            world_x = float(item["world_x"])
            world_y = float(item["world_y"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(world_x)
            and math.isfinite(world_y)
        ):
            continue
        reached = item.get("reached") is True
        if not reached and robot_xy is not None:
            reached = (
                math.hypot(
                    world_x - robot_xy[0],
                    world_y - robot_xy[1],
                )
                <= visited_radius_m
            )
        if reached:
            visited_goals.append(
                (
                    int(item.get("sequence", 0)),
                    world_x,
                    world_y,
                )
            )

    def annotate(candidates):
        annotated = []
        for candidate in candidates or []:
            item = dict(candidate)
            world = None
            try:
                world_x = float(item["world_x"])
                world_y = float(item["world_y"])
                if math.isfinite(world_x) and math.isfinite(world_y):
                    world = world_x, world_y
            except (KeyError, TypeError, ValueError):
                world = None
            if world is None and robot_pose is not None:
                projected = fused_candidates_to_world(
                    [item],
                    robot_pose,
                )
                if projected:
                    world = (
                        float(projected[0]["world_x"]),
                        float(projected[0]["world_y"]),
                    )
            nearest = None
            if world is not None and visited_goals:
                nearest = min(
                    visited_goals,
                    key=lambda goal: math.hypot(
                        world[0] - goal[1],
                        world[1] - goal[2],
                    ),
                )
            if nearest is None:
                repeat_distance = None
                repeat_sequence = None
                repeat = False
            else:
                repeat_distance = math.hypot(
                    world[0] - nearest[1],
                    world[1] - nearest[2],
                )
                repeat_sequence = nearest[0]
                repeat = repeat_distance <= repeat_radius_m
            item["recent_visited_goal_distance_m"] = (
                None
                if repeat_distance is None
                else round(repeat_distance, 3)
            )
            item["recent_visited_goal_sequence"] = repeat_sequence
            item["recent_visited_goal_repeat"] = bool(repeat)
            annotated.append(item)
        return annotated

    hsgm_annotated = annotate(hsgm_candidates)
    panorama_annotated = annotate(panorama_candidates)
    combined = hsgm_annotated + panorama_annotated
    removed_hsgm = []
    removed_panorama = []
    kept_hsgm = []
    for item in hsgm_annotated:
        if item.get("recent_visited_goal_repeat"):
            removed_hsgm.append(item.get("id"))
        else:
            kept_hsgm.append(item)
    kept_panorama = []
    for item in panorama_annotated:
        if item.get("recent_visited_goal_repeat"):
            removed_panorama.append(item.get("id"))
        else:
            kept_panorama.append(item)
    active = bool(visited_goals and (removed_hsgm or removed_panorama))
    all_candidates_overlap = bool(
        visited_goals and combined and not kept_hsgm and not kept_panorama
    )
    summary = {
        "visited_goal_count": len(visited_goals),
        "visited_sequences": [
            sequence for sequence, _, _ in visited_goals
        ],
        "filter_active": active,
        "all_candidates_overlap_visited": all_candidates_overlap,
        "removed_hsgm_ids": removed_hsgm,
        "removed_panorama_ids": removed_panorama,
        "remaining_hsgm_count": len(kept_hsgm),
        "remaining_panorama_count": len(kept_panorama),
        "recent_count": len(recent),
        "repeat_radius_m": round(float(repeat_radius_m), 3),
    }
    return kept_hsgm, kept_panorama, summary


SPATIAL_MEMORY_MAX_POINTS = 512


def append_spatial_goal(
    memory,
    result,
    stamp,
    goal_topic,
    max_points=SPATIAL_MEMORY_MAX_POINTS,
):
    """Append one approved, published goal to session-only spatial memory."""
    try:
        target = result["target_xyz"]
        world_x = float(target[0])
        world_y = float(target[1])
        world_z = float(target[2]) if len(target) > 2 else 0.0
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if not all(
        math.isfinite(value)
        for value in (world_x, world_y, world_z)
    ):
        return None
    try:
        selected_at = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    except (AttributeError, TypeError, ValueError):
        selected_at = 0.0
    previous = memory[-1] if memory else None
    distance_from_previous = 0.0
    if previous is not None:
        try:
            distance_from_previous = math.hypot(
                world_x - float(previous["world_x"]),
                world_y - float(previous["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            distance_from_previous = 0.0
    try:
        candidate_id = (
            None
            if result.get("candidate_id") is None
            else int(result["candidate_id"])
        )
    except (TypeError, ValueError):
        candidate_id = None
    sequence = (
        int(memory[-1].get("sequence", len(memory))) + 1
        if memory
        else 1
    )
    entry = {
        "sequence": sequence,
        "world_x": round(world_x, 4),
        "world_y": round(world_y, 4),
        "world_z": round(world_z, 4),
        "selected_at": round(selected_at, 6),
        "goal_topic": str(goal_topic),
        "target_source": str(result.get("target_source", "")),
        "route_source": str(result.get("route_source", "")),
        "selected_map_source": str(
            result.get("selected_map_source", "")
        ),
        "candidate_id": candidate_id,
        "reached": False,
        "reached_at": None,
        "distance_from_previous_m": round(
            distance_from_previous,
            3,
        ),
    }
    memory.append(entry)
    if max_points > 0 and len(memory) > max_points:
        del memory[:-max_points]
    return entry


def build_bev_global_route_queue(
    waypoints,
    current_xy,
    final_xy,
    *,
    minimum_spacing_m=0.25,
):
    """Build sequential SCAN goals from a Geometric Global BEV A* route."""
    try:
        current_x, current_y = (
            float(current_xy[0]),
            float(current_xy[1]),
        )
        final_x, final_y = (
            float(final_xy[0]),
            float(final_xy[1]),
        )
    except (TypeError, ValueError, IndexError):
        return []
    if not all(
        math.isfinite(value)
        for value in (
            current_x,
            current_y,
            final_x,
            final_y,
        )
    ):
        return []
    spacing = max(0.0, float(minimum_spacing_m))
    result = []
    for raw in waypoints or []:
        try:
            point = (float(raw[0]), float(raw[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if not (
            math.isfinite(point[0])
            and math.isfinite(point[1])
        ):
            continue
        if (
            math.hypot(
                point[0] - current_x,
                point[1] - current_y,
            )
            < spacing
        ):
            continue
        if result and (
            math.hypot(
                point[0] - result[-1][0],
                point[1] - result[-1][1],
            )
            < spacing
        ):
            continue
        result.append(point)
    if not result or (
        math.hypot(
            result[-1][0] - final_x,
            result[-1][1] - final_y,
        )
        > 0.05
    ):
        result.append((final_x, final_y))
    return result


def spatial_memory_total_length_m(memory):
    total = 0.0
    previous = None
    for item in memory or []:
        try:
            current = (
                float(item["world_x"]),
                float(item["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            previous = None
            continue
        if not all(math.isfinite(value) for value in current):
            previous = None
            continue
        if previous is not None:
            total += math.hypot(
                current[0] - previous[0],
                current[1] - previous[1],
            )
        previous = current
    return total


ODOMETRY_TRAJECTORY_MAX_POINTS = 4096
ODOMETRY_TRAJECTORY_MIN_STEP_M = 0.08
ODOMETRY_TRAJECTORY_MAX_STEP_M = 0.35
ODOMETRY_TRAJECTORY_MAX_TIME_GAP_S = 1.0


def append_odometry_trajectory(
    trajectory,
    world_x,
    world_y,
    world_z=0.0,
    odom_stamp_ns=0,
    *,
    min_step_m=ODOMETRY_TRAJECTORY_MIN_STEP_M,
    max_step_m=ODOMETRY_TRAJECTORY_MAX_STEP_M,
    max_time_gap_s=ODOMETRY_TRAJECTORY_MAX_TIME_GAP_S,
    max_points=ODOMETRY_TRAJECTORY_MAX_POINTS,
):
    """Record a sampled actual robot path and break unsafe data gaps."""
    try:
        world_x = float(world_x)
        world_y = float(world_y)
        world_z = float(world_z)
        stamp_value = int(odom_stamp_ns)
        min_step = max(0.0, float(min_step_m))
        max_step = max(min_step, float(max_step_m))
        max_time_gap = max(0.0, float(max_time_gap_s))
        point_limit = max(2, int(max_points))
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (world_x, world_y, world_z)
    ):
        return None

    connected = False
    segment_id = 1
    sequence = 1
    if trajectory:
        last = trajectory[-1]
        try:
            distance = math.hypot(
                world_x - float(last["world_x"]),
                world_y - float(last["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            distance = math.inf
        if math.isfinite(distance) and distance < min_step:
            return None
        time_continuous = True
        try:
            previous_stamp = int(
                last.get("odom_stamp_ns", 0)
            )
            if previous_stamp > 0 and stamp_value > 0:
                time_gap_s = (
                    stamp_value - previous_stamp
                ) / 1e9
                time_continuous = (
                    0.0 <= time_gap_s <= max_time_gap
                )
        except (TypeError, ValueError):
            time_continuous = False
        connected = bool(
            math.isfinite(distance)
            and distance <= max_step
            and time_continuous
        )
        try:
            segment_id = int(last.get("segment_id", 1))
        except (TypeError, ValueError):
            segment_id = 1
        if not connected:
            segment_id += 1
        try:
            sequence = int(last.get("sequence", len(trajectory))) + 1
        except (TypeError, ValueError):
            sequence = len(trajectory) + 1

    entry = {
        "sequence": sequence,
        "segment_id": segment_id,
        "connected_from_previous": connected,
        "draw_marker": False,
        "world_x": round(world_x, 4),
        "world_y": round(world_y, 4),
        "world_z": round(world_z, 4),
        "odom_stamp_ns": stamp_value,
        "source": "odometry_actual_path",
    }
    trajectory.append(entry)
    if len(trajectory) > point_limit:
        del trajectory[:-point_limit]
    if trajectory:
        trajectory[0]["connected_from_previous"] = False
    return entry


def format_spatial_memory_prompt(
    memory,
    robot_pose=None,
    recent_limit=10,
):
    """Describe the approved-goal history relative to current robot pose."""
    if not memory:
        return (
            "\n历史空间记忆（仅本次启动）：目前还没有已批准并发送给"
            "导航的历史选点，所有当前可通行区域都尚未被历史选点覆盖。"
            "Geometric Global BEV 中的紫色 HISTORY 来自里程计记录的"
            "实际行进轨迹，不会在相邻选点之间补画直线。\n"
        )
    pose = None
    if robot_pose is not None:
        try:
            robot_x, robot_y, robot_yaw = (
                float(value) for value in robot_pose[:3]
            )
            if all(
                math.isfinite(value)
                for value in (robot_x, robot_y, robot_yaw)
            ):
                pose = robot_x, robot_y, robot_yaw
        except (TypeError, ValueError):
            pose = None
    history = list(memory)
    try:
        recent_count = max(1, int(recent_limit))
    except (TypeError, ValueError):
        recent_count = 10
    # Keep the full recent working set and an evenly spaced sample of older
    # goals.  This preserves the complete route shape in a compact prompt
    # without growing request latency linearly with the 512-point history.
    if len(history) <= recent_count * 2:
        context_points = history
        older_was_sampled = False
    else:
        older = history[:-recent_count]
        sample_count = recent_count
        if sample_count <= 1 or len(older) <= 1:
            sampled_older = [older[0]]
        else:
            sampled_older = [
                older[
                    int(
                        round(
                            index
                            * (len(older) - 1)
                            / float(sample_count - 1)
                        )
                    )
                ]
                for index in range(sample_count)
            ]
        context_points = sampled_older + history[-recent_count:]
        older_was_sampled = True
    lines = [
        "历史空间记忆（仅本次启动）：已记录 %d 个已批准并发送给"
        "导航的目标点，选点路径长度约 %.2f 米。Geometric Global BEV "
        "中的紫色 HISTORY 是里程计持续记录的机械狗实际行进轨迹，"
        "不是把相邻选点直接连线；实际轨迹遇到定位跳变时会断开。"
        "选点记录以目标近似机器人已经探索过的方向，不保证每个目标"
        "都已实际到达。不在历史选点上的"
        "可通行区域只表示尚未纳入历史选点，不等于障碍或不可达。"
        % (
            len(memory),
            spatial_memory_total_length_m(memory),
        )
    ]
    if older_was_sampled:
        lines.append(
            "下面按旧到新列出轨迹代表点：较早部分为等间隔抽样，"
            "最近 %d 个完整保留；完整选点记录保留在程序内存中，"
            "当前请求只提供上述代表点。Geometric Global BEV 的紫色"
            "实际行进轨迹与这些选点记录是两个独立信息源。"
            % recent_count
        )
    if pose is not None:
        robot_x, robot_y, robot_yaw = pose
        cos_yaw = math.cos(robot_yaw)
        sin_yaw = math.sin(robot_yaw)
        point_rows = []
        for item in context_points:
            try:
                dx = float(item["world_x"]) - robot_x
                dy = float(item["world_y"]) - robot_y
            except (KeyError, TypeError, ValueError):
                continue
            forward = dx * cos_yaw + dy * sin_yaw
            left = -dx * sin_yaw + dy * cos_yaw
            point_rows.append(
                "#%s 前%+.1fm 左%+.1fm（距%.1fm）%s"
                % (
                    item.get("sequence", "?"),
                    forward,
                    left,
                    math.hypot(forward, left),
                    (
                        "，已到达"
                        if item.get("reached") is True
                        else "，历史目标"
                    ),
                )
            )
        if point_rows:
            lines.append(
                "历史点（相对机器人当前朝向，前+、左+）："
                + "；".join(point_rows)
                + "。"
            )
    elif context_points:
        lines.append(
            "历史序列：%s。"
            % "、".join(
                "#%s" % item.get("sequence", "?")
                for item in context_points
            )
        )
    lines.append(
        "这里的选点历史不代表实际轨迹，不是当前占据图，也不证明目标均已"
        "实际到达。用户任务允许自由探索时，可用它识别尚未覆盖的方向并"
        "优先选择通向新区域的安全候选；前往新区域时仍可沿已有路线继续"
        "前进，不能为了避开历史点而偏离用户指令或拒绝唯一安全通道。"
        "任务要求返回时可利用轨迹保持空间连续性。历史记忆不能覆盖"
        "融合局部 BEV、HSGM 或当前雷达与相机的安全判断。\n"
        "Agent 选点阶段会再次读取最近已到达目标：只要仍有不重叠的"
        "安全候选，系统就会从候选集合中删除与已到达目标重合的点；"
        "如果全部候选都重叠，VLM 应优先旋转视角或选择距离已访问区域"
        "最远的安全方向，不得在原路两个位置之间反复往返。\n"
    )
    return "\n".join(lines)


def annotate_bev_for_vlm(image):
    annotated = image.copy()
    height, width = annotated.shape[:2]
    overlay = annotated.copy()
    for fraction in (0.25, 0.5, 0.75):
        u = min(width - 1, int(round(fraction * (width - 1))))
        v = min(height - 1, int(round(fraction * (height - 1))))
        cv2.line(
            overlay,
            (u, 0),
            (u, height - 1),
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            overlay,
            (0, v),
            (width - 1, v),
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
    return cv2.addWeighted(annotated, 0.82, overlay, 0.18, 0.0)


def bev_road_support(image, bev_x, bev_y, radius=4):
    height, width = image.shape[:2]
    u = int(round(min(1.0, max(0.0, bev_x)) * (width - 1)))
    v = int(round(min(1.0, max(0.0, bev_y)) * (height - 1)))
    y0 = max(0, v - radius)
    y1 = min(height, v + radius + 1)
    x0 = max(0, u - radius)
    x1 = min(width, u + radius + 1)
    patch = image[y0:y1, x0:x1].astype(np.float32)
    road_color = np.array([120.0, 170.0, 105.0], dtype=np.float32)
    distance = np.linalg.norm(patch - road_color, axis=2)
    fraction = float(np.count_nonzero(distance < 70.0)) / float(
        distance.size
    )
    return fraction, (u, v)


def build_bev_candidates(image, range_m, max_candidates=12):
    height, width = image.shape[:2]
    if height < 16 or width < 16 or range_m <= 0.1:
        return []
    pixels_per_m = float(width) / float(range_m)
    road_color = np.array([120.0, 170.0, 105.0], dtype=np.float32)
    distance = np.linalg.norm(
        image.astype(np.float32) - road_color,
        axis=2,
    )
    road = (distance < 70.0).astype(np.uint8) * 255
    road = cv2.morphologyEx(
        road,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8),
    )
    road = cv2.morphologyEx(
        road,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(road, 8)
    if count > 1:
        center = width // 2
        radius = max(4, int(round(0.6 * pixels_per_m)))
        yy, xx = np.ogrid[:height, :width]
        ring = (
            (xx - center) ** 2 + (yy - center) ** 2
            <= radius ** 2
        ) & (
            (xx - center) ** 2 + (yy - center) ** 2
            >= max(1, radius - 4) ** 2
        )
        label_values = labels[ring & (labels > 0)]
        if label_values.size:
            keep = int(np.bincount(label_values).argmax())
        else:
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        road = (labels == keep).astype(np.uint8) * 255
    clearance = cv2.distanceTransform(road, cv2.DIST_L2, 5)
    center = width / 2.0
    sector_best = {}
    min_clearance_px = max(3.0, 0.22 * pixels_per_m)
    road_y, road_x = np.nonzero(
        (road > 0) & (clearance >= min_clearance_px)
    )
    for v, u in zip(road_y, road_x):
        clear_m = float(clearance[v, u]) / pixels_per_m
        forward = (center - float(v)) / pixels_per_m
        left = (center - float(u)) / pixels_per_m
        radius_m = math.hypot(forward, left)
        if radius_m < 1.4 or radius_m > 4.2:
            continue
        angle = math.atan2(left, forward)
        sector = int(
            math.floor((angle + math.pi) / (2.0 * math.pi) * 12)
        ) % 12
        score = clear_m - 0.12 * abs(radius_m - 2.8)
        current = sector_best.get(sector)
        if current is None or score > current["score"]:
            sector_best[sector] = {
                "score": score,
                "u": int(u),
                "v": int(v),
                "bev_x": float(u) / float(width - 1),
                "bev_y": float(v) / float(height - 1),
                "forward_m": round(forward, 3),
                "left_m": round(left, 3),
                "radius_m": round(radius_m, 3),
                "clearance_m": round(clear_m, 3),
                "sector": sector,
            }
    candidates = sorted(
        sector_best.values(),
        key=lambda item: item["sector"],
    )[:max_candidates]
    result = []
    for index, candidate in enumerate(candidates, start=1):
        candidate = dict(candidate)
        candidate["id"] = index
        candidate.pop("score", None)
        candidate.pop("sector", None)
        result.append(candidate)
    return result


def annotate_bev_candidates(image, candidates):
    annotated = image.copy()
    for candidate in candidates:
        u = int(candidate["u"])
        v = int(candidate["v"])
        cv2.circle(annotated, (u, v), 11, (18, 18, 18), -1, cv2.LINE_AA)
        cv2.circle(annotated, (u, v), 11, (255, 255, 0), 2, cv2.LINE_AA)
        text = str(candidate["id"])
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)[0]
        cv2.putText(
            annotated,
            text,
            (u - size[0] // 2, v + size[1] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


class VlmPixelShadow(Node):
    def __init__(self, args):
        super().__init__("vlm_pixel_shadow")
        self.args = args
        self.lock = threading.Lock()
        self.detection_poller = (
            ObjectDetectionPoller(
                args.detections_url,
                interval=args.detection_poll_interval,
                stale_after=args.detection_stale_after,
            )
            if args.detections_url
            else None
        )
        self.semantic_objects = []
        self.semantic_objects_updated_at = 0.0
        self.semantic_projection_busy = False
        self.last_semantic_projection_at = 0.0
        self.last_hsgm_render_at = 0.0
        self.latest_image = None
        self.latest_image_header = None
        self.latest_panorama_image = None
        self.latest_panorama_header = None
        self.latest_panorama_compressed = None
        self.latest_panorama_compressed_header = None
        self.latest_panorama_candidates = []
        self.panorama_candidate_source = ""
        self.panorama_candidate_revision = None
        self.selected_panorama_target = None
        self.detected_target = None
        # A VLM box is valid visual evidence even when its floor contact
        # cannot be projected into the LiDAR map.  Keep the two states
        # separate so a mapping failure never erases the visible box.
        self.panorama_detected_box = None
        self.detected_target_revision = 0
        self.last_observation_selection = {}
        # Session-only spatial memory of goals that were approved and sent to
        # SCAN.  It never changes the current-frame fused/HSGM maps.
        self.spatial_memory = []
        self.odometry_trajectory = []
        self.last_candidate_history_filter = {}
        self.latest_fused_local_bev_image = None
        self.latest_fused_local_bev_header = None
        self.latest_fused_local_bev_meta = None
        self.latest_fused_ground_height_m = None
        self.last_ready_fused_image = None
        self.last_ready_fused_monotonic = 0.0
        self.fused_local_bev_revision = None
        self.fused_local_bev_last_published_revision = None
        self.fused_local_bev_last_selected_key = None
        self.latest_fused_global_candidates = []
        self.previous_fused_candidates = []
        fused_required_clearance = float(
            getattr(
                args,
                "fused_candidate_clearance_m",
                0.18,
            )
        )
        self.fused_candidate_stabilizer = FusedCandidateStabilizer(
            hold_seconds=getattr(
                args,
                "fused_candidate_hold_seconds",
                3.0,
            ),
            min_range_m=getattr(
                args,
                "panorama_candidate_min_range_m",
                0.35,
            ),
            max_range_m=getattr(
                args,
                "fused_candidate_max_range_m",
                min(
                    getattr(
                        args,
                        "panorama_candidate_max_range_m",
                        2.95,
                    ),
                    2.95,
                ),
            ),
            min_spacing_m=getattr(
                args,
                "panorama_candidate_min_spacing_m",
                0.60,
            ),
            max_candidates=getattr(
                args,
                "fused_candidate_max_count",
                12,
            ),
            retained_clearance_m=max(
                0.0,
                min(
                    fused_required_clearance,
                    max(
                        0.18,
                        fused_required_clearance - 0.04,
                    ),
                ),
            ),
        )
        self.fused_branch_stabilizer = FusedBranchStabilizer(
            confirm_frames=1,
            release_frames=4,
        )
        self.fusion_cache_lock = threading.Lock()
        self.current_panorama_decode_cache = None
        self.current_panorama_evidence_cache = None
        self.panorama_overlay_last_frame_stamp_ns = None
        self.panorama_overlay_last_candidate_revision = None
        self.panorama_overlay_last_selected_key = None
        self.panorama_overlay_last_target_revision = None
        self.panorama_overlay_stop_event = threading.Event()
        self.panorama_overlay_wake_event = threading.Event()
        self.panorama_overlay_thread = None
        self.panorama_overlay_last_warning_at = 0.0
        self.latest_bev_image = None
        self.latest_bev_header = None
        self.latest_global_bev_image = None
        self.latest_global_bev_header = None
        self.latest_global_bev_meta = None
        self.synced_global_bev_image = None
        self.synced_global_bev_header = None
        self.synced_global_bev_meta = None
        self.latest_hsgm_image = None
        self.latest_hsgm_header = None
        self.latest_hsgm_meta = None
        self.latest_hsgm_candidates = []
        self.latest_geometric_global_bev_image = None
        self.latest_geometric_global_bev_header = None
        self.latest_geometric_global_bev_meta = None
        self.latest_geometric_global_bev_candidates = []
        self.global_semantic_objects = []
        self.hsgm_display_target = None
        self.hsgm_render_lock = threading.Lock()
        self.latest_camera_info = None
        self.latest_cloud = None
        self.latest_cloud_header = None
        self.latest_odom = None
        self.latest_imu_yaw = None
        self.last_imu_yaw_monotonic = 0.0
        self.motion_samples = deque(maxlen=40)
        self.motion_ready = False
        self.is_moving = False
        self.stable_since = 0.0
        self.last_odom_monotonic = 0.0
        self.busy = False
        self.task_generation = 0
        self.last_query_at = 0.0
        self.selection_requested = False
        self.locked_result = None
        self.goal_published = False
        self.pending_rotation = None
        self.pending_backup = None
        self.rotation_active = False
        self.rotation_start_yaw = 0.0
        self.rotation_requested_rad = 0.0
        self.rotation_target_yaw = None
        self.rotation_started_at = 0.0
        self.rotation_deadline = 0.0
        self.rotation_resume_at = 0.0
        self.backup_active = False
        self.backup_start_x = 0.0
        self.backup_start_y = 0.0
        self.backup_start_yaw = 0.0
        self.backup_target_distance = 0.0
        self.backup_travel = 0.0
        self.backup_deadline = 0.0
        self.bev_global_route_queue = deque()
        self.bev_global_route_total = 0
        self.bev_global_route_index = 0
        self.auto_active = False
        self.auto_phase = "idle"
        self.auto_stop_requested = False
        self.auto_action_started_at = 0.0
        self.auto_action = "none"
        self.auto_cycle = 0
        self.auto_message = ""
        self.auto_last_publish = 0.0
        self.navigation_instruction = ""
        self.mission_start_pose = None
        self.mission_completed = False
        self.instruction_tasks = []
        self.instruction_tasks_instruction = ""
        self.instruction_decomposition_required = None
        self.instruction_decomposition_reason = ""
        self.instruction_decomposition_instruction = ""
        self.decomposition_busy = False
        self.subtask_index = -1
        self.subtask_start_pose = None
        self.subtask_verification_busy = False
        self.last_subtask_result = ""
        self.last_subtask_front_clearance = None
        self.selection_mode = "agent"
        self.bev_display_target = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.panorama_calibration = None
        self.panorama_calibration_error = ""
        panorama_calibration_file = str(
            getattr(self.args, "panorama_calibration_file", "")
            or ""
        ).strip()
        if panorama_calibration_file:
            try:
                self.panorama_calibration = (
                    load_panorama_calibration(
                        panorama_calibration_file
                    )
                )
            except Exception as exc:
                self.panorama_calibration_error = str(exc)
                self.get_logger().warning(
                    "Panorama calibration unavailable; using "
                    "height/horizon fallback: %s" % exc
                )

        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        camera_info_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        status_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        panorama_compressed_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(
            Image, args.image_topic, self.image_callback, image_qos
        )
        self.create_subscription(
            CompressedImage,
            args.panorama_compressed_topic,
            self.panorama_compressed_callback,
            panorama_compressed_qos,
        )
        self.create_subscription(
            Image,
            args.bev_image_topic,
            self.bev_image_callback,
            image_qos,
        )
        self.create_subscription(
            Image,
            args.global_bev_image_topic,
            self.global_bev_image_callback,
            image_qos,
        )
        self.create_subscription(
            String,
            args.global_bev_meta_topic,
            self.global_bev_meta_callback,
            10,
        )
        self.create_subscription(
            CameraInfo,
            args.camera_info_topic,
            self.camera_info_callback,
            camera_info_qos,
        )
        self.create_subscription(
            PointCloud2,
            args.ground_cloud_topic,
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry,
            args.odom_topic,
            self.odom_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Float32,
            args.imu_yaw_topic,
            self.imu_yaw_callback,
            qos_profile_sensor_data,
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, args.marker_topic, marker_qos
        )
        self.image_pub = self.create_publisher(
            Image, args.image_output_topic, image_qos
        )
        self.panorama_candidate_overlay_pub = self.create_publisher(
            Image,
            args.panorama_candidate_overlay_topic,
            image_qos,
        )
        self.fused_local_bev_pub = self.create_publisher(
            Image,
            args.fused_local_bev_topic,
            image_qos,
        )
        self.semantic_objects_pub = self.create_publisher(
            String,
            args.semantic_objects_topic,
            status_qos,
        )
        self.hsgm_image_pub = self.create_publisher(
            Image,
            args.hsgm_image_topic,
            image_qos,
        )
        self.hsgm_meta_pub = self.create_publisher(
            String,
            args.hsgm_meta_topic,
            status_qos,
        )
        self.hsgm_geometry_image_pub = self.create_publisher(
            Image,
            args.hsgm_geometry_image_topic,
            image_qos,
        )
        self.hsgm_geometry_meta_pub = self.create_publisher(
            String,
            args.hsgm_geometry_meta_topic,
            status_qos,
        )
        self.status_pub = self.create_publisher(
            String, args.status_topic, status_qos
        )
        self.auto_status_pub = self.create_publisher(
            String, "/vlm_pixel_shadow/auto_status", status_qos
        )
        self.vlm_reasoning_pub = self.create_publisher(
            String,
            "/vlm_pixel_shadow/vlm_reasoning",
            status_qos,
        )
        self.instruction_tasks_pub = self.create_publisher(
            String, "/vlm_pixel_shadow/instruction_tasks", status_qos
        )
        self.cmd_vel_pub = self.create_publisher(
            Twist, args.cmd_vel_topic, 10
        )
        self.execution_pause_pub = self.create_publisher(
            Bool, "/planning/go2_execution_pause", 10
        )
        self.goal_pub = None
        self.approval_sub = None
        if args.drive:
            self.goal_pub = self.create_publisher(
                PoseStamped, args.goal_topic, 10
            )
            self.approval_sub = self.create_subscription(
                String,
                args.approval_topic,
                self.approval_callback,
                10,
            )
        self.task_cancel_sub = self.create_subscription(
            Bool,
            "/planning/task_cancel",
            self.task_cancel_callback,
            10,
        )
        self.create_timer(0.5, self.maybe_query)
        self.create_timer(0.1, self.rotation_tick)
        self.create_timer(0.05, self.backup_tick)
        self.create_timer(0.2, self.auto_tick)
        self.panorama_overlay_thread = threading.Thread(
            target=self.panorama_overlay_worker,
            name="panorama-candidate-overlay",
            daemon=True,
        )
        self.panorama_overlay_thread.start()
        self.get_logger().info(
            "VLM pixel shadow ready; one-shot drive=%s"
            % args.drive
        )
        if not args.auto_select:
            self.publish_selection_waiting()
        if self.detection_poller is not None:
            self.get_logger().info(
                "Object detections: %s (stale %.1fs)"
                % (args.detections_url, args.detection_stale_after)
            )

    def publish_selection_waiting(self):
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "goal_publishing": False,
                        "selection_waiting": True,
                        "approval_required": False,
                        "message": "等待点击 VLM 选点 / 重选按钮",
                    },
                    ensure_ascii=False,
                )
            )
        )

    def publish_vlm_reasoning(
        self,
        diagnostics,
        decision,
        *,
        selection_mode,
        attempt,
        elapsed_ms,
    ):
        """Publish the model's exported reasoning and final JSON decision."""
        diagnostics = dict(diagnostics or {})
        reasoning = str(
            diagnostics.get("reasoning_content", "")
            or ""
        ).strip()
        content = str(
            diagnostics.get("content", "")
            or ""
        ).strip()
        with self.lock:
            cycle = int(getattr(self, "auto_cycle", 0))
            phase = str(getattr(self, "auto_phase", ""))
            instruction = str(
                getattr(
                    self,
                    "navigation_instruction",
                    "",
                )
            )
        payload = {
            "ok": True,
            "unix_time": round(time.time(), 6),
            "auto_cycle": cycle,
            "auto_phase": phase,
            "selection_mode": str(selection_mode),
            "attempt": int(attempt),
            "elapsed_ms": round(float(elapsed_ms), 1),
            "finish_reason": str(
                diagnostics.get("finish_reason", "")
            ),
            "navigation_instruction": instruction[:240],
            "reasoning": reasoning,
            "reasoning_chars": len(reasoning),
            "final_content": content,
            "decision": decision,
        }
        publisher = getattr(self, "vlm_reasoning_pub", None)
        if publisher is not None:
            publisher.publish(
                String(
                    data=json.dumps(payload, ensure_ascii=False)
                )
            )
        self.get_logger().info(
            "VLM reasoning [cycle=%d mode=%s attempt=%d]\n%s"
            % (
                cycle,
                selection_mode,
                int(attempt),
                reasoning or "(模型未返回 reasoning_content)",
            )
        )
        self.get_logger().info(
            "VLM decision [cycle=%d mode=%s attempt=%d]: %s"
            % (
                cycle,
                selection_mode,
                int(attempt),
                json.dumps(decision, ensure_ascii=False),
            )
        )
        return payload

    def destroy_node(self):
        if self.detection_poller is not None:
            self.detection_poller.stop()
            self.detection_poller = None
        self.panorama_overlay_stop_event.set()
        self.panorama_overlay_wake_event.set()
        if (
            self.panorama_overlay_thread is not None
            and self.panorama_overlay_thread.is_alive()
        ):
            self.panorama_overlay_thread.join(timeout=2.0)
            self.panorama_overlay_thread = None
        return super().destroy_node()

    def add_object_detections(self, image):
        if self.detection_poller is None:
            return image
        detections = self.detection_poller.snapshot()
        if detections:
            draw_object_detections(image, detections)
        return image

    def semantic_prompt_block(self, semantic_objects):
        if not semantic_objects:
            return (
                "\n当前没有超过置信度阈值的 BEV 语义实例；仍需以道路"
                "结构、障碍和前方相机画面为准。\n"
            )
        lines = [
            "- %s: confidence %.2f, BEV normalized (%.3f, %.3f), "
            "forward %.2f m, left %.2f m"
            % (
                item["label"],
                item["confidence"],
                item["bev_x"],
                item["bev_y"],
                item["forward_m"],
                item["left_m"],
            )
            for item in semantic_objects
        ]
        return (
            "\n高置信度 BEV 语义实例（对应图中彩色编号圆点和文字）：\n%s\n"
            "这些标签是检测实例的类别与估计位置，可用于理解门、桌椅、"
            "垃圾桶、人员等对象；它们不是候选道路点。选路或判断任务"
            "完成时应避开物体占据区域，并结合前方相机确认实例细节。\n"
            % "\n".join(lines)
        )

    def hsgm_semantic_prompt_block(self, semantic_objects):
        if not semantic_objects:
            return (
                "\n当前 Semantic-Geometric Global BEV 中没有"
                "高置信度语义物体。"
                "请依据浅灰色可通行区域、黑色障碍和未知区域规划。\n"
            )
        lines = []
        for index, item in enumerate(semantic_objects, start=1):
            object_id = int(item.get("global_id", index))
            position = item.get("world_xyz") or []
            world_text = (
                "world=(%.2f, %.2f)"
                % (float(position[0]), float(position[1]))
                if len(position) >= 2
                else "world=unknown"
            )
            forward = item.get("forward_m")
            left = item.get("left_m")
            relative_text = (
                "robot-relative forward=%.2f m, left=%.2f m"
                % (float(forward), float(left))
                if forward is not None and left is not None
                else "robot-relative unavailable"
            )
            lines.append(
                "- S%d %s: confidence %.2f, %s, %s"
                % (
                    object_id,
                    item.get("label", "object"),
                    float(item.get("confidence", 0.0)),
                    world_text,
                    relative_text,
                )
            )
        return (
            "\nSemantic-Geometric Global BEV 语义物体"
            "（对应图中彩色菱形 S 编号）：\n%s\n"
            "这些是已经跨帧累积的物体类别与全局估计位置。选择候选航点时"
            "应避开这些语义物体及其附近区域，但不要把语义标签误认为"
            "候选航点。\n" % "\n".join(lines)
        )

    def snapshot_vlm_bev(self):
        with self.lock:
            local_image = (
                None
                if self.latest_bev_image is None
                else self.latest_bev_image.copy()
            )
            local_header = self.latest_bev_header
            local_semantic_objects = [
                dict(item)
                for item in self.semantic_objects
                if time.monotonic() - self.semantic_objects_updated_at
                <= self.args.semantic_object_hold_after
            ]
            global_image = (
                None
                if self.latest_global_bev_image is None
                else self.latest_global_bev_image.copy()
            )
            global_header = self.latest_global_bev_header
            global_meta = (
                None
                if self.latest_global_bev_meta is None
                else dict(self.latest_global_bev_meta)
            )
            global_semantic_objects = [
                dict(item) for item in self.global_semantic_objects
            ]
            geometric_image = (
                None
                if self.latest_geometric_global_bev_image is None
                else self.latest_geometric_global_bev_image.copy()
            )
            geometric_header = self.latest_geometric_global_bev_header
            geometric_meta = (
                None
                if self.latest_geometric_global_bev_meta is None
                else dict(self.latest_geometric_global_bev_meta)
            )
            geometric_candidates = [
                dict(item)
                for item in self.latest_geometric_global_bev_candidates
            ]
            if (
                global_image is not None
                and global_header is not None
                and global_meta is not None
                and "stamp" in global_meta
            ):
                image_stamp = (
                    float(global_header.stamp.sec)
                    + float(global_header.stamp.nanosec) * 1e-9
                )
                if (
                    abs(
                        image_stamp
                        - float(global_meta["stamp"])
                    )
                    > 0.25
                ):
                    global_image = None
                    global_meta = None
            if (
                self.latest_hsgm_image is not None
                and self.latest_hsgm_meta is not None
                and self.latest_hsgm_header is not None
            ):
                meta = dict(self.latest_hsgm_meta)
                return {
                    "image": self.latest_hsgm_image.copy(),
                    "header": self.latest_hsgm_header,
                    "meta": meta,
                    "candidates": [
                        dict(item) for item in self.latest_hsgm_candidates
                    ],
                    "semantic_objects": [
                        dict(item)
                        for item in meta.get("semantic_objects", [])
                    ],
                    "using_hsgm": True,
                    "local_image": local_image,
                    "local_header": local_header,
                    "local_semantic_objects": local_semantic_objects,
                    "global_image": global_image,
                    "global_header": global_header,
                    "global_meta": global_meta,
                    "global_semantic_objects": (
                        global_semantic_objects
                    ),
                    "geometric_image": geometric_image,
                    "geometric_header": geometric_header,
                    "geometric_meta": geometric_meta,
                    "geometric_candidates": geometric_candidates,
                }
            return {
                "image": local_image,
                "header": local_header,
                "meta": None,
                "candidates": [],
                "semantic_objects": local_semantic_objects,
                "using_hsgm": False,
                "local_image": local_image,
                "local_header": local_header,
                "local_semantic_objects": local_semantic_objects,
                "global_image": global_image,
                "global_header": global_header,
                "global_meta": global_meta,
                "global_semantic_objects": global_semantic_objects,
                "geometric_image": geometric_image,
                "geometric_header": geometric_header,
                "geometric_meta": geometric_meta,
                "geometric_candidates": geometric_candidates,
            }

    def append_autonomous_global_bev_observations(
        self,
        query_images,
        bev_snapshot,
        reference_stamp,
        *,
        hsgm_candidates=None,
        panorama_candidates=None,
        robot_pose=None,
    ):
        """Attach synchronized geometric and semantic-geometric global BEVs.

        Autonomous navigation uses both global views from the same raw
        occupancy image and pose.  The geometric view has no semantic class
        labels and receives the current P candidates that are also projected
        onto the panorama.  The semantic-geometric view adds accumulated
        object labels and independently planned H candidates.
        """
        if not isinstance(bev_snapshot, dict):
            raise RuntimeError("global BEV observations are unavailable")
        semantic_objects = [
            dict(item)
            for item in (bev_snapshot.get("semantic_objects") or [])
            if isinstance(item, dict)
        ]
        semantic_candidates = [
            dict(item)
            for item in (
                hsgm_candidates
                if hsgm_candidates is not None
                else bev_snapshot.get("candidates") or []
            )
            if isinstance(item, dict)
        ]
        raw_image = bev_snapshot.get("global_image")
        raw_meta = bev_snapshot.get("global_meta")
        raw_header = bev_snapshot.get("global_header")
        output_size = int(
            getattr(self.args, "hsgm_output_size", 320)
        )
        target_width = int(
            getattr(self.args, "hsgm_vlm_image_width", 512)
        )
        with self.lock:
            odom = getattr(self, "latest_odom", None)
            trajectory = [
                dict(item)
                for item in getattr(
                    self,
                    "odometry_trajectory",
                    [],
                )
            ]

        rendered_from_current = (
            raw_image is not None
            and raw_header is not None
            and isinstance(raw_meta, dict)
            and all(
                key in raw_meta
                for key in (
                    "center_x",
                    "center_y",
                    "view_range_m",
                )
            )
        )
        geometric_masks = None
        if rendered_from_current:
            render_meta = dict(raw_meta)
            if robot_pose is not None and len(robot_pose) >= 3:
                render_meta["robot_x"] = float(robot_pose[0])
                render_meta["robot_y"] = float(robot_pose[1])
                render_meta["robot_yaw"] = float(robot_pose[2])
            if odom is not None:
                render_meta["robot_z"] = float(
                    odom.pose.pose.position.z
                )
            semantic_image, semantic_meta, _ = render_hsgm_bev(
                raw_image,
                render_meta,
                semantic_objects,
                output_size=output_size,
                candidates=semantic_candidates,
                build_candidates=False,
                include_semantics=True,
                trajectory=trajectory,
            )
            if (
                panorama_candidates is None
                and bev_snapshot.get("geometric_candidates")
            ):
                geometric_candidates = [
                    dict(item)
                    for item in bev_snapshot[
                        "geometric_candidates"
                    ]
                    if isinstance(item, dict)
                ]
            else:
                geometric_candidates = fused_candidates_to_world(
                    panorama_candidates or [],
                    robot_pose,
                )
            geometry_image, geometric_meta, geometric_masks = render_hsgm_bev(
                raw_image,
                render_meta,
                [],
                output_size=output_size,
                candidates=geometric_candidates,
                build_candidates=False,
                include_semantics=False,
                title_text="GEOMETRIC GLOBAL BEV",
                trajectory=trajectory,
            )
            if isinstance(semantic_meta, dict):
                semantic_candidates = [
                    dict(item)
                    for item in (
                        semantic_meta.get("candidates") or []
                    )
                    if isinstance(item, dict)
                ]
            if isinstance(geometric_meta, dict):
                geometric_candidates = [
                    dict(item)
                    for item in (
                        geometric_meta.get("candidates") or []
                    )
                    if isinstance(item, dict)
                ]
            observation_header = raw_header
        else:
            semantic_image = bev_snapshot.get("image")
            semantic_meta = bev_snapshot.get("meta")
            observation_header = bev_snapshot.get("header")
            geometry_image = bev_snapshot.get("geometric_image")
            geometric_meta = bev_snapshot.get("geometric_meta")
            geometric_masks = bev_snapshot.get("geometric_masks")
            if panorama_candidates is None:
                geometric_candidates = [
                    dict(item)
                    for item in (
                        bev_snapshot.get(
                            "geometric_candidates",
                        )
                        or []
                    )
                    if isinstance(item, dict)
                ]
            else:
                geometric_candidates = fused_candidates_to_world(
                    panorama_candidates,
                    robot_pose,
                )

        if (
            semantic_image is None
            or geometry_image is None
            or observation_header is None
            or not isinstance(semantic_meta, dict)
            or not isinstance(geometric_meta, dict)
        ):
            raise RuntimeError(
                "autonomous navigation requires fresh Geometric Global "
                "BEV, Semantic-Geometric Global BEV, and panorama inputs"
            )

        max_age_s = float(
            getattr(
                self.args,
                "fused_global_map_max_age",
                3.0,
            )
        )
        age_s = max(
            0.0,
            (
                stamp_ns(reference_stamp)
                - stamp_ns(observation_header.stamp)
            )
            / 1e9,
        )
        if age_s > max_age_s:
            raise RuntimeError(
                "global BEV observations are stale by %.2f s"
                % age_s
            )

        def with_canvas(candidates, meta):
            result = []
            for candidate in candidates:
                item = dict(candidate)
                if (
                    item.get("canvas_u") is None
                    or item.get("canvas_v") is None
                ):
                    try:
                        pixel = world_to_hsgm_pixel(
                            float(item["world_x"]),
                            float(item["world_y"]),
                            meta,
                        )
                    except (KeyError, TypeError, ValueError):
                        pixel = None
                    if pixel is not None:
                        item["canvas_u"] = int(round(pixel[0]))
                        item["canvas_v"] = int(round(pixel[1]))
                result.append(item)
            return result

        semantic_candidates = with_canvas(
            semantic_candidates,
            semantic_meta,
        )
        geometric_candidates = with_canvas(
            geometric_candidates,
            geometric_meta,
        )
        semantic_vlm = annotate_hsgm_candidate_prefixes(
            semantic_image,
            semantic_candidates,
            prefix="H",
        )
        geometry_vlm = annotate_hsgm_candidate_prefixes(
            geometry_image,
            geometric_candidates,
            prefix="P",
        )

        geometry_number = len(query_images) + 1
        semantic_number = geometry_number + 1
        query_images.append(
            {
                "label": (
                    "IMAGE %d GEOMETRIC GLOBAL BEV timestamp=%s "
                    "age=%.2fs; world-aligned cumulative geometry only; "
                    "NO semantic class labels; light gray=confirmed "
                    "traversable, black=obstacle, white hatch=unknown; "
                    "blue arrow+dot=current robot pose and heading; "
                    "colored history line=actual travel path; cyan P# "
                    "circles=current short-range fused candidates projected "
                    "into this global geometry and sharing the same IDs as "
                    "PANORAMA"
                )
                % (
                    geometry_number,
                    format_stamp(observation_header.stamp),
                    age_s,
                ),
                "jpeg": self._encode_vlm_image(
                    geometry_vlm,
                    target_width,
                ),
            }
        )
        query_images.append(
            {
                "label": (
                    "IMAGE %d SEMANTIC-GEOMETRIC GLOBAL BEV timestamp=%s; "
                    "same world coordinate system and underlying geometry "
                    "as GEOMETRIC GLOBAL BEV, plus accumulated semantic "
                    "objects; colored diamonds with S# and class text="
                    "object class and global position; cyan H# circles="
                    "independently selectable global candidates; blue "
                    "arrow+dot=current robot pose and heading"
                )
                % (
                    semantic_number,
                    format_stamp(observation_header.stamp),
                ),
                "jpeg": self._encode_vlm_image(
                    semantic_vlm,
                    target_width,
                ),
            }
        )
        geometry_ids = sorted(
            int(item["id"])
            for item in geometric_candidates
            if item.get("id") is not None
        )
        hsgm_ids = sorted(
            int(item["id"])
            for item in semantic_candidates
            if item.get("id") is not None
        )
        prompt_block = (
            "本轮三路核心环境观测：\n"
            "1) IMAGE %d GEOMETRIC GLOBAL BEV 是几何全局地图："
            "固定世界坐标、跨帧维护，只回答“哪里是可通行/障碍/未知、"
            "全局是否连通、机器人实际走过哪里”。它不含物体类别；"
            "浅灰可通行、黑障碍、白斜纹未知，蓝色箭头是机器人当前位置"
            "和朝向。青色 P# 是当前近距融合候选投影到全局几何后的位置，"
            "与全景中的 P# 共用编号。当前 P 编号=%s。你不必局限于 P#/"
            "H# 候选：可以在该图的可通行连通路面上直接标一个自由点，"
            '返回 route_source="geometric"、geometric_x 和 geometric_y。'
            "这两个值以方形地图边框为准，左上角是(0,0)、右下角是(1,1)，"
            "x 从左向右增大，y 从上向下增大；它不能是整张图片包含标题和"
            "图例后的坐标。正常路线优先考虑这种连续地图点，P#/H# 作为"
            "清晰可用的离散备选。\n"
            "2) IMAGE %d SEMANTIC-GEOMETRIC GLOBAL BEV 是几何-语义"
            "全局地图：与图%d使用同一世界坐标系和几何底图，并在其上"
            "保存 S# 物体类别与全局位置；青色 H# 是独立的全局候选，"
            "当前 H 编号=%s。它用于把指令中的门、椅子、设备等语义目标"
            "与全局位置联系起来，不能把 S# 标签当成道路点。\n"
            "3) IMAGE %d PANORAMA 是当前时刻360度全景：中心是正前方，"
            "25%%是左侧，75%%是右侧，左右边缘在后方相接。它表达当前"
            "真实外观和近处/侧后方盲区；P# 是当前融合候选映射到这张"
            "全景上的位置。全景与全局图冲突时，当前全景中明确可见且"
            "可由安全几何验证的遮挡应作为否决证据；历史全局图负责"
            "提供更宽范围的连通性与物体位置，不应被短时漏检直接擦除。\n"
            "三张图必须联合使用：先用全景确认当前真实方向和可见物体，"
            "再用几何全局图确认道路连通、障碍和可走空间，最后用"
            "几何-语义全局图核对目标类别、历史位置和全局路线。"
            "自由点要落在浅灰色、与机器人所在区域连通的道路内部，避开"
            "黑色障碍、白色斜纹未知区域、道路边缘和语义物体。程序会再次"
            "检查连通性、障碍净空和距离，不合法时会要求重选。"
            "P# 与 H# 是两套独立编号：选 P# 返回 "
            'route_source="panorama"，选 H# 返回 '
            'route_source="hsgm"。若三图证据不足、目标在当前盲区或'
            "没有可靠的地图内路面点，可以由你主动返回 rotate，让机械狗原地旋转"
            "后重新观测；自主导航会直接执行你选择的旋转动作。\n"
            % (
                geometry_number,
                (
                    ", ".join("P%d" % value for value in geometry_ids)
                    or "无"
                ),
                semantic_number,
                geometry_number,
                (
                    ", ".join("H%d" % value for value in hsgm_ids)
                    or "无"
                ),
                semantic_number + 1,
            )
        )
        return {
            "geometry_number": geometry_number,
            "semantic_number": semantic_number,
            "panorama_number": semantic_number + 1,
            "header": observation_header,
            "semantic_image": semantic_image,
            "geometric_image": geometry_image,
            "semantic_meta": semantic_meta,
            "geometric_meta": geometric_meta,
            "geometric_masks": geometric_masks,
            "semantic_objects": semantic_objects,
            "semantic_candidates": semantic_candidates,
            "geometric_candidates": geometric_candidates,
            "prompt_block": prompt_block,
        }

    def snapshot_vlm_panorama(self, reference_stamp):
        with self.lock:
            compressed = getattr(
                self,
                "latest_panorama_compressed",
                None,
            )
            if compressed is not None:
                compressed = bytes(compressed)
                header = self.latest_panorama_compressed_header
            else:
                header = self.latest_panorama_header
            image = (
                None
                if compressed is not None
                or self.latest_panorama_image is None
                else self.latest_panorama_image.copy()
            )
        if header is None:
            return None
        age_s = max(
            0.0,
            (stamp_ns(reference_stamp) - stamp_ns(header.stamp)) / 1e9,
        )
        if age_s > self.args.panorama_max_age:
            return None
        if compressed is not None:
            image = cv2.imdecode(
                np.frombuffer(compressed, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                return None
        if image is None:
            return None
        return {
            "image": image,
            "header": header,
            "age_s": age_s,
        }

    def clear_detected_target(self):
        with self.lock:
            had_target = (
                getattr(self, "detected_target", None) is not None
            )
            had_visual_box = (
                getattr(self, "panorama_detected_box", None)
                is not None
            )
            self.detected_target = None
            self.panorama_detected_box = None
            self.last_observation_selection = {}
            self.hsgm_display_target = None
            if had_target or had_visual_box:
                self.detected_target_revision = int(
                    getattr(self, "detected_target_revision", 0)
                ) + 1
        if had_target or had_visual_box:
            wake_event = getattr(
                self,
                "panorama_overlay_wake_event",
                None,
            )
            if wake_event is not None:
                wake_event.set()
        return had_target

    def remember_panorama_detection_box(
        self,
        detection,
        panorama_snapshot,
    ):
        """Persist the VLM's image-space box independently of 3-D mapping."""
        if not isinstance(detection, dict):
            return None
        panorama_stamp_ns = None
        if (
            isinstance(panorama_snapshot, dict)
            and panorama_snapshot.get("header") is not None
        ):
            panorama_stamp_ns = stamp_ns(
                panorama_snapshot["header"].stamp
            )
        box = {
            "label": str(detection.get("label", "target")),
            "confidence": float(
                detection.get("confidence", 0.0)
            ),
            "bbox_norm": [
                float(value)
                for value in detection.get("bbox_norm") or []
            ],
            "panorama_frame_stamp_ns": panorama_stamp_ns,
            "tracked": False,
        }
        with self.lock:
            self.panorama_detected_box = box
            self.detected_target_revision = int(
                getattr(self, "detected_target_revision", 0)
            ) + 1
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        return dict(box)

    def estimate_panorama_target_distance(
        self,
        detection,
        panorama_snapshot,
    ):
        """Estimate target range before deciding whether map projection is needed."""
        if (
            not isinstance(detection, dict)
            or not isinstance(panorama_snapshot, dict)
            or panorama_snapshot.get("image") is None
        ):
            return None
        bbox = detection.get("bbox_norm")
        image = panorama_snapshot["image"]
        estimate = None
        with self.lock:
            cloud = getattr(self, "latest_cloud", None)
            cloud_header = getattr(
                self,
                "latest_cloud_header",
                None,
            )
            odom = getattr(self, "latest_odom", None)
        if cloud is not None and cloud_header is not None:
            try:
                cloud_stamp = stamp_ns(cloud_header.stamp)
                panorama_stamp = stamp_ns(
                    panorama_snapshot["header"].stamp
                )
                maximum_age_ns = int(
                    max(
                        1.5,
                        float(
                            getattr(
                                self.args,
                                "panorama_max_age",
                                3.0,
                            )
                        ),
                    )
                    * 1e9
                )
                cloud_fresh = (
                    abs(cloud_stamp - panorama_stamp)
                    <= maximum_age_ns
                )
                points = pointcloud_xyz(cloud)
                if (
                    cloud_fresh
                    and points is not None
                    and points.shape[0] >= 2
                ):
                    frame = str(
                        getattr(cloud_header, "frame_id", "")
                        or "body"
                    ).lstrip("/")
                    coordinate_mode = str(
                        getattr(
                            self.args,
                            "fused_cloud_coordinate_frame",
                            "body",
                        )
                        or "body"
                    )
                    calibration = None
                    points_local = points
                    if frame == "body" and coordinate_mode != "world":
                        calibration = getattr(
                            self,
                            "panorama_calibration",
                            None,
                        )
                    elif (
                        coordinate_mode == "world"
                        or frame in ("world", "map")
                    ):
                        if odom is not None:
                            position = odom.pose.pose.position
                            points_local = world_xyz_to_robot_local(
                                points,
                                float(position.x),
                                float(position.y),
                                yaw_from_quaternion(
                                    odom.pose.pose.orientation
                                ),
                            )
                            if points_local.size:
                                points_local[:, 2] -= float(
                                    position.z
                                )
                            calibration = (
                                self.candidate_panorama_calibration()
                            )
                    else:
                        target_frame = str(
                            getattr(
                                self.args,
                                "distance_frame",
                                "base",
                            )
                            or "base"
                        ).lstrip("/")
                        if frame == target_frame:
                            calibration = (
                                self.candidate_panorama_calibration()
                            )
                    if calibration is not None:
                        estimate = (
                            estimate_panorama_bbox_lidar_range(
                                calibration,
                                bbox,
                                points_local,
                                image.shape[1],
                                image.shape[0],
                                min_range_m=0.25,
                                max_range_m=float(
                                    getattr(
                                        self.args,
                                        "panorama_target_max_range_m",
                                        15.0,
                                    )
                                ),
                            )
                        )
            except Exception as exc:
                self.get_logger().warning(
                    "Panorama target LiDAR depth estimate failed: %s"
                    % exc
                )

        vlm_estimate = detection.get("estimated_distance_m")
        try:
            vlm_estimate = float(vlm_estimate)
        except (TypeError, ValueError):
            vlm_estimate = None
        if vlm_estimate is not None:
            if not (
                math.isfinite(vlm_estimate)
                and 0.05 <= vlm_estimate <= 50.0
            ):
                vlm_estimate = None
        if estimate is not None:
            if vlm_estimate is not None:
                estimate["vlm_estimated_distance_m"] = round(
                    vlm_estimate,
                    3,
                )
        elif vlm_estimate is not None:
            estimate = {
                "distance_m": round(vlm_estimate, 3),
                "source": "vlm_estimated",
                "point_count": 0,
                "cluster_point_count": 0,
            }
        if estimate is not None:
            with self.lock:
                box = getattr(
                    self,
                    "panorama_detected_box",
                    None,
                )
                if isinstance(box, dict):
                    box = dict(box)
                    box.update(estimate)
                    self.panorama_detected_box = box
        return estimate

    def update_detected_target_from_decision(
        self,
        decision,
        panorama_snapshot,
        *,
        accept_near_target=False,
    ):
        """Persist one VLM panorama target and project its floor contact."""
        detection = parse_panorama_target_detection(
            decision,
            image_width=(
                None
                if panorama_snapshot is None
                else panorama_snapshot["image"].shape[1]
            ),
            image_height=(
                None
                if panorama_snapshot is None
                else panorama_snapshot["image"].shape[0]
            ),
        )
        if detection is None:
            with self.lock:
                existing = getattr(self, "detected_target", None)
                return (
                    None
                    if existing is None
                    else dict(existing)
                )
        min_confidence = float(
            getattr(
                self.args,
                "panorama_target_min_confidence",
                0.60,
            )
        )
        if detection["confidence"] < min_confidence:
            self.get_logger().warning(
                "Ignoring low-confidence panorama target %s: "
                "%.2f < %.2f"
                % (
                    detection["label"],
                    detection["confidence"],
                    min_confidence,
                )
            )
            with self.lock:
                existing = getattr(self, "detected_target", None)
                return (
                    None
                    if existing is None
                    else dict(existing)
                )
        # The image-space box is already useful evidence.  Persist it before
        # attempting calibration/floor projection so a failed 3-D mapping can
        # no longer remove the box the user asked VLM to display.
        self.remember_panorama_detection_box(
            detection,
            panorama_snapshot,
        )
        distance_estimate = self.estimate_panorama_target_distance(
            detection,
            panorama_snapshot,
        )
        near_distance_m = float(
            getattr(
                self.args,
                "panorama_target_near_distance_m",
                2.0,
            )
        )
        if (
            accept_near_target
            and distance_estimate is not None
            and float(distance_estimate["distance_m"])
            <= near_distance_m
        ):
            distance_m = float(distance_estimate["distance_m"])
            distance_source = str(
                distance_estimate.get(
                    "source",
                    "unknown",
                )
            )
            with self.lock:
                box = dict(
                    getattr(
                        self,
                        "panorama_detected_box",
                        {},
                    )
                    or {}
                )
                box.update(
                    {
                        "estimated_distance_m": round(
                            distance_m,
                            3,
                        ),
                        "distance_source": distance_source,
                        "distance_band": "near",
                        "near_target": True,
                        "tracked": False,
                        "world_xyz": [],
                    }
                )
                self.panorama_detected_box = box
                near_target = dict(box)
            self.get_logger().info(
                "Panorama target is already near: %s distance=%.2fm "
                "source=%s; skipping LiDAR-map projection"
                % (
                    detection["label"],
                    distance_m,
                    distance_source,
                )
            )
            return near_target
        if panorama_snapshot is None:
            return None
        calibration = self.candidate_panorama_calibration()
        if calibration is None:
            self.get_logger().warning(
                "Panorama target %s cannot be mapped to the LiDAR map: "
                "shared panorama calibration is unavailable"
                % detection["label"]
            )
            return None
        ground_height = getattr(
            self,
            "latest_fused_ground_height_m",
            None,
        )
        if ground_height is None:
            ground_height = -abs(
                float(
                    getattr(
                        self.args,
                        "panorama_camera_height_m",
                        0.45,
                    )
                )
            )
        try:
            local_point = None
            projection_model = "calibrated_equirectangular_floor"
            if distance_estimate is not None:
                local_point = panorama_bbox_to_local_at_range(
                    calibration,
                    detection["bbox_norm"],
                    float(distance_estimate["distance_m"]),
                    ground_height,
                )
                if local_point is not None:
                    projection_model = "calibrated_range_bearing"
            if local_point is None:
                local_point = panorama_bbox_to_local_ground(
                    calibration,
                    detection["bbox_norm"],
                    ground_height,
                    min_range_m=0.25,
                    max_range_m=float(
                        getattr(
                            self.args,
                            "panorama_target_max_range_m",
                            15.0,
                        )
                    ),
                )
            if local_point is None:
                raise RuntimeError(
                    "box-bottom ray does not meet the floor inside "
                    "the allowed range"
                )
            panorama_stamp_ns = stamp_ns(
                panorama_snapshot["header"].stamp
            )
            world_point, debug = self.panorama_target_to_world(
                float(local_point[0]),
                float(local_point[1]),
                panorama_stamp_ns,
                max_distance_m=float(
                    getattr(
                        self.args,
                        "panorama_target_max_range_m",
                        15.0,
                    )
                ),
            )
        except Exception as exc:
            self.get_logger().warning(
                "Panorama target %s was boxed but could not be projected "
                "onto the LiDAR map: %s"
                % (detection["label"], exc)
            )
            return None

        world_point = np.asarray(world_point, dtype=np.float64)
        if distance_estimate is None:
            distance_estimate = {
                "distance_m": round(
                    float(debug["target_distance_m"]),
                    3,
                ),
                "source": "floor_ray_fallback",
                "point_count": 0,
                "cluster_point_count": 0,
            }
        detection_range = float(
            distance_estimate["distance_m"]
        )
        near_distance_m = float(
            getattr(
                self.args,
                "panorama_target_near_distance_m",
                2.0,
            )
        )
        distance_band = (
            "near"
            if detection_range <= near_distance_m
            else "far"
        )
        detection_stamp = int(panorama_stamp_ns)
        now = time.time()
        with self.lock:
            previous = (
                None
                if getattr(self, "detected_target", None) is None
                else dict(self.detected_target)
            )
            observations = 1
            smoothed_world = world_point.copy()
            if previous is not None:
                same_label = (
                    str(previous.get("label", "")).strip().casefold()
                    == detection["label"].strip().casefold()
                )
                previous_world = np.asarray(
                    previous.get("world_xyz") or [],
                    dtype=np.float64,
                )
                if (
                    same_label
                    and previous_world.shape == (3,)
                    and np.isfinite(previous_world).all()
                    and float(
                        np.linalg.norm(
                            previous_world[:2] - world_point[:2]
                        )
                    )
                    <= 3.0
                ):
                    observations = int(
                        previous.get("observations", 1)
                    ) + 1
                    smoothed_world = (
                        0.65 * previous_world + 0.35 * world_point
                    )
            target = {
                "label": detection["label"],
                "confidence": detection["confidence"],
                "bbox_norm": list(detection["bbox_norm"]),
                "world_xyz": [
                    round(float(value), 4)
                    for value in smoothed_world
                ],
                "measurement_world_xyz": [
                    round(float(value), 4)
                    for value in world_point
                ],
                "detection_range_m": round(detection_range, 3),
                "estimated_distance_m": round(
                    detection_range,
                    3,
                ),
                "distance_source": str(
                    distance_estimate.get("source", "unknown")
                ),
                "distance_band": distance_band,
                "panorama_frame_stamp_ns": detection_stamp,
                "observations": observations,
                "updated_unix_time": now,
                "projection_model": projection_model,
                "robot_origin": list(debug.get("robot_origin") or []),
            }
            self.detected_target = target
            visual_box = getattr(
                self,
                "panorama_detected_box",
                None,
            )
            if isinstance(visual_box, dict):
                visual_box = dict(visual_box)
                visual_box["world_xyz"] = list(
                    target["world_xyz"]
                )
                visual_box["detection_range_m"] = (
                    target["detection_range_m"]
                )
                visual_box["estimated_distance_m"] = (
                    target["estimated_distance_m"]
                )
                visual_box["distance_source"] = (
                    target["distance_source"]
                )
                visual_box["distance_band"] = (
                    target["distance_band"]
                )
                visual_box["tracked"] = observations > 1
                self.panorama_detected_box = visual_box
            self.last_observation_selection = {}
            self.hsgm_display_target = None
            result = dict(target)
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        self.get_logger().info(
            "Panorama target mapped to LiDAR map: %s bbox=%s "
            "world=[%.3f, %.3f, %.3f] range=%.2fm confidence=%.2f"
            % (
                target["label"],
                target["bbox_norm"],
                target["world_xyz"][0],
                target["world_xyz"][1],
                target["world_xyz"][2],
                detection_range,
                target["confidence"],
            )
        )
        return result

    def detected_target_boxes_for_panorama(
        self,
        image_width,
        image_height,
        frame_stamp_ns=None,
    ):
        """Return the target box, falling back to the VLM's source box."""
        with self.lock:
            target = (
                None
                if getattr(self, "detected_target", None) is None
                else dict(self.detected_target)
            )
            visual_box = (
                None
                if getattr(self, "panorama_detected_box", None)
                is None
                else dict(self.panorama_detected_box)
            )
            odom = getattr(self, "latest_odom", None)

        def box_payload(record):
            if not isinstance(record, dict):
                return []
            bbox = record.get("bbox_norm")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                return []
            try:
                normalized = [float(value) for value in bbox]
            except (TypeError, ValueError):
                return []
            if not all(
                math.isfinite(value) for value in normalized
            ):
                return []
            return [
                {
                    "label": record.get("label", "target"),
                    "confidence": float(
                        record.get("confidence", 0.0)
                    ),
                    "bbox_norm": normalized,
                    "tracked": bool(record.get("tracked", False)),
                    "world_xyz": list(
                        record.get("world_xyz") or []
                    ),
                }
            ]

        fallback = box_payload(visual_box)
        if target is None:
            return fallback
        bbox = target.get("bbox_norm")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return fallback
        try:
            source_stamp = int(
                target.get("panorama_frame_stamp_ns")
            )
        except (TypeError, ValueError):
            source_stamp = None
        if (
            frame_stamp_ns is not None
            and source_stamp is not None
            and int(frame_stamp_ns) == source_stamp
        ):
            record = dict(target)
            record["tracked"] = bool(
                int(target.get("observations", 1)) > 1
            )
            return box_payload(record)
        if odom is None or not target.get("world_xyz"):
            return fallback
        position = odom.pose.pose.position
        world = np.asarray(
            [target["world_xyz"]],
            dtype=np.float64,
        )
        local = world_xyz_to_robot_local(
            world,
            float(position.x),
            float(position.y),
            yaw_from_quaternion(odom.pose.pose.orientation),
        )
        if not local.size:
            return fallback
        local_point = local[0].copy()
        local_point[2] -= float(position.z)
        if math.hypot(
            float(local_point[0]),
            float(local_point[1]),
        ) <= 0.05:
            return fallback
        projected = project_panorama_candidates(
            [
                {
                    "id": 0,
                    "forward_m": float(local_point[0]),
                    "left_m": float(local_point[1]),
                    "radius_m": math.hypot(
                        float(local_point[0]),
                        float(local_point[1]),
                    ),
                    "local_z_m": float(local_point[2]),
                }
            ],
            int(image_width),
            int(image_height),
            camera_height_m=float(
                getattr(
                    self.args,
                    "panorama_camera_height_m",
                    0.45,
                )
            ),
            horizon_fraction=float(
                getattr(
                    self.args,
                    "panorama_horizon_fraction",
                    0.5,
                )
            ),
            forward_offset_deg=float(
                getattr(
                    self.args,
                    "panorama_forward_offset_deg",
                    0.0,
                )
            ),
            calibration=self.candidate_panorama_calibration(),
            preserve_ids=True,
        )
        if not projected:
            return fallback
        current_range = math.hypot(
            float(local_point[0]),
            float(local_point[1]),
        )
        source_range = float(
            target.get("detection_range_m", current_range)
        )
        scale = (
            max(0.30, min(2.20, source_range / current_range))
            if current_range > 0.10
            else 1.0
        )
        original_width = float(bbox[2]) - float(bbox[0])
        original_height = float(bbox[3]) - float(bbox[1])
        box_width = max(0.018, min(0.48, original_width * scale))
        box_height = max(0.022, min(0.82, original_height * scale))
        center_u = float(projected[0]["panorama_x"])
        bottom_v = float(projected[0]["panorama_y"])
        left = max(0.0, min(1.0 - box_width, center_u - box_width * 0.5))
        right = min(1.0, left + box_width)
        bottom = max(0.02, min(1.0, bottom_v))
        top = max(0.0, bottom - box_height)
        if right - left < 0.01 or bottom - top < 0.01:
            return fallback
        return [
            {
                "label": target.get("label", "target"),
                "confidence": float(target.get("confidence", 0.0)),
                "bbox_norm": [
                    round(left, 6),
                    round(top, 6),
                    round(right, 6),
                    round(bottom, 6),
                ],
                "tracked": True,
                "world_xyz": list(target.get("world_xyz") or []),
            }
        ]

    def target_detection_prompt_block(self):
        with self.lock:
            target = (
                None
                if getattr(self, "detected_target", None) is None
                else dict(self.detected_target)
            )
        if target is None:
            return ""
        return (
            "\n系统当前会话已跟踪目标「%s」（置信度 %.2f）。"
            "如果它在本张全景中仍可见，请返回更新后的 detected_target "
            "边界框；不可见时不要编造箱子。导航终点仍由程序在已验证"
            "候选点中选择安全观察位置，不会直接设到目标本体上。\n"
            % (
                target.get("label", "object"),
                float(target.get("confidence", 0.0)),
            )
        )

    def detected_target_payload(self, target):
        if not isinstance(target, dict):
            return None
        return {
            "label": str(target.get("label", "object")),
            "confidence": float(target.get("confidence", 0.0)),
            "bbox_norm": list(target.get("bbox_norm") or []),
            "world_xyz": list(target.get("world_xyz") or []),
            "detection_range_m": target.get("detection_range_m"),
            "estimated_distance_m": target.get(
                "estimated_distance_m"
            ),
            "distance_source": target.get("distance_source"),
            "distance_band": target.get("distance_band"),
            "near_target": bool(target.get("near_target", False)),
            "observations": int(target.get("observations", 1)),
            "panorama_frame_stamp_ns": target.get(
                "panorama_frame_stamp_ns"
            ),
        }

    def select_target_observation_candidate(
        self,
        candidates,
        detected_target,
        robot_pose,
    ):
        if (
            not isinstance(detected_target, dict)
            or detected_target.get("world_xyz") is None
        ):
            return None, {"reason": "no_detected_target"}
        selected, diagnostics = choose_safe_observation_candidate(
            candidates,
            robot_pose,
            detected_target["world_xyz"],
            standoff_m=float(
                getattr(
                    self.args,
                    "panorama_target_standoff_m",
                    1.10,
                )
            ),
            min_target_clearance_m=float(
                getattr(
                    self.args,
                    "panorama_target_min_clearance_m",
                    0.70,
                )
            ),
        )
        if selected is None:
            return None, diagnostics
        selected["observation_target_label"] = str(
            detected_target.get("label", "object")
        )
        return selected, diagnostics

    def observation_goal_payload(
        self,
        selected_candidate,
        diagnostics,
        detected_target,
        original_candidate_id,
    ):
        if not selected_candidate.get("observation_goal"):
            return None
        target_world = list(detected_target.get("world_xyz") or [])
        observation_world = list(
            selected_candidate.get("observation_world_xy") or []
        )
        if len(target_world) >= 2:
            target_world = [
                round(float(target_world[0]), 4),
                round(float(target_world[1]), 4),
                round(
                    float(target_world[2])
                    if len(target_world) > 2
                    else 0.0,
                    4,
                ),
            ]
        if len(observation_world) >= 2:
            observation_world = [
                round(float(observation_world[0]), 4),
                round(float(observation_world[1]), 4),
                round(
                    float(target_world[2])
                    if len(target_world) > 2
                    else 0.0,
                    4,
                ),
            ]
        payload = {
            "target_label": str(
                detected_target.get("label", "object")
            ),
            "target_confidence": float(
                detected_target.get("confidence", 0.0)
            ),
            "target_world_xyz": target_world,
            "observation_world_xyz": observation_world,
            "standoff_m": float(
                diagnostics.get(
                    "standoff_m",
                    detected_target.get(
                        "observation_standoff_m",
                        0.0,
                    ),
                )
            ),
            "candidate_id": int(
                selected_candidate.get("id", -1)
            ),
            "vlm_selected_candidate_id": original_candidate_id,
            "selected_target_distance_m": float(
                selected_candidate.get(
                    "observation_target_distance_m",
                    0.0,
                )
            ),
            "selection_reason": str(
                diagnostics.get("reason", "")
            ),
        }
        return payload

    def observation_unavailable_result(
        self,
        detected_target,
        diagnostics,
        elapsed_ms,
        original_candidate_id,
    ):
        """Fail closed when a detected target has no safe reachable viewpoint."""
        diagnostics = dict(diagnostics or {})
        label = str(detected_target.get("label", "object"))
        reason = (
            "已识别目标“%s”，但当前候选点中不存在同时满足可达性和"
            "安全观察距离的位置；未发布导航目标"
            % label
        )
        with self.lock:
            self.bev_display_target = None
            self.hsgm_display_target = None
            self.selected_panorama_target = None
            self.last_observation_selection = dict(diagnostics)
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        self.get_logger().warning(reason)
        return {
            "ok": True,
            "walkable": False,
            "action": "none",
            "goal_publishing": False,
            "target_source": "safe_observation_unavailable",
            "detected_target": self.detected_target_payload(
                detected_target
            ),
            "observation_goal": None,
            "observation_diagnostics": diagnostics,
            "vlm_selected_candidate_id": original_candidate_id,
            "confidence": max(
                0.0,
                min(
                    1.0,
                    float(detected_target.get("confidence", 0.0)),
                ),
            ),
            "reason": reason[:80],
            "elapsed_ms": round(float(elapsed_ms), 1),
        }

    def clear_object_search_map_display(self):
        """Clear map-only search state while keeping any visible VLM box."""
        with self.lock:
            self.locked_result = None
            self.goal_published = False
            self.bev_display_target = None
            self.hsgm_display_target = None
            self.selected_panorama_target = None
            self.last_observation_selection = {}
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        publisher = getattr(self, "marker_pub", None)
        if publisher is not None:
            markers = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            markers.markers.append(clear)
            publisher.publish(markers)

    def clear_object_search_display(self):
        """Clear the selected goal and its panorama box without commanding."""
        self.clear_detected_target()
        self.clear_object_search_map_display()

    def object_search_prompt(self, object_name):
        """Prompt a one-image, no-navigation existence check."""
        quoted_name = json.dumps(
            object_name,
            ensure_ascii=False,
        )
        return (
            "你正在执行一次单帧目标存在性检查。只观察 IMAGE 1 当前全景相机"
            "图像，不要使用历史记忆、地图、GPS 或常识补全画面。\n"
            "要查找的对象是：" + quoted_name + "。\n"
            "图像是完整360度等距柱状全景图，中心为机械狗正前方，25%处为"
            "左方，50%处为前方，75%处为右方，左右边缘为后方。\n"
            "只有当目标在当前画面中清晰可见时才能回答存在。必须区分相似"
            "类别和编号，例如“编号3的椅子”不能匹配其他椅子；目标被遮挡、"
            "模糊、过小或无法确认时不得猜测，应返回不存在。\n"
            "存在时必须返回紧贴目标可见区域的全景归一化边界框，左上角为"
            "(0,0)，右下角为(1,1)，bbox_norm=[left,top,right,bottom]，"
            "底部中心尽量落在目标与地面的可见接触位置。label 必须与用户"
            "查询名称一字不差。还必须用 estimated_distance_m 给出目标可见"
            "表面到机械狗的近似水平距离（米），结合目标视尺寸、透视和桌面/"
            "地面等支撑面判断；物体放在桌上时必须按桌面高度估计，不能把"
            "框底射线延伸到远处地板。无法可靠估计时填 null。不要返回像素"
            "坐标，不要选路，不要输出导航候选点。\n"
            "严格只输出JSON。存在时格式："
            '{"object_exists":true,"answer":"存在","object_name":'
            + quoted_name
            + ',"confidence":0.95,"estimated_distance_m":1.20,'
            '"reason":"简短说明可见依据",'
            '"detected_target":{"label":'
            + quoted_name
            + ',"confidence":0.95,'
            '"bbox_norm":[0.62,0.32,0.66,0.65]}}。'
            "不存在时格式："
            '{"object_exists":false,"answer":"不存在","object_name":'
            + quoted_name
            + ',"confidence":0.90,"reason":"当前全景中未看到该对象",'
            '"detected_target":null}。'
            "object_exists=false 时绝不能附带检测框。"
        )

    def select_object_observation_candidate(
        self,
        detected_target,
        robot_pose,
    ):
        """Try current fused candidates, then Semantic-Geometric BEV."""
        diagnostics = {
            "reason": "no_candidate_source_available",
            "sources": {},
        }
        fused_selection = None
        try:
            fused_selection = self.snapshot_live_fused_selection()
            fused_candidates = (
                [dict(item) for item in fused_selection["candidates"]]
                if fused_selection.get("ready")
                else []
            )
            selected, fused_diagnostics = (
                choose_safe_observation_candidate(
                    fused_candidates,
                    robot_pose,
                    detected_target["world_xyz"],
                    standoff_m=float(
                        getattr(
                            self.args,
                            "panorama_target_standoff_m",
                            1.10,
                        )
                    ),
                    min_target_clearance_m=float(
                        getattr(
                            self.args,
                            "panorama_target_min_clearance_m",
                            0.70,
                        )
                    ),
                )
            )
            diagnostics["sources"]["fused_local_bev"] = (
                dict(fused_diagnostics)
            )
            if selected is not None:
                selected["observation_goal"] = True
                selected["selected_map_source"] = "fused_local_bev"
                return (
                    selected,
                    dict(fused_diagnostics),
                    "fused_local_bev",
                )
        except Exception as exc:
            diagnostics["sources"]["fused_local_bev"] = {
                "available": False,
                "reason": "snapshot_error",
                "error": str(exc)[:160],
            }

        try:
            bev_selection = self.snapshot_vlm_bev()
            bev_candidates = [
                dict(item)
                for item in (bev_selection.get("candidates") or [])
                if isinstance(item, dict)
            ]
            selected, bev_diagnostics = (
                choose_safe_observation_candidate(
                    bev_candidates,
                    robot_pose,
                    detected_target["world_xyz"],
                    standoff_m=float(
                        getattr(
                            self.args,
                            "panorama_target_standoff_m",
                            1.10,
                        )
                    ),
                    min_target_clearance_m=float(
                        getattr(
                            self.args,
                            "panorama_target_min_clearance_m",
                            0.70,
                        )
                    ),
                )
            )
            diagnostics["sources"][
                "semantic_geometric_global_bev"
            ] = dict(bev_diagnostics)
            if selected is not None:
                selected["observation_goal"] = True
                selected["selected_map_source"] = "hsgm"
                return (
                    selected,
                    dict(bev_diagnostics),
                    "hsgm",
                )
        except Exception as exc:
            diagnostics["sources"][
                "semantic_geometric_global_bev"
            ] = {
                "available": False,
                "reason": "snapshot_error",
                "error": str(exc)[:160],
            }
        diagnostics["reason"] = "no_safe_observation_candidate"
        return None, diagnostics, ""

    def publish_object_search_markers(self, result):
        """Show the object and its approved observation goal on the map."""
        publisher = getattr(self, "marker_pub", None)
        if publisher is None:
            return
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        if not result.get("walkable") or not result.get("target_xyz"):
            publisher.publish(markers)
            return

        stamp = self.get_clock().now().to_msg()
        target = [float(value) for value in result["target_xyz"]]
        observation = result.get("observation_goal") or {}
        detected = (
            observation.get("target_world_xyz")
            or (result.get("detected_target") or {}).get("world_xyz")
            or target
        )
        detected = [float(value) for value in detected]
        if len(detected) < 3:
            detected.append(float(target[2]) if len(target) > 2 else 0.0)
        origin = result.get("robot_origin") or target

        def marker(namespace, marker_id, marker_type):
            value = Marker()
            value.header.frame_id = self.args.frame_id
            value.header.stamp = stamp
            value.ns = namespace
            value.id = marker_id
            value.type = marker_type
            value.action = Marker.ADD
            value.pose.orientation.w = 1.0
            return value

        route = marker("vlm_object_search_route", 1, Marker.LINE_LIST)
        route.scale.x = 0.035
        route.color.r, route.color.g = 1.0, 0.75
        route.color.b, route.color.a = 0.05, 0.95
        route.points = [
            Point(x=origin[0], y=origin[1], z=origin[2] + 0.04),
            Point(x=target[0], y=target[1], z=target[2] + 0.04),
        ]
        markers.markers.append(route)

        observe = marker(
            "vlm_object_search_goal",
            2,
            Marker.CYLINDER,
        )
        observe.pose.position.x = target[0]
        observe.pose.position.y = target[1]
        observe.pose.position.z = target[2] + 0.02
        observe.scale.x = observe.scale.y = 0.22
        observe.scale.z = 0.04
        observe.color.r, observe.color.g = 0.10, 0.90
        observe.color.b, observe.color.a = 0.20, 0.95
        markers.markers.append(observe)

        link = marker(
            "vlm_object_search_observation",
            3,
            Marker.LINE_LIST,
        )
        link.scale.x = 0.035
        link.color.r, link.color.g = 0.10, 0.90
        link.color.b, link.color.a = 0.20, 0.95
        link.points = [
            Point(
                x=detected[0],
                y=detected[1],
                z=detected[2] + 0.04,
            ),
            Point(
                x=target[0],
                y=target[1],
                z=target[2] + 0.04,
            ),
        ]
        markers.markers.append(link)

        target_marker = marker(
            "vlm_object_search_target",
            4,
            Marker.SPHERE,
        )
        target_marker.pose.position.x = detected[0]
        target_marker.pose.position.y = detected[1]
        target_marker.pose.position.z = detected[2] + 0.45
        target_marker.scale.x = target_marker.scale.y = 0.18
        target_marker.scale.z = 0.18
        target_marker.color.r, target_marker.color.g = 1.0, 0.20
        target_marker.color.b, target_marker.color.a = 0.08, 0.95
        markers.markers.append(target_marker)

        label = str(observation.get("target_label", "TARGET"))
        target_text = marker(
            "vlm_object_search_target",
            5,
            Marker.TEXT_VIEW_FACING,
        )
        target_text.pose.position.x = detected[0]
        target_text.pose.position.y = detected[1]
        target_text.pose.position.z = detected[2] + 0.76
        target_text.scale.z = 0.18
        target_text.color.r, target_text.color.g = 1.0, 0.35
        target_text.color.b, target_text.color.a = 0.15, 0.98
        target_text.text = "OBJECT: %s" % label
        markers.markers.append(target_text)

        observe_text = marker(
            "vlm_object_search_goal",
            6,
            Marker.TEXT_VIEW_FACING,
        )
        observe_text.pose.position.x = target[0]
        observe_text.pose.position.y = target[1]
        observe_text.pose.position.z = target[2] + 0.78
        observe_text.scale.z = 0.18
        observe_text.color.r, observe_text.color.g = 0.10, 0.90
        observe_text.color.b, observe_text.color.a = 0.20, 0.98
        observe_text.text = "OBSERVE %s" % label
        markers.markers.append(observe_text)
        publisher.publish(markers)

    def object_search_worker(self, object_name, generation=None):
        """Check one fresh panorama and lock a safe observation for approval."""
        if generation is None:
            with self.lock:
                generation = getattr(self, "task_generation", 0)
        def cancelled():
            with self.lock:
                return (
                    hasattr(self, "task_generation")
                    and generation != self.task_generation
                )

        started = time.monotonic()
        query_diagnostics = {}
        try:
            reference_stamp = self.get_clock().now().to_msg()
            panorama = self.snapshot_vlm_panorama(reference_stamp)
            if panorama is None:
                result = {
                    "ok": False,
                    "request_kind": "object_search",
                    "object_search": {
                        "query": object_name,
                        "state": "error",
                        "exists": None,
                        "answer": "无法检查",
                    },
                    "walkable": False,
                    "goal_publishing": False,
                    "approval_required": False,
                    "error": (
                        "当前全景相机画面不可用或已过期，未发送给 VLM"
                    ),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                self.get_logger().warning(result["error"])
                return

            image = panorama["image"].copy()
            target_width = int(
                getattr(
                    self.args,
                    "panorama_vlm_image_width",
                    1280,
                )
                or 0
            )
            if target_width > 0 and image.shape[1] > target_width:
                scale = target_width / float(image.shape[1])
                image = cv2.resize(
                    image,
                    (
                        target_width,
                        max(
                            1,
                            int(round(image.shape[0] * scale)),
                        ),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
            annotated = annotate_panorama_for_vlm(
                image,
                panorama["header"].stamp,
                float(panorama.get("age_s", 0.0)),
            )
            jpeg_quality = int(
                getattr(
                    self.args,
                    "panorama_vlm_jpeg_quality",
                    getattr(self.args, "vlm_jpeg_quality", 85),
                )
            )
            encoded = cv2.imencode(
                ".jpg",
                annotated,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    max(30, min(98, jpeg_quality)),
                ],
            )
            if not encoded[0]:
                raise RuntimeError("无法编码当前全景图")
            query_images = [
                {
                    "label": (
                        "IMAGE 1 CURRENT_PANORAMA timestamp=%s "
                        "current 360-degree equirectangular panorama; "
                        "only this image may be used"
                    )
                    % format_stamp(panorama["header"].stamp),
                    "jpeg": encoded[1].tobytes(),
                }
            ]
            decision = query_json(
                self.args,
                self.object_search_prompt(object_name),
                query_images,
                diagnostics=query_diagnostics,
                max_tokens=512,
            )
            if cancelled():
                return
            elapsed_ms = (
                time.monotonic() - started
            ) * 1000.0
            self.publish_vlm_reasoning(
                query_diagnostics,
                decision,
                selection_mode="object_search",
                attempt=1,
                elapsed_ms=elapsed_ms,
            )
            parsed = parse_object_search_response(
                decision,
                object_name,
                image_width=image.shape[1],
                image_height=image.shape[0],
            )
            if parsed is None:
                self.clear_object_search_display()
                result = {
                    "ok": False,
                    "request_kind": "object_search",
                    "object_search": {
                        "query": object_name,
                        "state": "invalid_response",
                        "exists": None,
                        "answer": "无法确认",
                    },
                    "walkable": False,
                    "goal_publishing": False,
                    "approval_required": False,
                    "error": (
                        "VLM 返回的结果格式无效或互相矛盾，"
                        "未标记目标、未发送导航点"
                    ),
                    "elapsed_ms": round(elapsed_ms, 1),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                self.get_logger().warning(result["error"])
                return

            search_summary = {
                "query": object_name,
                "state": "complete",
                "exists": bool(parsed["object_exists"]),
                "answer": parsed["answer"],
                "confidence": parsed["confidence"],
                "reason": parsed["reason"],
            }
            if not parsed["object_exists"]:
                self.clear_object_search_display()
                result = {
                    "ok": True,
                    "request_kind": "object_search",
                    "object_search": search_summary,
                    "walkable": False,
                    "action": "none",
                    "goal_publishing": False,
                    "approval_required": False,
                    "message": (
                        "不存在：当前全景中没有找到“%s”"
                        % object_name
                    ),
                    "elapsed_ms": round(elapsed_ms, 1),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                self.get_logger().info(
                    "Object search: %s was not found in the current "
                    "panorama" % object_name
                )
                return

            minimum_confidence = float(
                getattr(
                    self.args,
                    "panorama_target_min_confidence",
                    0.60,
                )
            )
            if parsed["confidence"] < minimum_confidence:
                self.clear_object_search_display()
                search_summary.update(
                    {
                        "state": "uncertain",
                        "exists": None,
                        "answer": "无法确认",
                    }
                )
                result = {
                    "ok": True,
                    "request_kind": "object_search",
                    "object_search": search_summary,
                    "walkable": False,
                    "action": "none",
                    "goal_publishing": False,
                    "approval_required": False,
                    "message": (
                        "检测置信度不足，无法确认“%s”"
                        % object_name
                    ),
                    "elapsed_ms": round(elapsed_ms, 1),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                return

            normalized_decision = {
                "detected_target": dict(
                    parsed["detected_target"]
                )
            }
            detected_target = (
                self.update_detected_target_from_decision(
                    normalized_decision,
                    panorama,
                    accept_near_target=True,
                )
            )
            if detected_target is None:
                # Keep the VLM's source-image box visible when only the
                # floor/LiDAR mapping failed.  Navigation still remains
                # fail-closed and no observation goal is created.
                self.clear_object_search_map_display()
                result = {
                    "ok": False,
                    "request_kind": "object_search",
                    "object_search": dict(search_summary),
                    "walkable": False,
                    "action": "none",
                    "goal_publishing": False,
                    "approval_required": False,
                    "error": (
                        "已识别“%s”并在全景中框出，"
                        "但无法可靠投影到雷达地图；"
                        "未发布导航目标"
                        % object_name
                    ),
                    "elapsed_ms": round(elapsed_ms, 1),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                self.get_logger().warning(result["error"])
                return

            if detected_target.get("near_target"):
                # The target is already within the configured observation
                # distance.  Keep its panorama box and report success without
                # creating a radar/global-BEV projection or SCAN goal.
                self.clear_object_search_map_display()
                distance_m = float(
                    detected_target.get(
                        "estimated_distance_m",
                        0.0,
                    )
                )
                result = {
                    "ok": True,
                    "request_kind": "object_search",
                    "object_search": dict(search_summary),
                    "walkable": False,
                    "action": "none",
                    "goal_publishing": False,
                    "approval_required": False,
                    "found": True,
                    "current_safe_observation": True,
                    "target_source": "near_target_already_observed",
                    "distance_band": "near",
                    "target_distance_m": round(distance_m, 3),
                    "distance_source": detected_target.get(
                        "distance_source"
                    ),
                    "detected_target": self.detected_target_payload(
                        detected_target
                    ),
                    "observation_goal": None,
                    "message": (
                        "已找到“%s”，距离约 %.2f 米，"
                        "当前已处于安全可达观测点，无需发送导航目标"
                        % (object_name, distance_m)
                    ),
                    "elapsed_ms": round(elapsed_ms, 1),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                self.get_logger().info(
                    "Object search found near target %s at %.2fm; "
                    "panorama box kept, no patrol goal"
                    % (object_name, distance_m)
                )
                return

            with self.lock:
                odom = self.latest_odom
            if odom is None:
                result = {
                    "ok": False,
                    "request_kind": "object_search",
                    "object_search": dict(search_summary),
                    "walkable": False,
                    "action": "none",
                    "goal_publishing": False,
                    "approval_required": False,
                    "detected_target": self.detected_target_payload(
                        detected_target
                    ),
                    "error": (
                        "当前里程计不可用，无法选择安全观察点；"
                        "未发布导航目标"
                    ),
                    "elapsed_ms": round(elapsed_ms, 1),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                return
            position = odom.pose.pose.position
            robot_pose = (
                float(position.x),
                float(position.y),
                yaw_from_quaternion(
                    odom.pose.pose.orientation
                ),
            )
            selected, selection_diagnostics, source = (
                self.select_object_observation_candidate(
                    detected_target,
                    robot_pose,
                )
            )
            if selected is None:
                with self.lock:
                    self.locked_result = None
                    self.goal_published = False
                    self.bev_display_target = None
                    self.hsgm_display_target = None
                    self.selected_panorama_target = None
                    self.last_observation_selection = dict(
                        selection_diagnostics
                    )
                self.publish_object_search_markers({})
                result = {
                    "ok": True,
                    "request_kind": "object_search",
                    "object_search": dict(search_summary),
                    "walkable": False,
                    "action": "none",
                    "goal_publishing": False,
                    "approval_required": False,
                    "target_source": (
                        "safe_observation_unavailable"
                    ),
                    "detected_target": self.detected_target_payload(
                        detected_target
                    ),
                    "observation_goal": None,
                    "observation_diagnostics": dict(
                        selection_diagnostics
                    ),
                    "message": (
                        "已找到“%s”，但当前没有安全可达的观察点；"
                        "未发布导航目标"
                        % object_name
                    ),
                    "elapsed_ms": round(elapsed_ms, 1),
                }
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            result,
                            ensure_ascii=False,
                        )
                    )
                )
                self.get_logger().warning(result["message"])
                return

            observation_world = list(
                selected.get("observation_world_xy") or []
            )
            if len(observation_world) < 2:
                raise RuntimeError(
                    "safe observation candidate has no world position"
                )
            target_world = list(
                detected_target.get("world_xyz") or []
            )
            target_z = (
                float(target_world[2])
                if len(target_world) > 2
                else 0.0
            )
            target_xyz = [
                round(float(observation_world[0]), 4),
                round(float(observation_world[1]), 4),
                round(target_z, 4),
            ]
            original_candidate_id = int(
                selected.get("id", -1)
            )
            observation_goal = self.observation_goal_payload(
                selected,
                selection_diagnostics,
                detected_target,
                original_candidate_id,
            )
            observation_distance = math.hypot(
                float(target_xyz[0]) - float(robot_pose[0]),
                float(target_xyz[1]) - float(robot_pose[1]),
            )
            result = {
                "ok": True,
                "request_kind": "object_search",
                "object_search": dict(search_summary),
                "walkable": True,
                "action": "none",
                "goal_publishing": False,
                "approval_required": True,
                "selected_map_source": source,
                "candidate_id": original_candidate_id,
                "target_xyz": target_xyz,
                "robot_origin": [
                    round(float(robot_pose[0]), 4),
                    round(float(robot_pose[1]), 4),
                    round(float(position.z), 4),
                ],
                "target_distance_m": round(
                    observation_distance,
                    3,
                ),
                "detected_target_distance_m": detected_target.get(
                    "estimated_distance_m"
                ),
                "target_source": "safe_observation_waypoint",
                "detected_target": self.detected_target_payload(
                    detected_target
                ),
                "observation_goal": observation_goal,
                "observation_diagnostics": dict(
                    selection_diagnostics
                ),
                "confidence": float(parsed["confidence"]),
                "reason": parsed["reason"],
                "elapsed_ms": round(elapsed_ms, 1),
                "message": (
                    "存在：已框出“%s”，目标距离约 %.2f 米；"
                    "安全观察点已映射到雷达地图"
                    % (
                        object_name,
                        float(
                            detected_target.get(
                                "estimated_distance_m",
                                0.0,
                            )
                            or 0.0
                        ),
                    )
                ),
            }
            with self.lock:
                self.bev_display_target = None
                self.hsgm_display_target = (
                    float(target_xyz[0]),
                    float(target_xyz[1]),
                )
                self.selected_panorama_target = None
                self.last_observation_selection = dict(
                    observation_goal or {}
                )
                self.locked_result = dict(result)
                self.goal_published = False
            self.publish_object_search_markers(result)
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        result,
                        ensure_ascii=False,
                    )
                )
            )
            wake_event = getattr(
                self,
                "panorama_overlay_wake_event",
                None,
            )
            if wake_event is not None:
                wake_event.set()
            self.get_logger().info(
                "Object search mapped %s at %s; safe observation "
                "candidate #%d at %s is waiting for RViz approval"
                % (
                    object_name,
                    detected_target.get("world_xyz"),
                    original_candidate_id,
                    target_xyz,
                )
            )
        except Exception as exc:
            try:
                self.clear_object_search_display()
            except Exception:
                pass
            result = {
                "ok": False,
                "request_kind": "object_search",
                "object_search": {
                    "query": object_name,
                    "state": "error",
                    "exists": None,
                    "answer": "无法检查",
                },
                "walkable": False,
                "goal_publishing": False,
                "approval_required": False,
                "error": "物体查找失败: %s" % exc,
                "elapsed_ms": round(
                    (time.monotonic() - started) * 1000.0,
                    1,
                ),
            }
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        result,
                        ensure_ascii=False,
                    )
                )
            )
            self.get_logger().warning(result["error"])
        finally:
            with self.lock:
                if (
                    not hasattr(self, "task_generation")
                    or generation == self.task_generation
                ):
                    self.busy = False

    def start_object_search(self, object_name):
        """Validate an RViz object search and start it off the ROS thread."""
        object_name = " ".join(
            str(object_name or "").split()
        )[:64]
        error = ""
        if not object_name:
            error = "请先输入要查找的物体名称"
        elif getattr(self, "goal_pub", None) is None:
            error = "当前节点未启用导航输出，不能批准观察目标"
        elif not bool(getattr(self.args, "drive", True)):
            error = "当前节点未启用导航输出，不能批准观察目标"

        with self.lock:
            if not error and self.auto_active:
                error = "请先停止自主导航，再查找物体"
            elif not error and self.busy:
                error = "当前 VLM 查询尚未结束，请稍后再试"
            elif (
                not error
                and (
                    self.rotation_active
                    or self.backup_active
                    or self.pending_rotation is not None
                    or self.pending_backup is not None
                )
            ):
                error = "请先处理当前的旋转或后退请求"
            if not error:
                generation = getattr(self, "task_generation", 0)
                self.busy = True
                self.selection_requested = False

        if error:
            result = {
                "ok": False,
                "request_kind": "object_search",
                "object_search": {
                    "query": object_name,
                    "state": "error",
                    "exists": None,
                    "answer": "无法检查",
                },
                "walkable": False,
                "goal_publishing": False,
                "approval_required": False,
                "error": error,
            }
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        result,
                        ensure_ascii=False,
                    )
                )
            )
            return False

        try:
            self.clear_object_search_display()
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "request_kind": "object_search",
                            "object_search": {
                                "query": object_name,
                                "state": "searching",
                                "exists": None,
                                "answer": "正在检查",
                            },
                            "walkable": False,
                            "goal_publishing": False,
                            "approval_required": False,
                            "message": (
                                "正在把当前全景发送给 VLM，检查“%s”"
                                % object_name
                            ),
                        },
                        ensure_ascii=False,
                    )
                )
            )
            threading.Thread(
                target=self.object_search_worker,
                args=(
                    (object_name, generation)
                    if hasattr(self, "task_generation")
                    else (object_name,)
                ),
                name="vlm-object-search",
                daemon=True,
            ).start()
        except Exception as exc:
            with self.lock:
                self.busy = False
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": False,
                            "request_kind": "object_search",
                            "object_search": {
                                "query": object_name,
                                "state": "error",
                                "exists": None,
                                "answer": "无法检查",
                            },
                            "walkable": False,
                            "goal_publishing": False,
                            "approval_required": False,
                            "error": "启动物体查找失败: %s" % exc,
                        },
                        ensure_ascii=False,
                    )
                )
            )
            return False
        self.get_logger().info(
            "RViz requested one-shot object search: %s"
            % object_name
        )
        return True

    def snapshot_live_fusion_sources(self):
        """Capture only currently fresh inputs for one stateless fusion."""
        max_age_s = float(
            getattr(self.args, "fused_source_max_age", 0.85)
        )
        with self.lock:
            compressed = (
                None
                if self.latest_panorama_compressed is None
                else bytes(self.latest_panorama_compressed)
            )
            compressed_header = self.latest_panorama_compressed_header
            raw_panorama = (
                None
                if self.latest_panorama_image is None
                else self.latest_panorama_image.copy()
            )
            raw_panorama_header = self.latest_panorama_header
            local_bev = (
                None
                if self.latest_bev_image is None
                else self.latest_bev_image.copy()
            )
            local_bev_header = self.latest_bev_header
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
            odom = self.latest_odom
            odom_header = (
                None if odom is None else odom.header
            )

        now_header = self.get_clock().now().to_msg()
        now_ns = stamp_ns(now_header)
        robot_pose = None
        try:
            position = odom.pose.pose.position
            robot_pose = (
                float(position.x),
                float(position.y),
                yaw_from_quaternion(odom.pose.pose.orientation),
            )
        except (AttributeError, TypeError, ValueError):
            robot_pose = None
        source_items = {
            "panorama": compressed_header or raw_panorama_header,
            "local_bev": local_bev_header,
            "lidar": cloud_header,
            "localization": odom_header,
        }
        ages_s = {}
        source_stamps = {}
        missing = []
        for name, header in source_items.items():
            if header is None:
                ages_s[name] = None
                source_stamps[name] = None
                missing.append(name)
                continue
            source_stamp_ns = stamp_ns(header.stamp)
            source_stamps[name] = source_stamp_ns
            age_s = max(
                0.0,
                (now_ns - source_stamp_ns) / 1e9,
            )
            ages_s[name] = round(age_s, 3)
            if age_s > max_age_s:
                missing.append("%s_stale" % name)

        source_key = (
            "fusion-sources",
            tuple(
                (name, source_stamps.get(name))
                for name in (
                    "panorama",
                    "local_bev",
                    "lidar",
                    "localization",
                )
            ),
            tuple(missing),
        )
        snapshot = {
            "ready": not missing,
            "missing_sources": missing,
            "ages_s": ages_s,
            "source_stamps": source_stamps,
            "source_key": source_key,
            "panorama_image": None,
            "panorama_header": (
                compressed_header or raw_panorama_header
            ),
            "local_bev_image": None,
            "local_bev_header": local_bev_header,
            "lidar_points_local": None,
            "cloud_header": cloud_header,
            "odom_header": odom_header,
            "robot_pose": robot_pose,
        }
        panorama = None
        panorama_is_fresh = not any(
            name == "panorama"
            or name.startswith("panorama_")
            for name in missing
        )
        if panorama_is_fresh:
            source_stamp_ns = source_stamps.get("panorama")
            cache_key = (
                source_stamp_ns,
                "compressed" if compressed is not None else "raw",
                len(compressed or b""),
                None if raw_panorama is None else raw_panorama.shape,
            )
            with self.fusion_cache_lock:
                cached = self.current_panorama_decode_cache
                if cached is not None and cached[0] == cache_key:
                    panorama = cached[1]
                else:
                    if compressed is not None:
                        panorama = cv2.imdecode(
                            np.frombuffer(compressed, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                    elif raw_panorama is not None:
                        panorama = raw_panorama
                    self.current_panorama_decode_cache = (
                        cache_key,
                        panorama,
                    )
            if panorama is not None:
                snapshot["panorama_image"] = panorama
        if missing:
            return snapshot

        if panorama is None:
            snapshot["ready"] = False
            snapshot["missing_sources"] = ["panorama_decode"]
            return snapshot

        points = pointcloud_xyz(cloud)
        if points is None:
            snapshot["ready"] = False
            snapshot["missing_sources"] = ["lidar_decode"]
            return snapshot
        # /LIO/clouds_lidar is built from FAST-LIO's cloud_registered_body and
        # therefore normally carries robot-local points.  Keep the coordinate
        # contract explicit so a world-aligned replay source can opt in.
        cloud_is_world = (
            getattr(
                self.args,
                "fused_cloud_coordinate_frame",
                "body",
            )
            == "world"
        )
        if cloud_is_world:
            position = odom.pose.pose.position
            points_local = world_xyz_to_robot_local(
                points,
                float(position.x),
                float(position.y),
                yaw_from_quaternion(
                    odom.pose.pose.orientation
                ),
            )
            cloud_transform = {
                "applied": True,
                "from": "world",
                "to": getattr(
                    getattr(self, "args", None),
                    "distance_frame",
                    "base",
                ),
                "source": "odometry_yaw",
            }
        else:
            points_local = points[:, :3]
            target_frame = str(
                getattr(
                    getattr(self, "args", None),
                    "distance_frame",
                    "base",
                )
                or "base"
            ).lstrip("/")
            source_frame = str(
                getattr(cloud_header, "frame_id", "")
                or "body"
            ).lstrip("/")
            cloud_transform = {
                "applied": False,
                "from": source_frame,
                "to": target_frame,
                "source": "cloud_header",
            }
            tf_buffer = getattr(self, "tf_buffer", None)
            if (
                tf_buffer is not None
                and source_frame
                and source_frame != target_frame
            ):
                try:
                    query_time = Time.from_msg(
                        cloud_header.stamp
                    )
                except Exception:
                    query_time = Time()
                try:
                    transform = tf_buffer.lookup_transform(
                        target_frame,
                        source_frame,
                        query_time,
                        timeout=Duration(seconds=0.1),
                    )
                except TransformException:
                    try:
                        transform = tf_buffer.lookup_transform(
                            target_frame,
                            source_frame,
                            Time(),
                            timeout=Duration(seconds=0.1),
                        )
                    except TransformException:
                        transform = None
                if transform is not None:
                    points_local = apply_transform_to_xyz(
                        points_local,
                        transform.transform,
                    )
                    cloud_transform.update(
                        {
                            "applied": True,
                            "source": "tf",
                        }
                    )

        snapshot.update(
            {
                "panorama_image": panorama,
                "local_bev_image": local_bev,
                "lidar_points_local": points_local,
                "cloud_transform": cloud_transform,
            }
        )
        return snapshot

    def _remember_synced_global_bev_locked(self):
        """Cache the newest image/meta pair; caller holds ``self.lock``."""
        image = getattr(self, "latest_global_bev_image", None)
        header = getattr(self, "latest_global_bev_header", None)
        meta = getattr(self, "latest_global_bev_meta", None)
        if image is None or header is None or meta is None:
            return
        try:
            image_stamp = (
                float(header.stamp.sec)
                + float(header.stamp.nanosec) * 1e-9
            )
            meta_stamp = float(meta["stamp"])
        except (AttributeError, KeyError, TypeError, ValueError):
            return
        if abs(image_stamp - meta_stamp) > 0.01:
            return
        self.synced_global_bev_image = image.copy()
        self.synced_global_bev_header = header
        self.synced_global_bev_meta = dict(meta)

    def snapshot_global_bev_geometry(self):
        """Return the current raw global image and metadata for safety checks."""
        with self.lock:
            image = getattr(
                self,
                "latest_global_bev_image",
                None,
            )
            meta = getattr(
                self,
                "latest_global_bev_meta",
                None,
            )
            header = getattr(
                self,
                "latest_global_bev_header",
                None,
            )
            image = None if image is None else image.copy()
            meta = None if meta is None else dict(meta)
            synced_image = getattr(
                self,
                "synced_global_bev_image",
                None,
            )
            synced_header = getattr(
                self,
                "synced_global_bev_header",
                None,
            )
            synced_meta = getattr(
                self,
                "synced_global_bev_meta",
                None,
            )
            synced_image = (
                None
                if synced_image is None
                else synced_image.copy()
            )
            synced_meta = (
                None
                if synced_meta is None
                else dict(synced_meta)
            )
        if image is None or meta is None:
            image = synced_image
            meta = synced_meta
            header = synced_header
        if image is None or meta is None:
            return None, None
        if header is not None and "stamp" in meta:
            try:
                image_stamp = (
                    float(header.stamp.sec)
                    + float(header.stamp.nanosec) * 1e-9
                )
                meta_stamp = float(meta["stamp"])
                if abs(image_stamp - meta_stamp) > 0.25:
                    image = synced_image
                    meta = synced_meta
                    header = synced_header
                    if image is None or meta is None:
                        return None, None
                    image_stamp = (
                        float(header.stamp.sec)
                        + float(header.stamp.nanosec) * 1e-9
                    )
                    meta_stamp = float(meta["stamp"])
                    if abs(image_stamp - meta_stamp) > 0.25:
                        return None, None
                current_stamp = self.get_clock().now().to_msg()
                current_s = (
                    float(current_stamp.sec)
                    + float(current_stamp.nanosec) * 1e-9
                )
                max_age_s = float(
                    getattr(
                        self.args,
                        "fused_global_map_max_age",
                        3.0,
                    )
                )
                if current_s - image_stamp > max_age_s:
                    return None, None
            except (AttributeError, TypeError, ValueError):
                return None, None
        return image, meta

    def snapshot_hsgm_fallback_candidates(self):
        """Return fresh HSGM candidates for missing fused-BEV directions."""
        with self.lock:
            candidates = [
                dict(item)
                for item in getattr(
                    self,
                    "latest_hsgm_candidates",
                    [],
                )
            ]
            meta = getattr(
                self,
                "latest_hsgm_meta",
                None,
            )
            meta = None if meta is None else dict(meta)
        summary = {
            "available": False,
            "age_s": None,
            "reason": "hsgm_candidates_unavailable",
        }
        if not candidates or meta is None:
            return [], summary
        try:
            source_stamp = float(meta["stamp"])
            current_stamp = self.get_clock().now().to_msg()
            current_s = (
                float(current_stamp.sec)
                + float(current_stamp.nanosec) * 1e-9
            )
            age_s = max(0.0, current_s - source_stamp)
            max_age_s = float(
                getattr(
                    self.args,
                    "fused_global_map_max_age",
                    3.0,
                )
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            summary["reason"] = "hsgm_timestamp_unavailable"
            return [], summary
        if age_s > max_age_s:
            summary["age_s"] = round(age_s, 3)
            summary["reason"] = "hsgm_candidates_stale"
            return [], summary
        summary.update(
            {
                "available": True,
                "age_s": round(age_s, 3),
                "reason": "ok",
            }
        )
        return candidates, summary

    def _fused_local_bev_options(self):
        required_clearance_m = float(
            getattr(
                self.args,
                "fused_candidate_clearance_m",
                0.18,
            )
        )
        panorama_max_range_m = float(
            getattr(
                self.args,
                "panorama_candidate_max_range_m",
                2.95,
            )
        )
        max_range_m = float(
            getattr(
                self.args,
                "fused_candidate_max_range_m",
                min(panorama_max_range_m, 2.95),
            )
        )
        max_range_m = min(max_range_m, panorama_max_range_m)
        return {
            "size": int(
                getattr(self.args, "fused_local_bev_size", 320)
            ),
            "range_m": float(
                getattr(self.args, "bev_range_m", 9.0)
            ),
            "min_range_m": float(
                getattr(
                    self.args,
                    "panorama_candidate_min_range_m",
                0.35,
                )
            ),
            "max_range_m": max_range_m,
            "max_candidates": int(
                getattr(
                    self.args,
                    "panorama_max_candidates",
                    12,
                )
            ),
            "visual_margin_m": float(
                getattr(
                    self.args,
                    "panorama_candidate_clearance_m",
                0.18,
                )
            ),
            "required_clearance_m": required_clearance_m,
            # A previously selected sector may tolerate a small sensor
            # fluctuation, but only while the current frame still proves
            # the connected free space is safe at this lower bound.
            "retained_clearance_m": max(
                0.0,
                min(
                    required_clearance_m,
                    max(0.20, required_clearance_m - 0.04),
                ),
            ),
            "min_region_width_deg": float(
                getattr(
                    self.args,
                    "panorama_candidate_min_region_deg",
                    8.0,
                )
            ),
            "max_region_width_deg": float(
                getattr(
                    self.args,
                    "panorama_candidate_max_region_deg",
                    60.0,
                )
            ),
            "min_spacing_m": float(
                getattr(
                    self.args,
                    "panorama_candidate_min_spacing_m",
                    0.60,
                )
            ),
            "camera_height_m": float(
                getattr(
                    self.args,
                    "panorama_camera_height_m",
                    0.45,
                )
            ),
            "horizon_fraction": float(
                getattr(
                    self.args,
                    "panorama_horizon_fraction",
                    0.5,
                )
            ),
            "forward_offset_deg": float(
                getattr(
                    self.args,
                    "panorama_forward_offset_deg",
                    0.0,
                )
            ),
            "cluster_count": int(
                getattr(
                    self.args,
                    "fused_candidate_cluster_count",
                    10,
                )
            ),
            "cluster_iterations": int(
                getattr(
                    self.args,
                    "fused_candidate_cluster_iterations",
                    64,
                )
            ),
            "cluster_seed": int(
                getattr(
                    self.args,
                    "fused_candidate_cluster_seed",
                    42,
                )
            ),
            "cluster_bonus": float(
                getattr(
                    self.args,
                    "fused_candidate_cluster_bonus",
                    0.50,
                )
            ),
        }

    def candidate_panorama_calibration(self):
        """Return the shared calibration expressed in the candidate frame."""
        calibration = getattr(
            self,
            "panorama_calibration",
            None,
        )
        if calibration is None:
            return None
        target_frame = str(
            getattr(
                getattr(self, "args", None),
                "distance_frame",
                "base",
            )
            or "base"
        ).lstrip("/")
        if target_frame == "body":
            return calibration
        tf_buffer = getattr(self, "tf_buffer", None)
        if tf_buffer is not None:
            try:
                transform = tf_buffer.lookup_transform(
                    target_frame,
                    "body",
                    Time(),
                    timeout=Duration(seconds=0.1),
                )
                base_from_body = np.eye(4, dtype=np.float64)
                base_from_body[:3, :3] = quaternion_matrix(
                    transform.transform.rotation
                )
                base_from_body[:3, 3] = [
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                ]
                return transform_panorama_calibration(
                    calibration,
                    base_from_body,
                )
            except TransformException:
                pass
        return calibration

    def build_fusion_outputs_from_snapshot(self, snapshot):
        options = self._fused_local_bev_options()
        panorama_calibration = (
            self.candidate_panorama_calibration()
        )
        direction_sector_count = fused_direction_sector_count(
            options["max_region_width_deg"]
        )
        panorama_image = snapshot.get("panorama_image")
        global_image, global_meta = self.snapshot_global_bev_geometry()
        global_obstacle_clearance_m = min(
            options["required_clearance_m"],
            max(
                0.0,
                float(
                    getattr(
                        self.args,
                        "fused_global_obstacle_clearance_m",
                        0.10,
                    )
                ),
            ),
        )
        global_sampling_mask = global_bev_local_sampling_mask(
            options["size"],
            options["range_m"],
            snapshot.get("robot_pose"),
            global_image,
            global_meta,
            obstacle_clearance_m=global_obstacle_clearance_m,
        )
        with self.fusion_cache_lock:
            previous_candidates = [
                dict(item)
                for item in getattr(
                    self,
                    "previous_fused_candidates",
                    [],
                )
            ]
        if panorama_image is not None:
            evidence_key = (
                (snapshot.get("source_stamps") or {}).get(
                    "panorama"
                ),
                options["max_range_m"],
                options["camera_height_m"],
                options["horizon_fraction"],
            )
            with self.fusion_cache_lock:
                cached = self.current_panorama_evidence_cache
                if cached is not None and cached[0] == evidence_key:
                    panorama_evidence = cached[1]
                else:
                    panorama_evidence = panorama_ground_evidence(
                        panorama_image,
                        max_range_m=options["max_range_m"],
                        camera_height_m=options["camera_height_m"],
                        horizon_fraction=options["horizon_fraction"],
                    )
                    self.current_panorama_evidence_cache = (
                        evidence_key,
                        panorama_evidence,
                    )
            result = build_fused_local_bev(
                panorama_image,
                snapshot.get("local_bev_image"),
                snapshot.get("lidar_points_local"),
                panorama_evidence=panorama_evidence,
                previous_candidates=previous_candidates,
                sampling_allowed_mask=global_sampling_mask,
                **options,
            )
        else:
            result = build_fused_local_bev(
                None,
                snapshot.get("local_bev_image"),
                snapshot.get("lidar_points_local"),
                previous_candidates=previous_candidates,
                sampling_allowed_mask=global_sampling_mask,
                **options,
            )
        with self.lock:
            robot_moving = bool(
                getattr(self, "motion_ready", False)
                and getattr(self, "is_moving", False)
            )
        candidate_hold_seconds = (
            0.0
            if robot_moving
            else float(
                getattr(
                    self.args,
                    "fused_candidate_hold_seconds",
                    3.0,
                )
            )
        )
        (
            hsgm_fallback_candidates,
            hsgm_snapshot_summary,
        ) = self.snapshot_hsgm_fallback_candidates()
        global_filter = {
            "available": global_image is not None
            and global_meta is not None,
            "checked_count": 0,
            "kept_count": 0,
            "rejected_count": 0,
            "reason": "fusion_unavailable",
        }
        with self.fusion_cache_lock:
            stabilizer = getattr(
                self,
                "fused_candidate_stabilizer",
                None,
            )
            if result.get("ready"):
                (
                    result["candidates"],
                    global_filter,
                ) = filter_fused_candidates_with_global_bev(
                    result.get("candidates") or [],
                    snapshot.get("robot_pose"),
                    global_image,
                    global_meta,
                    obstacle_clearance_m=global_obstacle_clearance_m,
                )
                result["global_bev_filter"] = dict(global_filter)
            else:
                if stabilizer is not None:
                    result["candidates"] = stabilizer.hold(
                        result,
                        time.monotonic(),
                        hold_seconds=candidate_hold_seconds,
                    )
            if not result["ready"] and result["candidates"]:
                # A one-frame panorama/LiDAR/local-map gap must not replace an
                # already confirmed overlay with a different fallback set.
                # Keep the established tracks until their bounded hold expires.
                hsgm_fallback_summary = {
                    "available": False,
                    "input_count": len(
                        hsgm_fallback_candidates or []
                    ),
                    "preferred_added": 0,
                    "emergency_added": 0,
                    "rejected_local_obstacle": 0,
                    "rejected_outside_local_free": 0,
                    "rejected_spacing": 0,
                    "reason": (
                        "current_source_hold_preserves_confirmed_candidates"
                    ),
                }
            else:
                (
                    result["candidates"],
                    hsgm_fallback_summary,
                ) = merge_hsgm_fallback_candidates(
                    result.get("candidates") or [],
                    hsgm_fallback_candidates,
                    snapshot.get("robot_pose"),
                    result,
                    min_range_m=options["min_range_m"],
                    preferred_max_range_m=options["max_range_m"],
                    fallback_max_range_m=max(
                        options["max_range_m"],
                        min(
                            float(
                                getattr(
                                    self.args,
                                    "panorama_candidate_max_range_m",
                                    2.95,
                                )
                            ),
                            2.95,
                        ),
                    ),
                    min_spacing_m=options["min_spacing_m"],
                    max_candidates=options["max_candidates"],
                    sector_count=direction_sector_count,
                )
            panorama_fallback_summary = {
                "available": panorama_image is not None,
                "input_count": 0,
                "added": 0,
                "rejected_local_obstacle": 0,
                "reason": "not_needed",
            }
            if not result["candidates"] and panorama_image is not None:
                panorama_fallback_candidates = (
                    build_panorama_candidates(
                        panorama_image,
                        min_range_m=options["min_range_m"],
                        max_range_m=options["max_range_m"],
                        max_candidates=options["max_candidates"],
                        visual_margin_m=options["visual_margin_m"],
                        min_region_width_deg=options[
                            "min_region_width_deg"
                        ],
                        max_region_width_deg=options[
                            "max_region_width_deg"
                        ],
                        min_spacing_m=options["min_spacing_m"],
                        camera_height_m=options["camera_height_m"],
                        horizon_fraction=options["horizon_fraction"],
                        forward_offset_deg=options[
                            "forward_offset_deg"
                        ],
                    calibration=panorama_calibration,
                    ground_height_m=result.get(
                        "lidar_ground_z"
                    ),
                    )
                )
                (
                    result["candidates"],
                    panorama_fallback_summary,
                ) = merge_panorama_ground_fallback_candidates(
                    result.get("candidates") or [],
                    panorama_fallback_candidates,
                    result,
                    min_spacing_m=options["min_spacing_m"],
                    max_candidates=options["max_candidates"],
                    sector_count=direction_sector_count,
                )
            # Apply temporal stabilization to the final composed candidate
            # set, after global filtering and all fallbacks.  This keeps the
            # same guarantee for fused, HSGM and panorama candidates and
            # prevents the view from alternating between two sources.
            if result.get("ready") and stabilizer is not None:
                result["candidates"] = stabilizer.update(
                    result,
                    result.get("candidates") or [],
                    time.monotonic(),
                    hold_seconds=candidate_hold_seconds,
                )
                before_branch_clustering = [
                    dict(item)
                    for item in result.get("candidates") or []
                ]
                (
                    stateless_branch_candidates,
                    branch_details,
                ) = (
                    aggregate_candidates_by_branch(
                        result.get(
                            "stable_robot_component_mask"
                        ),
                        before_branch_clustering,
                        size=result.get(
                            "size",
                            options["size"],
                        ),
                        range_m=result.get(
                            "range_m",
                            options["range_m"],
                        ),
                        robot_separation_radius_m=max(
                            0.65,
                            min(
                                1.0,
                                options["min_range_m"] * 0.7,
                            ),
                        ),
                        branch_probe_outer_radius_m=1.10,
                        open_branch_min_span_deg=120.0,
                        duplicate_bearing_deg=12.0,
                        max_candidates=(
                            stabilizer.max_candidates or 12
                        ),
                        return_details=True,
                    )
                )
                branch_stabilizer = getattr(
                    self,
                    "fused_branch_stabilizer",
                    None,
                )
                if branch_stabilizer is not None:
                    if robot_moving:
                        branch_stabilizer.reset()
                        result["candidates"] = (
                            stateless_branch_candidates
                        )
                        temporal_branch_summary = {
                            "mode": "reset_while_moving",
                        }
                    else:
                        (
                            result["candidates"],
                            temporal_branch_summary,
                        ) = branch_stabilizer.update(
                            before_branch_clustering,
                            stateless_branch_candidates,
                            branch_details.get(
                                "same_branch_pairs",
                                [],
                            ),
                            max_candidates=(
                                stabilizer.max_candidates or 12
                            ),
                        )
                else:
                    result["candidates"] = (
                        stateless_branch_candidates
                    )
                    temporal_branch_summary = {
                        "mode": "stateless",
                    }
                kept_branch_ids = {
                    int(item["id"])
                    for item in result.get("candidates") or []
                }
                result["branch_aggregation"] = {
                    "mode": (
                        "fixed_sector_sampling_plus_branch_clustering"
                    ),
                    "sector_count": direction_sector_count,
                    "max_candidates": getattr(
                        stabilizer,
                        "max_candidates",
                        None,
                    ),
                    "branch_probe_outer_radius_m": 1.10,
                    "open_branch_min_span_deg": 120.0,
                    "duplicate_bearing_deg": 12.0,
                    "input_count": len(before_branch_clustering),
                    "output_count": len(
                        result.get("candidates") or []
                    ),
                    "removed_ids": sorted(
                        int(item["id"])
                        for item in before_branch_clustering
                        if int(item["id"]) not in kept_branch_ids
                    ),
                    "temporal": dict(temporal_branch_summary),
                }
                result["global_bev_filter"] = dict(global_filter)
            result["candidate_fallbacks"] = {
                "hsgm_snapshot": dict(hsgm_snapshot_summary),
                "hsgm_merge": dict(hsgm_fallback_summary),
                "panorama_ground": dict(
                    panorama_fallback_summary
                ),
            }
            self.previous_fused_candidates = [
                dict(item)
                for item in result.get("candidates") or []
            ]
        if not result["ready"]:
            snapshot_missing = snapshot.get("missing_sources") or []
            if snapshot_missing:
                result["missing_sources"] = list(snapshot_missing)
                result["image"] = render_fused_local_bev(result)
            hsgm_added = int(
                hsgm_fallback_summary.get("preferred_added", 0)
            ) + int(
                hsgm_fallback_summary.get("emergency_added", 0)
            )
            panorama_added = int(
                panorama_fallback_summary.get("added", 0)
            )
            if panorama_image is not None and result.get("candidates"):
                projected = project_panorama_candidates(
                    result["candidates"],
                    int(panorama_image.shape[1]),
                    int(panorama_image.shape[0]),
                    camera_height_m=options["camera_height_m"],
                    horizon_fraction=options["horizon_fraction"],
                    forward_offset_deg=options[
                        "forward_offset_deg"
                    ],
                    calibration=panorama_calibration,
                    ground_height_m=result.get(
                        "lidar_ground_z"
                    ),
                    preserve_ids=True,
                )
                panorama_stamp_ns = (
                    snapshot.get("source_stamps", {}).get("panorama")
                )
                if panorama_stamp_ns is None:
                    panorama_header = snapshot.get("panorama_header")
                    panorama_stamp_ns = (
                        stamp_ns(panorama_header.stamp)
                        if panorama_header is not None
                        else stamp_ns(
                            self.get_clock().now().to_msg()
                        )
                    )
                panorama_stamp_ns = int(panorama_stamp_ns)
                candidates = []
                for item in projected:
                    stored = dict(item)
                    stored["panorama_frame_stamp_ns"] = (
                        panorama_stamp_ns
                    )
                    stored["fusion_source_stamps_ns"] = dict(
                        snapshot.get("source_stamps") or {}
                    )
                    candidates.append(stored)
                if hsgm_added:
                    source = (
                        "HSGM global fallback while local fusion waits"
                    )
                else:
                    source = (
                        "panorama-ground fallback while local fusion waits"
                    )
            else:
                candidates = []
                source = "fusion unavailable: %s" % (
                    ", ".join(result.get("missing_sources") or [])
                    or "insufficient current evidence"
                )
        else:
            projected = project_panorama_candidates(
                result["candidates"],
                int(snapshot["panorama_image"].shape[1]),
                int(snapshot["panorama_image"].shape[0]),
                camera_height_m=options["camera_height_m"],
                horizon_fraction=options["horizon_fraction"],
                forward_offset_deg=options["forward_offset_deg"],
                calibration=panorama_calibration,
                ground_height_m=result.get("lidar_ground_z"),
                preserve_ids=True,
            )
            panorama_stamp_ns = int(
                snapshot["source_stamps"]["panorama"]
            )
            candidates = []
            for item in projected:
                stored = dict(item)
                stored["panorama_frame_stamp_ns"] = (
                    panorama_stamp_ns
                )
                stored["fusion_source_stamps_ns"] = dict(
                    snapshot["source_stamps"]
                )
                candidates.append(stored)
            # Keep candidate numbers identical in the fused BEV and panorama.
            result["candidates"] = [
                dict(item) for item in candidates
            ]
            result["image"] = render_fused_local_bev(result)
            with self.fusion_cache_lock:
                self.last_ready_fused_image = result["image"].copy()
                self.last_ready_fused_monotonic = time.monotonic()
            hsgm_added = int(
                hsgm_fallback_summary.get("preferred_added", 0)
            ) + int(
                hsgm_fallback_summary.get("emergency_added", 0)
            )
            panorama_added = int(
                panorama_fallback_summary.get("added", 0)
            )
            if hsgm_added:
                source = (
                    "current fusion + HSGM global direction fallback"
                )
            elif panorama_added:
                source = (
                    "current fusion + panorama-ground emergency fallback"
                )
            else:
                source = "current panorama + LiDAR + local BEV fusion"

        if not result["ready"] and result.get("candidates"):
            with self.fusion_cache_lock:
                held_image = getattr(
                    self,
                    "last_ready_fused_image",
                    None,
                )
                held_at = float(
                    getattr(
                        self,
                        "last_ready_fused_monotonic",
                        0.0,
                    )
                )
            hold_age_s = max(0.0, time.monotonic() - held_at)
            if (
                held_image is not None
                and held_image.shape[:2]
                == (int(result["size"]), int(result["size"]))
                and hold_age_s
                <= min(
                    candidate_hold_seconds,
                    stabilizer.support_grace_seconds
                    if stabilizer is not None
                    else 0.0,
                )
            ):
                result["image"] = held_image.copy()
                result["display_hold_age_s"] = round(hold_age_s, 3)
                source = "%s; holding %.2fs across source gap" % (
                    source,
                    hold_age_s,
                )

        revision = (
            result["ready"],
            snapshot.get("source_key"),
            tuple(result.get("missing_sources") or []),
            tuple(
                (
                    int(item.get("id", -1)),
                    round(float(item.get("forward_m", 0.0)), 3),
                    round(float(item.get("left_m", 0.0)), 3),
                )
                for item in result.get("candidates") or []
            ),
            bool(global_filter.get("available")),
            int(global_filter.get("rejected_count", 0)),
        )
        meta = {
            "ready": bool(result["ready"]),
            "missing_sources": list(
                result.get("missing_sources") or []
            ),
            "source_ages_s": dict(snapshot.get("ages_s") or {}),
            "source_stamps_ns": dict(
                snapshot.get("source_stamps") or {}
            ),
            "candidate_count": len(candidates),
            "candidate_max_range_m": options["max_range_m"],
            "candidate_required_clearance_m": options[
                "required_clearance_m"
            ],
            "global_bev_filter": dict(global_filter),
            "candidate_fallbacks": dict(
                result.get("candidate_fallbacks") or {}
            ),
            "panorama_projection_model": (
                "calibrated_equirectangular"
                if panorama_calibration is not None
                else "height_horizon_equirectangular"
            ),
            "panorama_calibration_loaded": bool(
                panorama_calibration is not None
            ),
            "panorama_calibration_error": str(
                getattr(
                    self,
                    "panorama_calibration_error",
                    "",
                )
            ),
            "cloud_transform": dict(
                snapshot.get("cloud_transform") or {}
            ),
            "resolution_m": result.get("resolution_m"),
            "stateless_current_frame": True,
            "display_hold_age_s": result.get(
                "display_hold_age_s"
            ),
        }
        return result, candidates, source, revision, meta

    def snapshot_live_fused_selection(self):
        """Build fused BEV, IDs, and panorama projection from one snapshot."""
        snapshot = self.snapshot_live_fusion_sources()
        (
            result,
            candidates,
            source,
            revision,
            meta,
        ) = self.build_fusion_outputs_from_snapshot(snapshot)
        header = snapshot.get("panorama_header")
        if header is None:
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = "base"
        panorama_image = snapshot.get("panorama_image")
        panorama_snapshot = None
        if panorama_image is not None:
            panorama_age_s = (
                snapshot.get("ages_s") or {}
            ).get("panorama")
            if panorama_age_s is None:
                panorama_age_s = max(
                    0.0,
                    (
                        stamp_ns(self.get_clock().now().to_msg())
                        - stamp_ns(header.stamp)
                    )
                    / 1e9,
                )
            panorama_snapshot = {
                "image": panorama_image.copy(),
                "header": header,
                "age_s": max(0.0, float(panorama_age_s)),
            }
        candidates = [dict(item) for item in candidates]
        global_candidates = (
            fused_candidates_to_world(
                candidates,
                snapshot.get("robot_pose"),
            )
            if result.get("ready")
            else []
        )
        with self.lock:
            self.latest_panorama_candidates = [
                dict(item) for item in candidates
            ]
            self.latest_fused_global_candidates = [
                dict(item) for item in global_candidates
            ]
            self.panorama_candidate_source = source
            self.panorama_candidate_revision = revision
            self.latest_fused_local_bev_image = result["image"].copy()
            self.latest_fused_local_bev_header = header
            self.latest_fused_local_bev_meta = dict(meta)
            self.latest_fused_ground_height_m = result.get(
                "lidar_ground_z"
            )
            self.fused_local_bev_revision = revision
        return {
            "ready": bool(result.get("ready") and panorama_snapshot),
            "panorama_ready": bool(
                candidates and panorama_snapshot
            ),
            "image": result["image"].copy(),
            "header": header,
            "candidates": candidates,
            "source": source,
            "revision": revision,
            "meta": dict(meta),
            "missing_sources": list(
                result.get("missing_sources") or []
            ),
            "panorama_snapshot": panorama_snapshot,
        }

    def refresh_panorama_candidates(self, force=False):
        selection = self.snapshot_live_fused_selection()
        return (
            [dict(item) for item in selection["candidates"]],
            selection["source"],
        )

    def snapshot_live_panorama_candidates(self):
        # Rebuild immediately before a VLM request.  Candidates are never
        # reused after any required source becomes stale.
        return self.refresh_panorama_candidates(force=True)

    def selected_candidate_for_panorama(
        self,
        image_width,
        image_height,
        panorama_frame_stamp_ns=None,
    ):
        """Project the accepted fused-BEV goal into the current panorama."""
        with self.lock:
            selected = (
                None
                if getattr(self, "selected_panorama_target", None) is None
                else dict(self.selected_panorama_target)
            )
            odom = getattr(self, "latest_odom", None)
        if selected is None:
            return None
        candidate_id = selected.get("candidate_id", "?")
        if (
            panorama_frame_stamp_ns is not None
            and selected.get("panorama_frame_stamp_ns")
            == panorama_frame_stamp_ns
            and selected.get("panorama_x") is not None
            and selected.get("panorama_y") is not None
        ):
            x_norm = min(
                1.0, max(0.0, float(selected["panorama_x"]))
            )
            y_norm = min(
                1.0, max(0.0, float(selected["panorama_y"]))
            )
            return {
                "id": candidate_id,
                "panorama_x": round(x_norm, 6),
                "panorama_y": round(y_norm, 6),
                "panorama_pixel": [
                    int(round(x_norm * (image_width - 1))),
                    int(round(y_norm * (image_height - 1))),
                ],
            }

        forward_m = selected.get("forward_m")
        left_m = selected.get("left_m")
        target_xyz = selected.get("target_xyz")
        if target_xyz is not None and odom is not None:
            position = odom.pose.pose.position
            local = world_xyz_to_robot_local(
                np.asarray([target_xyz], dtype=np.float64),
                float(position.x),
                float(position.y),
                yaw_from_quaternion(odom.pose.pose.orientation),
            )
            if local.size and math.hypot(
                float(local[0, 0]),
                float(local[0, 1]),
            ) > 0.05:
                forward_m = float(local[0, 0])
                left_m = float(local[0, 1])
        try:
            forward_m = float(forward_m)
            left_m = float(left_m)
        except (TypeError, ValueError):
            return None
        projected = project_panorama_candidates(
            [
                {
                    "id": candidate_id,
                    "forward_m": forward_m,
                    "left_m": left_m,
                    "radius_m": math.hypot(forward_m, left_m),
                    "local_z_m": selected.get("local_z_m"),
                }
            ],
            image_width,
            image_height,
            camera_height_m=getattr(
                self.args,
                "panorama_camera_height_m",
                0.45,
            ),
            horizon_fraction=getattr(
                self.args,
                "panorama_horizon_fraction",
                0.5,
            ),
            forward_offset_deg=getattr(
                self.args,
                "panorama_forward_offset_deg",
                0.0,
            ),
            calibration=self.candidate_panorama_calibration(),
            preserve_ids=True,
        )
        return projected[0] if projected else None

    def publish_fused_local_bev(self, force=False):
        with self.lock:
            image = (
                None
                if self.latest_fused_local_bev_image is None
                else self.latest_fused_local_bev_image.copy()
            )
            header = self.latest_fused_local_bev_header
            revision = self.fused_local_bev_revision
            selected = getattr(
                self,
                "selected_panorama_target",
                None,
            )
            selected = (
                None if selected is None else dict(selected)
            )
            odom = getattr(self, "latest_odom", None)
            selected_key = (
                None
                if selected is None
                else (
                    selected.get("candidate_id"),
                    tuple(selected.get("target_xyz") or ()),
                )
            )
            if (
                not force
                and revision
                == self.fused_local_bev_last_published_revision
                and selected_key
                == getattr(
                    self,
                    "fused_local_bev_last_selected_key",
                    None,
                )
            ):
                return False
        if image is None:
            return False
        if selected is not None:
            selected_pixel = selected.get(
                "fused_bev_pixel"
            )
            target_xyz = selected.get("target_xyz")
            if target_xyz is not None and odom is not None:
                position = odom.pose.pose.position
                local = world_xyz_to_robot_local(
                    np.asarray([target_xyz], dtype=np.float64),
                    float(position.x),
                    float(position.y),
                    yaw_from_quaternion(
                        odom.pose.pose.orientation
                    ),
                )
                if local.size:
                    forward = float(local[0, 0])
                    left = float(local[0, 1])
                    size = int(image.shape[1])
                    range_m = max(
                        0.1,
                        float(
                            getattr(
                                self.args,
                                "bev_range_m",
                                9.0,
                            )
                        ),
                    )
                    pixels_per_m = float(size) / range_m
                    center = size // 2
                    u = int(round(center - left * pixels_per_m))
                    v = int(round(center - forward * pixels_per_m))
                    selected_pixel = (
                        [u, v]
                        if 0 <= u < image.shape[1]
                        and 0 <= v < image.shape[0]
                        else None
                    )
            try:
                u, v = int(selected_pixel[0]), int(selected_pixel[1])
            except (
                TypeError,
                ValueError,
                IndexError,
            ):
                u = v = None
            if u is not None and v is not None:
                selected_id = selected.get("candidate_id", "?")
                radius = max(10, min(17, image.shape[1] // 42))
                cv2.circle(
                    image,
                    (u, v),
                    radius + 7,
                    (16, 18, 22),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    image,
                    (u, v),
                    radius + 3,
                    (0, 140, 255),
                    4,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    image,
                    (u, v),
                    radius,
                    (245, 245, 245),
                    2,
                    cv2.LINE_AA,
                )
                label = "SELECTED #%s" % selected_id
                label_x = max(
                    5,
                    min(
                        image.shape[1] - 122,
                        u - 44,
                    ),
                )
                label_y = max(
                    30,
                    min(image.shape[0] - 12, v - radius - 8),
                )
                cv2.putText(
                    image,
                    label,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 140, 255),
                    2,
                    cv2.LINE_AA,
                )
        if header is None:
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = "base"
        self.fused_local_bev_pub.publish(
            bgr_to_image_message(image, header)
        )
        with self.lock:
            self.fused_local_bev_last_published_revision = revision
            self.fused_local_bev_last_selected_key = selected_key
        return True

    def publish_panorama_candidate_overlay(self, force=False):
        with self.lock:
            compressed = (
                None
                if self.latest_panorama_compressed is None
                else bytes(self.latest_panorama_compressed)
            )
            header = self.latest_panorama_compressed_header
            candidates = [
                dict(item) for item in self.latest_panorama_candidates
            ]
            candidate_revision = self.panorama_candidate_revision
            target_revision = getattr(
                self,
                "detected_target_revision",
                0,
            )
            selected = getattr(
                self,
                "selected_panorama_target",
                None,
            )
            selected_key = (
                None
                if selected is None
                else (
                    selected.get("candidate_id"),
                    selected.get("panorama_frame_stamp_ns"),
                    tuple(selected.get("target_xyz") or ()),
                )
            )
        if compressed is None or header is None:
            return False
        frame_stamp_ns = stamp_ns(header.stamp)
        candidate_frame_stamps = {
            int(item["panorama_frame_stamp_ns"])
            for item in candidates
            if item.get("panorama_frame_stamp_ns") is not None
        }
        if (
            candidate_frame_stamps
            and frame_stamp_ns not in candidate_frame_stamps
        ):
            return False
        with self.lock:
            if (
                not force
                and frame_stamp_ns
                == self.panorama_overlay_last_frame_stamp_ns
                and candidate_revision
                == self.panorama_overlay_last_candidate_revision
                and target_revision
                == self.panorama_overlay_last_target_revision
                and selected_key
                == getattr(
                    self,
                    "panorama_overlay_last_selected_key",
                    None,
                )
            ):
                return False

        image = cv2.imdecode(
            np.frombuffer(compressed, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            return False
        target_width = int(
            getattr(
                self.args,
                "panorama_candidate_overlay_width",
                960,
            )
        )
        if target_width > 0 and image.shape[1] > target_width:
            scale = target_width / float(image.shape[1])
            image = cv2.resize(
                image,
                (
                    target_width,
                    max(1, int(round(image.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        projected = project_panorama_candidates(
            candidates,
            image.shape[1],
            image.shape[0],
            camera_height_m=getattr(
                self.args,
                "panorama_camera_height_m",
                0.45,
            ),
            horizon_fraction=getattr(
                self.args,
                "panorama_horizon_fraction",
                0.5,
            ),
            forward_offset_deg=getattr(
                self.args,
                "panorama_forward_offset_deg",
                0.0,
            ),
            calibration=self.candidate_panorama_calibration(),
            ground_height_m=getattr(
                self,
                "latest_fused_ground_height_m",
                None,
            ),
            preserve_ids=True,
        ) if candidates else []
        selected_candidate = self.selected_candidate_for_panorama(
            image.shape[1],
            image.shape[0],
            frame_stamp_ns,
        )
        if selected_candidate is not None:
            try:
                selected_id = int(selected_candidate["id"])
            except (KeyError, TypeError, ValueError):
                selected_id = None
            if selected_id is not None:
                # The accepted target is rendered in orange.  A freshly
                # regenerated candidate may reuse the same number at a
                # different location after the robot moves; do not show
                # two different cyan/orange points with the same label.
                projected = [
                    item
                    for item in projected
                    if int(item.get("id", -1)) != selected_id
                ]
        age_s = max(
            0.0,
            time.time() - frame_stamp_ns * 1e-9,
        )
        annotated = annotate_panorama_for_vlm(
            image,
            header.stamp,
            age_s,
            projected,
            selected_candidate=selected_candidate,
            target_boxes=self.detected_target_boxes_for_panorama(
                image.shape[1],
                image.shape[0],
                frame_stamp_ns,
            ),
        )
        self.panorama_candidate_overlay_pub.publish(
            bgr_to_image_message(annotated, header)
        )
        with self.lock:
            self.panorama_overlay_last_frame_stamp_ns = (
                frame_stamp_ns
            )
            self.panorama_overlay_last_candidate_revision = (
                candidate_revision
            )
            self.panorama_overlay_last_target_revision = (
                target_revision
            )
            self.panorama_overlay_last_selected_key = selected_key
        return True

    def panorama_overlay_worker(self):
        interval = max(
            0.05,
            float(
                getattr(
                    self.args,
                    "panorama_candidate_overlay_interval",
                    0.15,
                )
            ),
        )
        while not self.panorama_overlay_stop_event.is_set():
            self.panorama_overlay_wake_event.wait(timeout=interval)
            self.panorama_overlay_wake_event.clear()
            if self.panorama_overlay_stop_event.is_set():
                break
            try:
                self.refresh_panorama_candidates()
                self.publish_fused_local_bev()
                self.publish_panorama_candidate_overlay()
                self.render_hsgm_view()
            except Exception as exc:
                now = time.monotonic()
                if now - self.panorama_overlay_last_warning_at >= 5.0:
                    self.get_logger().warning(
                        "Live panorama candidate overlay failed: %s"
                        % exc
                    )
                    self.panorama_overlay_last_warning_at = now

    def append_vlm_panorama(
        self,
        query_images,
        reference_stamp,
        candidates=None,
        panorama_snapshot=None,
        preserve_candidate_ids=False,
        selection_view=True,
        selected_candidate=None,
        candidate_label_prefix="",
    ):
        snapshot = (
            panorama_snapshot
            if panorama_snapshot is not None
            else self.snapshot_vlm_panorama(reference_stamp)
        )
        if snapshot is None:
            return "", []
        target_width = int(self.args.panorama_vlm_image_width)
        image = snapshot["image"]
        if target_width > 0 and image.shape[1] > target_width:
            scale = target_width / float(image.shape[1])
            image = cv2.resize(
                image,
                (
                    target_width,
                    max(1, int(round(image.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        projected_candidates = []
        if candidates:
            projected_candidates = project_panorama_candidates(
                candidates,
                image.shape[1],
                image.shape[0],
                camera_height_m=getattr(
                    self.args,
                    "panorama_camera_height_m",
                    0.45,
                ),
                horizon_fraction=getattr(
                    self.args,
                    "panorama_horizon_fraction",
                    0.5,
                ),
                forward_offset_deg=getattr(
                    self.args,
                    "panorama_forward_offset_deg",
                    0.0,
                ),
                calibration=self.candidate_panorama_calibration(),
                ground_height_m=getattr(
                    self,
                    "latest_fused_ground_height_m",
                    None,
                ),
                preserve_ids=preserve_candidate_ids,
            )
        annotated = annotate_panorama_for_vlm(
            image,
            snapshot["header"].stamp,
            snapshot["age_s"],
            projected_candidates,
            selected_candidate=selected_candidate,
            candidate_label_prefix=candidate_label_prefix,
            target_boxes=self.detected_target_boxes_for_panorama(
                image.shape[1],
                image.shape[0],
                stamp_ns(snapshot["header"].stamp),
            ),
        )
        image_number = len(query_images) + 1
        hsgm_fallback_ids = sorted(
            int(item["id"])
            for item in projected_candidates
            if item.get("candidate_source")
            == "hsgm_global_bev_fallback"
        )
        panorama_fallback_ids = sorted(
            int(item["id"])
            for item in projected_candidates
            if item.get("candidate_source")
            == "panorama_ground_fallback"
        )
        fallback_note = ""
        if hsgm_fallback_ids:
            fallback_note += (
                "; SEMANTIC-GEOMETRIC GLOBAL FALLBACK IDs=%s "
                "(fill missing directions, "
                "then checked against current local obstacles)"
                % ",".join(str(value) for value in hsgm_fallback_ids)
            )
        if panorama_fallback_ids:
            fallback_note += (
                "; PANORAMA-GROUND EMERGENCY IDs=%s (visual-only fallback "
                "when stronger geometry is unavailable; verify visible road "
                "and prefer a shorter forward continuation)"
                % ",".join(
                    str(value) for value in panorama_fallback_ids
                )
            )
        candidate_note = (
            (
                "; cyan P# numbered circles are current-frame "
                "panorama candidates from fused local BEV; choose "
                "route_source=panorama and the numeric candidate_id"
                if candidate_label_prefix and not selection_view
                else (
                    "; cyan numbered circles are the exact same candidate "
                    "IDs and physical positions shown in IMAGE 2 fused "
                    "local BEV, projected onto this same panorama snapshot"
                    if preserve_candidate_ids and not selection_view
                    else (
                        "; cyan numbered circles=one sparse representative "
                        "per reachable region in the current panorama+"
                        "LiDAR+local-BEV fusion, projected back to the "
                        "panorama and sorted left-to-right"
                    )
                )
            )
            if projected_candidates
            else ""
        ) + fallback_note
        panorama_jpeg_quality = int(
            getattr(
                self.args,
                "panorama_vlm_jpeg_quality",
                85,
            )
        )
        query_images.append(
            {
                "label": (
                    "IMAGE %d PANORAMA timestamp=%s age=%.2fs; "
                    "equirectangular 360-degree panorama centered on "
                    "robot forward; 25%%=left, 75%%=right, and the "
                    "left/right edges wrap to the rear%s"
                )
                % (
                    image_number,
                    format_stamp(snapshot["header"].stamp),
                    snapshot["age_s"],
                    candidate_note,
                ),
                "jpeg": self._encode_vlm_image(
                    annotated,
                    target_width,
                    quality=panorama_jpeg_quality,
                ),
            }
        )
        if projected_candidates and selection_view:
            return (
                "\n主选点图像 IMAGE %d PANORAMA 是等距柱状 360 度全景图。"
                "画面中心是机器人正前方，25%% 位置是左侧，75%% 位置是"
                "右侧，左右边缘在机器人后方相接。青色带编号圆点来自"
                "同一时刻的全景 RGB、当前双雷达点云和当前局部 BEV "
                "融合地图：程序先从三者互补的当前可达区域中筛出稀疏"
                "代表点，再把它们投影回全景。融合地图本身不累积历史；"
                "候选叠加层使用最长期限为 3 秒的短时确认，当前帧确认的"
                "稳定障碍仍会立即否决候选。可探索方向按固定角扇区聚合，"
                "每个方向最多一个候选，候选之间保持空间间隔。圆点按"
                "全景位置展示，但编号绑定方向扇区，可能不连续；必须"
                "从真实存在的编号中选择 candidate_id，"
                "不得选择未编号位置、墙面、玻璃、家具或障碍物；如果"
                "没有任何编号点，应返回旋转或后退。\n"
                % image_number
            ) + fallback_note + "\n", projected_candidates
        if projected_candidates and not selection_view:
            if candidate_label_prefix:
                return (
                    "\n候选图像 IMAGE %d PANORAMA 是当前帧等距柱状 "
                    "360 度全景，画面中心为机械狗正前方，25%% 为左侧，"
                    "75%% 为右侧，左右边缘在后方相接。青色 P# 编号点"
                    "是当前全景、当前雷达点云和当前局部 BEV 融合得到"
                    "的可达候选，已经过机器人连通性、走廊净空和稀疏"
                    "间隔筛选；它们与 IMAGE 2 的 HSGM H 编号属于两个"
                    "独立候选集合。选择全景候选时返回 "
                    '{"route_source":"panorama","candidate_id":编号}，'
                    "candidate_id 只填写数字，不填写 P。\n"
                    % image_number
                ) + fallback_note + "\n", projected_candidates
            return (
                "\n补充图像 IMAGE %d PANORAMA 与刚刚用于选点的融合局部 "
                "BEV 来自同一次当前帧快照，不是历史图。画面中心是机器人"
                "正前方，25%% 位置是左侧，75%% 位置是右侧，左右边缘在"
                "机器人后方相接。青色带编号圆点就是融合局部 BEV 中相同"
                "编号候选点在该全景画面上的对应位置。该图用于观察候选"
                "方向上的真实场景、通道和障碍，并验证 IMAGE 2 中的选择；"
                "VLM 确认编号后，界面会在全景上用橙色 SELECTED 标出该"
                "目标。本模式不得改为从全景像素选点，也不得输出图像"
                "坐标。\n"
                % image_number
            ) + fallback_note + "\n", projected_candidates
        if candidates is not None and selection_view:
            return (
                "\n主选点图像 IMAGE %d PANORAMA 当前没有找到满足"
                "同一时刻全景 RGB、双雷达点云和局部 BEV 融合可达性"
                "及通道净空要求的候选区域。不要猜测未编号坐标；如果"
                "看到通道被遮挡或当前朝向不合适，应返回原地旋转或"
                "后退；如果画面或融合仍在刷新，也不得沿用历史候选。\n"
                % image_number
            ), []
        if candidates is not None:
            if candidate_label_prefix:
                return (
                    "\n候选图像 IMAGE %d PANORAMA 是当前帧全景，但当前"
                    "没有满足机器人连通性、通道净空和稀疏间隔要求的"
                    "全景候选点。因此本轮不得返回 route_source=panorama；"
                    "如果 IMAGE 2 有合法 HSGM H 编号，可以改选 HSGM，"
                    "否则返回旋转或后退。\n"
                    % image_number
                ), []
            return (
                "\n补充图像 IMAGE %d PANORAMA 与 IMAGE 2 融合局部 BEV "
                "来自同一次当前帧快照。当前没有满足可达性和走廊净空"
                "要求、可映射到全景的候选点，因此不得在 IMAGE 2 或 "
                "IMAGE 3 上猜测目标，应返回旋转或后退。\n"
                % image_number
            ), []
        return (
            "\n补充图像 IMAGE %d PANORAMA 是等距柱状 360 度全景图。"
            "画面中心是机器人正前方，25%% 位置是左侧，75%% 位置是"
            "右侧，左右边缘在机器人后方相接。可用它观察前置相机和 "
            "BEV 的盲区、机器人周围物体以及旁侧或后方通道；它只提供"
            "独立的全景视觉信息，不能替代 CURRENT_FRONT 返回"
            "前置相机像素坐标。\n" % image_number
        ), []

    def hsgm_normalized_to_world(self, bev_x, bev_y, meta):
        map_left, map_top, map_size, _ = meta["map_rect"]
        pixel_u = float(map_left) + min(
            1.0, max(0.0, float(bev_x))
        ) * (float(map_size) - 1.0)
        pixel_v = float(map_top) + min(
            1.0, max(0.0, float(bev_y))
        ) * (float(map_size) - 1.0)
        world = hsgm_pixel_to_world(pixel_u, pixel_v, meta)
        if world is None:
            raise RuntimeError("HSGM point is outside the global BEV map")
        return (
            float(world[0]),
            float(world[1]),
            float(meta.get("robot_z", 0.0)),
        )

    def project_detection_to_world(
        self,
        detection,
        header,
        camera_info,
        image_shape,
        ground_plane=None,
    ):
        image_height, image_width = image_shape[:2]
        x, y, box_width, box_height = detection["bbox"]
        u = min(image_width - 1, max(0, int(round(x + box_width * 0.5))))
        inset = max(2, int(round(box_height * 0.04)))
        v = min(
            image_height - 1,
            max(0, int(round(y + box_height - inset))),
        )
        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        normalized = cv2.fisheye.undistortPoints(
            np.asarray([[[float(u), float(v)]]], dtype=np.float64),
            camera_matrix,
            distortion,
        ).reshape(2)
        ray_camera = np.array(
            [normalized[0], normalized[1], 1.0], dtype=np.float64
        )
        ray_camera /= np.linalg.norm(ray_camera)
        camera_frame = header.frame_id or camera_info.header.frame_id
        query_time = Time.from_msg(header.stamp)
        transform, _ = self.lookup_transform(camera_frame, query_time)
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        ray_world = rotation @ ray_camera
        ray_world /= np.linalg.norm(ray_world)
        if ground_plane is None:
            ground_plane = self.ground_plane()
        ground_normal, ground_offset, _ = ground_plane
        denominator = float(np.dot(ground_normal, ray_world))
        if denominator >= -1e-5:
            raise RuntimeError("detection ray does not hit the ground")
        ray_length = -(
            float(np.dot(ground_normal, origin)) + ground_offset
        ) / denominator
        if (
            ray_length < self.args.min_target_range
            or ray_length > self.args.semantic_object_max_distance
        ):
            raise RuntimeError(
                "detection ground intersection outside semantic range"
            )
        ground_intersection = origin + ray_length * ray_world
        if self.args.semantic_object_lidar_support:
            try:
                target, target_debug = self.lidar_target_for_ray(
                    origin,
                    ray_world,
                    ground_normal,
                    ground_offset,
                    ground_intersection,
                    camera_frame,
                    query_time,
                    camera_info,
                    np.asarray([u, v], dtype=np.float64),
                )
                target_source = target_debug["source"]
            except Exception:
                target = ground_intersection
                target_source = "ground_plane"
        else:
            target = ground_intersection
            target_source = "ground_plane"
        distance_transform, _ = self.lookup_transform(
            self.args.distance_frame, query_time
        )
        robot_origin = np.array(
            [
                distance_transform.transform.translation.x,
                distance_transform.transform.translation.y,
                distance_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        robot_yaw = yaw_from_quaternion(
            distance_transform.transform.rotation
        )
        bev_x, bev_y, forward, left = world_target_to_bev(
            target,
            robot_origin,
            robot_yaw,
            self.args.bev_range_m,
        )
        distance = math.hypot(forward, left)
        if distance > self.args.semantic_object_max_distance:
            raise RuntimeError("semantic object is outside the local BEV")
        if not (0.0 <= bev_x <= 1.0 and 0.0 <= bev_y <= 1.0):
            raise RuntimeError("semantic object falls outside the BEV image")
        return {
            "label": detection["label"],
            "confidence": round(float(detection["confidence"]), 3),
            "bbox": [int(value) for value in detection["bbox"]],
            "pixel": [u, v],
            "target_xyz": [
                round(float(value), 4) for value in target
            ],
            "bev_x": round(bev_x, 5),
            "bev_y": round(bev_y, 5),
            "forward_m": round(forward, 3),
            "left_m": round(left, 3),
            "distance_m": round(distance, 3),
            "target_source": target_source,
        }

    def maybe_refresh_semantic_objects(
        self, header, image_shape, camera_info
    ):
        if self.detection_poller is None or camera_info is None:
            return
        now = time.monotonic()
        with self.lock:
            if (
                self.semantic_projection_busy
                or now - self.last_semantic_projection_at
                < self.args.semantic_projection_interval
            ):
                return
            self.semantic_projection_busy = True
            self.last_semantic_projection_at = now
        threading.Thread(
            target=self.semantic_projection_worker,
            args=(header, image_shape, camera_info),
            name="bev-semantic-projection",
            daemon=True,
        ).start()

    def semantic_projection_worker(
        self, header, image_shape, camera_info
    ):
        try:
            self.refresh_semantic_objects(
                header,
                image_shape,
                camera_info,
            )
        except Exception as exc:
            self.get_logger().warning(
                "BEV semantic projection failed: %s" % exc
            )
        finally:
            with self.lock:
                self.semantic_projection_busy = False

    def refresh_semantic_objects(self, header, image_shape, camera_info):
        detections = [
            item
            for item in self.detection_poller.snapshot()
            if item["confidence"]
            >= self.args.semantic_object_min_confidence
        ]
        detections.sort(
            key=lambda item: float(item["confidence"]), reverse=True
        )
        try:
            ground_plane = self.ground_plane()
        except Exception:
            ground_plane = None
        candidates = []
        for detection in detections:
            try:
                item = self.project_detection_to_world(
                    detection,
                    header,
                    camera_info,
                    image_shape,
                    ground_plane,
                )
            except Exception:
                continue
            duplicate = False
            for existing in candidates:
                if (
                    existing["label"] == item["label"]
                    and math.hypot(
                        existing["forward_m"] - item["forward_m"],
                        existing["left_m"] - item["left_m"],
                    )
                    < self.args.semantic_object_merge_distance
                ):
                    duplicate = True
                    break
            if not duplicate:
                candidates.append(item)
            if len(candidates) >= self.args.semantic_object_max_instances:
                break
        now = time.monotonic()
        signature = tuple(
            (
                item["label"],
                item["confidence"],
                item["bev_x"],
                item["bev_y"],
            )
            for item in candidates
        )
        with self.lock:
            previous = tuple(
                (
                    item["label"],
                    item["confidence"],
                    item["bev_x"],
                    item["bev_y"],
                )
                for item in self.semantic_objects
            )
            if (
                not candidates
                and self.semantic_objects
                and now - self.semantic_objects_updated_at
                <= self.args.semantic_object_hold_after
            ):
                candidates = [
                    dict(item) for item in self.semantic_objects
                ]
            else:
                self.semantic_objects = candidates
                if candidates or previous:
                    self.semantic_objects_updated_at = now
        if signature != previous:
            self.merge_global_semantic_objects(candidates)
            self.semantic_objects_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "stamp": format_stamp(header.stamp),
                            "min_confidence": self.args.semantic_object_min_confidence,
                            "objects": candidates,
                        },
                        ensure_ascii=False,
                    )
                )
            )
            self.get_logger().info(
                "High-confidence BEV semantics updated: %d object(s)"
                % len(candidates)
            )
            self.render_hsgm_view()

    def image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning("image rejected: %s" % exc)
            return
        with self.lock:
            self.latest_image = image
            self.latest_image_header = message.header
            locked_result = self.locked_result
            camera_info = self.latest_camera_info
        self.maybe_refresh_semantic_objects(
            message.header,
            image.shape,
            camera_info,
        )
        if locked_result is not None and camera_info is not None:
            try:
                locked_result = self.reproject_locked_result(
                    locked_result, message.header, camera_info
                )
            except (
                TransformException,
                ValueError,
                cv2.error,
            ):
                locked_result = dict(locked_result)
                locked_result["projection_stale"] = True
                locked_result["pixel"] = None
                locked_result["visible"] = False
            self.publish_result(
                locked_result, image, message.header, republish=True
            )
        else:
            self.image_pub.publish(
                bgr_to_image_message(
                    resize_display_image(
                        self.add_object_detections(image),
                        self.args.display_image_width,
                    ),
                    message.header,
                )
            )

    def panorama_image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning(
                "panorama image rejected: %s" % exc
            )
            return
        with self.lock:
            self.latest_panorama_image = image
            self.latest_panorama_header = message.header

    def panorama_compressed_callback(self, message):
        with self.lock:
            self.latest_panorama_compressed = message.data
            self.latest_panorama_compressed_header = message.header

    def camera_info_callback(self, message):
        with self.lock:
            self.latest_camera_info = message

    def cloud_callback(self, message):
        with self.lock:
            self.latest_cloud = message
            self.latest_cloud_header = message.header

    def global_bev_image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning(
                "Global BEV image rejected: %s" % exc
            )
            return
        with self.lock:
            self.latest_global_bev_image = image
            self.latest_global_bev_header = message.header
            self._remember_synced_global_bev_locked()
        self.render_hsgm_view()

    def global_bev_meta_callback(self, message):
        try:
            meta = json.loads(message.data)
        except (TypeError, ValueError):
            return
        if not isinstance(meta, dict):
            return
        with self.lock:
            self.latest_global_bev_meta = meta
            self._remember_synced_global_bev_locked()
        self.render_hsgm_view()

    def merge_global_semantic_objects(self, objects):
        now = time.monotonic()
        with self.lock:
            global_objects = [
                dict(item) for item in self.global_semantic_objects
            ]
            next_id = 1 + max(
                (int(item.get("global_id", 0)) for item in global_objects),
                default=0,
            )
            for item in objects:
                position = item.get("target_xyz")
                if position is None or len(position) < 2:
                    continue
                label = str(item.get("label", "object")).strip()
                if not label:
                    continue
                confidence = float(item.get("confidence", 0.0))
                if confidence < self.args.semantic_object_min_confidence:
                    continue
                matched = None
                matched_distance = self.args.hsgm_semantic_merge_distance
                for existing in global_objects:
                    existing_position = existing.get("world_xyz")
                    if existing_position is None:
                        continue
                    if (
                        str(existing.get("label", "")).strip().lower()
                        != label.lower()
                    ):
                        continue
                    distance = math.hypot(
                        float(existing_position[0]) - float(position[0]),
                        float(existing_position[1]) - float(position[1]),
                    )
                    if distance <= matched_distance:
                        matched = existing
                        matched_distance = distance
                if matched is None:
                    global_objects.append(
                        {
                            "global_id": next_id,
                            "label": label,
                            "confidence": confidence,
                            "world_xyz": [
                                float(position[0]),
                                float(position[1]),
                                float(position[2])
                                if len(position) > 2
                                else 0.0,
                            ],
                            "observations": 1,
                            "last_seen": now,
                        }
                    )
                    next_id += 1
                    continue
                observations = min(
                    8,
                    int(matched.get("observations", 1)),
                )
                old_position = matched["world_xyz"]
                weight = float(observations)
                matched["world_xyz"] = [
                    (
                        float(old_position[0]) * weight
                        + float(position[0])
                    )
                    / (weight + 1.0),
                    (
                        float(old_position[1]) * weight
                        + float(position[1])
                    )
                    / (weight + 1.0),
                    (
                        float(old_position[2]) * weight
                        + (
                            float(position[2])
                            if len(position) > 2
                            else float(old_position[2])
                        )
                    )
                    / (weight + 1.0),
                ]
                matched["confidence"] = max(
                    float(matched.get("confidence", 0.0)),
                    confidence,
                )
                matched["observations"] = observations + 1
                matched["last_seen"] = now

            global_objects = [
                item
                for item in global_objects
                if now - float(item.get("last_seen", now))
                <= self.args.hsgm_semantic_hold_seconds
            ]
            if len(global_objects) > self.args.hsgm_semantic_max_objects:
                global_objects.sort(
                    key=lambda item: float(item.get("last_seen", 0.0)),
                    reverse=True,
                )
                global_objects = global_objects[
                    :self.args.hsgm_semantic_max_objects
                ]
            self.global_semantic_objects = global_objects

    def render_hsgm_view(self):
        now = time.monotonic()
        if now - self.last_hsgm_render_at < self.args.hsgm_render_interval:
            return
        if not self.hsgm_render_lock.acquire(blocking=False):
            return
        self.last_hsgm_render_at = now
        try:
            with self.lock:
                global_image = (
                    None
                    if self.latest_global_bev_image is None
                    else self.latest_global_bev_image.copy()
                )
                global_meta = (
                    None
                    if self.latest_global_bev_meta is None
                    else dict(self.latest_global_bev_meta)
                )
                global_header = self.latest_global_bev_header
                semantic_objects = [
                    dict(item) for item in self.global_semantic_objects
                ]
                target_world = (
                    None
                    if self.hsgm_display_target is None
                    else list(self.hsgm_display_target)
                )
                detected_target = (
                    None
                    if getattr(self, "detected_target", None) is None
                    else dict(self.detected_target)
                )
                fused_global_candidates = [
                    dict(item)
                    for item in self.latest_fused_global_candidates
                ]
                odometry_trajectory = [
                    dict(item)
                    for item in getattr(
                        self,
                        "odometry_trajectory",
                        [],
                    )
                ]
                odom = self.latest_odom
            if global_image is None or global_meta is None:
                return
            if global_meta.get("robot_x") is None and odom is not None:
                position = odom.pose.pose.position
                global_meta["robot_x"] = float(position.x)
                global_meta["robot_y"] = float(position.y)
                global_meta["robot_yaw"] = yaw_from_quaternion(
                    odom.pose.pose.orientation
                )
            if odom is not None:
                global_meta["robot_z"] = float(
                    odom.pose.pose.position.z
                )
            else:
                global_meta["robot_z"] = 0.0
            base, layout, masks = render_hsgm_base(
                global_image,
                global_meta,
                output_size=self.args.hsgm_output_size,
            )
            if base is None:
                return
            candidates = build_hsgm_candidates(
                masks,
                layout,
                semantic_objects,
                min_range_m=self.args.hsgm_candidate_min_range_m,
                max_range_m=self.args.hsgm_candidate_max_range_m,
                max_candidates=self.args.hsgm_max_candidates,
                semantic_clearance_m=self.args.hsgm_semantic_clearance_m,
            )
            target_label = (
                "OBSERVE"
                if detected_target is not None
                and target_world is not None
                else "TARGET"
            )
            image, meta, _ = render_hsgm_bev(
                global_image,
                global_meta,
                semantic_objects,
                output_size=self.args.hsgm_output_size,
                candidates=candidates,
                target_world=target_world,
                build_candidates=False,
                detected_target=detected_target,
                target_label=target_label,
            )
            if image is None or meta is None:
                return
            stamp = (
                global_header.stamp
                if global_header is not None
                else self.get_clock().now().to_msg()
            )
            meta["stamp"] = float(stamp.sec) + float(
                stamp.nanosec
            ) * 1e-9
            meta["coordinate_space"] = "world_aligned_global_bev"
            image_header = (
                global_header
                if global_header is not None
                else self.get_clock().now().to_msg()
            )
            with self.lock:
                self.latest_hsgm_image = image.copy()
                self.latest_hsgm_meta = dict(meta)
                self.latest_hsgm_candidates = [
                    dict(item) for item in candidates
                ]
                self.latest_hsgm_header = image_header
            self.hsgm_image_pub.publish(
                bgr_to_image_message(image, image_header)
            )
            self.hsgm_meta_pub.publish(
                String(
                    data=json.dumps(meta, ensure_ascii=False)
                )
            )
            geometry_image, geometry_meta, _ = render_hsgm_bev(
                global_image,
                global_meta,
                [],
                output_size=self.args.hsgm_output_size,
                candidates=fused_global_candidates,
                build_candidates=False,
                include_semantics=False,
                title_text="GEOMETRIC GLOBAL BEV",
                trajectory=odometry_trajectory,
                target_world=(
                    target_world
                    if detected_target is not None
                    else None
                ),
                detected_target=detected_target,
                target_label=target_label,
            )
            if geometry_image is None or geometry_meta is None:
                return
            geometry_meta["stamp"] = meta["stamp"]
            geometry_meta["coordinate_space"] = (
                "world_aligned_global_bev_geometry"
            )
            geometry_meta["candidate_source"] = "fused_local_bev"
            geometry_meta["trajectory_source"] = (
                "odometry_actual_path"
            )
            geometry_meta["trajectory_session_only"] = True
            geometry_meta["spatial_memory"] = {
                "session_only": True,
                "source": "approved_navigation_goals",
            }
            geometry_candidates = []
            for item in geometry_meta.get("candidates") or []:
                candidate = dict(item)
                try:
                    pixel = world_to_hsgm_pixel(
                        float(candidate["world_x"]),
                        float(candidate["world_y"]),
                        geometry_meta,
                    )
                except (KeyError, TypeError, ValueError):
                    pixel = None
                if pixel is not None:
                    candidate["canvas_u"] = int(round(pixel[0]))
                    candidate["canvas_v"] = int(round(pixel[1]))
                geometry_candidates.append(candidate)
            geometry_meta["candidates"] = geometry_candidates
            with self.lock:
                self.latest_geometric_global_bev_image = (
                    geometry_image.copy()
                )
                self.latest_geometric_global_bev_header = image_header
                self.latest_geometric_global_bev_meta = dict(
                    geometry_meta
                )
                self.latest_geometric_global_bev_candidates = [
                    dict(item) for item in geometry_candidates
                ]
            self.hsgm_geometry_image_pub.publish(
                bgr_to_image_message(
                    geometry_image,
                    image_header,
                )
            )
            self.hsgm_geometry_meta_pub.publish(
                String(
                    data=json.dumps(
                        geometry_meta,
                        ensure_ascii=False,
                    )
                )
            )
        finally:
            self.hsgm_render_lock.release()

    def bev_image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning(
                "BEV image rejected: %s" % exc
            )
            return
        with self.lock:
            self.latest_bev_image = image
            self.latest_bev_header = message.header

    def odom_callback(self, message):
        now = time.monotonic()
        position = message.pose.pose.position
        world_x = float(position.x)
        world_y = float(position.y)
        world_z = float(position.z)
        sample = (
            now,
            world_x,
            world_y,
            yaw_from_quaternion(message.pose.pose.orientation),
        )
        trajectory_entry = None
        with self.lock:
            self.latest_odom = message
            trajectory_entry = append_odometry_trajectory(
                self.odometry_trajectory,
                world_x,
                world_y,
                world_z,
                stamp_ns(message.header.stamp),
            )
            if (
                self.last_odom_monotonic > 0.0
                and now - self.last_odom_monotonic > 0.5
            ):
                self.motion_samples.clear()
            self.last_odom_monotonic = now
            self.motion_samples.append(sample)
            while (
                self.motion_samples
                and now - self.motion_samples[0][0] > 1.0
            ):
                self.motion_samples.popleft()
            if len(self.motion_samples) < 2:
                self.motion_ready = False
            else:
                oldest = self.motion_samples[0]
                span = now - oldest[0]
                if span < 0.7:
                    self.motion_ready = False
                else:
                    distance = math.hypot(
                        sample[1] - oldest[1],
                        sample[2] - oldest[2],
                    )
                    yaw_change = abs(
                        wrap_angle(sample[3] - oldest[3])
                    )
                    self.is_moving = odometry_motion_active(
                        distance,
                        yaw_change,
                        span,
                        self.is_moving,
                    )
                    self.motion_ready = True
                    if self.is_moving:
                        self.stable_since = 0.0
                    elif self.stable_since <= 0.0:
                        self.stable_since = now
            stale_panorama_target = bool(
                self.is_moving
                and (
                    getattr(self, "detected_target", None) is not None
                    or getattr(
                        self,
                        "panorama_detected_box",
                        None,
                    )
                    is not None
                )
            )
        if stale_panorama_target:
            self.clear_detected_target()
            self.get_logger().info(
                "Robot motion started; cleared stale panorama target box"
            )
        if trajectory_entry is not None:
            self.render_hsgm_view()

    def imu_yaw_callback(self, message):
        with self.lock:
            self.latest_imu_yaw = float(message.data)
            self.last_imu_yaw_monotonic = time.monotonic()

    def rear_clearance(self):
        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            return None
        frame = cloud_header.frame_id or self.args.distance_frame
        if frame not in ("body", "base", self.args.distance_frame):
            return None
        try:
            points = np.asarray(
                list(
                    point_cloud2.read_points(
                        cloud,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            self.get_logger().warning(
                "cannot inspect rear LiDAR clearance: %s" % exc
            )
            return None
        if points.ndim != 2 or points.shape[0] < 20:
            return None
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        ground_z = float(np.percentile(z, 5))
        cone = (
            (x < -0.45)
            & (x >= -self.args.rear_scan_range)
            & (np.abs(y) <= 0.16 + 0.12 * np.abs(x))
            & (z > ground_z + 0.15)
        )
        count = int(np.count_nonzero(cone))
        if count < 3:
            return {
                "distance_m": round(self.args.rear_scan_range, 3),
                "points": count,
                "frame": frame,
                "source": "clear",
            }
        distances = np.hypot(x[cone], y[cone])
        return {
            "distance_m": round(float(np.min(distances)), 3),
            "points": count,
            "frame": frame,
            "source": "lidar_rear_cone",
        }

    def front_clearance(self):
        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            return None
        frame = cloud_header.frame_id or self.args.distance_frame
        if frame not in ("body", "base", self.args.distance_frame):
            return None
        try:
            points = np.asarray(
                list(
                    point_cloud2.read_points(
                        cloud,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            self.get_logger().warning(
                "cannot inspect front LiDAR clearance: %s" % exc
            )
            return None
        if points.ndim != 2 or points.shape[0] < 20:
            return None
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        ground_z = float(np.percentile(z, 5))
        cone = (
            (x > 0.45)
            & (x <= self.args.front_scan_range)
            & (np.abs(y) <= 0.25 + 0.18 * x)
            & (z > ground_z + 0.15)
        )
        count = int(np.count_nonzero(cone))
        if count < 3:
            return {
                "distance_m": round(self.args.front_scan_range, 3),
                "points": count,
                "frame": frame,
                "source": "clear",
            }
        return {
            "distance_m": round(float(np.min(x[cone])), 3),
            "points": count,
            "frame": frame,
            "source": "lidar_front_cone",
        }

    def current_yaw(self):
        now = time.monotonic()
        with self.lock:
            imu_yaw = self.latest_imu_yaw
            imu_age = now - self.last_imu_yaw_monotonic
            odom = self.latest_odom
            odom_age = now - self.last_odom_monotonic
        if imu_yaw is not None and imu_age <= 0.3:
            return wrap_angle(imu_yaw)
        if odom is not None and odom_age <= 0.5:
            return yaw_from_quaternion(
                odom.pose.pose.orientation
            )
        try:
            transform, _ = self.lookup_transform(
                self.args.distance_frame, Time()
            )
            return yaw_from_quaternion(transform.transform.rotation)
        except Exception as exc:
            self.get_logger().warning(
                "cannot read base yaw for approved rotation: %s" % exc
            )
            return None

    def publish_rotation_command(self, angular_z):
        command = Twist()
        command.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(command)

    def publish_execution_pause(self, paused):
        message = Bool()
        message.data = bool(paused)
        self.execution_pause_pub.publish(message)

    def start_rotation(self, angle_deg):
        if not self.args.drive:
            return False, "drive mode is disabled"
        with self.lock:
            if self.rotation_active or self.backup_active:
                return False, "another recovery motion is active"
        yaw = self.current_yaw()
        if yaw is None:
            return False, "base yaw is unavailable"
        try:
            requested = float(angle_deg)
        except (TypeError, ValueError):
            return False, "rotation angle is invalid"
        if not math.isfinite(requested) or abs(requested) < 1e-6:
            return False, "rotation angle is zero"
        requested = max(
            -self.args.max_rotate_deg,
            min(self.args.max_rotate_deg, requested),
        )
        if abs(requested) < self.args.min_rotate_deg:
            requested = math.copysign(
                self.args.min_rotate_deg, requested
            )
        control_requested = requested
        if requested > 0.0:
            control_requested += self.args.rotate_left_compensation_deg
        else:
            control_requested -= self.args.rotate_right_compensation_deg
        control_requested = max(
            -self.args.max_rotate_deg,
            min(self.args.max_rotate_deg, control_requested),
        )

        now = time.monotonic()
        self.publish_execution_pause(True)
        with self.lock:
            self.rotation_active = True
            self.rotation_start_yaw = yaw
            self.rotation_requested_rad = math.radians(
                control_requested
            )
            self.rotation_target_yaw = wrap_angle(
                yaw + math.radians(control_requested)
            )
            self.rotation_started_at = now
            self.rotation_deadline = (
                now
                + abs(math.radians(control_requested))
                / max(self.args.rotate_rate, 0.05)
                + 3.0
            )
            self.rotation_resume_at = 0.0
            self.pending_rotation = None
        self.clear_detected_target()
        self.publish_rotation_command(0.0)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "rotate",
                        "rotation_started": True,
                        "rotate_deg": round(requested, 2),
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.get_logger().info(
            "Approved rotation started: %+.1f deg" % requested
        )
        return True, None

    def rotation_tick(self):
        with self.lock:
            active = self.rotation_active
            target = self.rotation_target_yaw
            deadline = self.rotation_deadline
            start_yaw = self.rotation_start_yaw
            requested_rad = self.rotation_requested_rad
        if not active or target is None:
            return
        now = time.monotonic()
        yaw = self.current_yaw()
        if yaw is None:
            self.finish_rotation(False, "base yaw became unavailable")
            return

        error = wrap_angle(target - yaw)
        tolerance = math.radians(self.args.rotate_tolerance_deg)
        if abs(error) <= tolerance:
            actual = math.degrees(wrap_angle(yaw - start_yaw))
            self.finish_rotation(
                True,
                "rotation target reached at %.1f deg" % actual,
            )
            return
        if now >= deadline:
            actual_rad = wrap_angle(yaw - start_yaw)
            moved_enough = (
                actual_rad * requested_rad > 0.0
                and abs(actual_rad) >= 0.5 * abs(requested_rad)
            )
            self.finish_rotation(
                moved_enough,
                "rotation deadline at %.1f deg"
                % math.degrees(actual_rad),
            )
            return
        slow_window = math.radians(self.args.rotate_slow_window_deg)
        slow_phase = abs(error) <= slow_window
        rate_limit = (
            self.args.rotate_slow_rate
            if slow_phase
            else self.args.rotate_rate
        )
        command = max(
            -rate_limit,
            min(
                rate_limit,
                self.args.rotate_position_gain * error,
            ),
        )
        min_command = (
            self.args.rotate_slow_min_command
            if slow_phase
            else self.args.rotate_min_command
        )
        if abs(command) < min_command:
            command = math.copysign(
                min_command, error
            )
        self.publish_rotation_command(command)

    def finish_rotation(self, completed, reason):
        with self.lock:
            if not self.rotation_active:
                return
            self.rotation_active = False
            self.rotation_start_yaw = 0.0
            self.rotation_requested_rad = 0.0
            self.rotation_target_yaw = None
            self.rotation_resume_at = (
                time.monotonic() + self.args.rotation_settle
            )
            self.last_query_at = 0.0
            self.pending_rotation = None
        for _ in range(3):
            self.publish_rotation_command(0.0)
        self.publish_execution_pause(False)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "rotate_done"
                        if completed
                        else "rotate_failed",
                        "rotation_complete": bool(completed),
                        "rotation_reason": reason,
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.get_logger().info(
            "Approved rotation finished: %s; re-querying VLM" % reason
        )

    def publish_backup_command(self, linear_x, angular_z=0.0):
        command = Twist()
        command.linear.x = float(linear_x)
        command.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(command)

    def propose_backup(
        self, distance=None, source="manual", reason="", announce=True
    ):
        if not self.args.drive:
            return False, "drive mode is disabled"
        with self.lock:
            if self.backup_active:
                return False, "a backup is already active"
            if self.rotation_active:
                return False, "wait for the current rotation"
            odom = self.latest_odom
        if odom is None:
            return False, "odometry is unavailable"
        yaw = self.current_yaw()
        if yaw is None:
            return False, "base yaw is unavailable"
        rear = self.rear_clearance()
        if rear is None:
            return False, "rear LiDAR clearance is unavailable"
        rear_distance = float(rear["distance_m"])
        usable = max(
            0.0, rear_distance - self.args.backup_rear_margin
        )
        raw_requested = (
            self.args.backup_distance
            if distance is None
            else float(distance)
        )
        requested = min(raw_requested, usable)
        if requested < self.args.backup_min_distance:
            return False, "后面的空间太小，无法计算出有效后退距离"
        with self.lock:
            self.pending_backup = {
                "backup_distance_m": round(requested, 3),
                "backup_requested_m": round(raw_requested, 3),
                "backup_rear_clearance_m": round(rear_distance, 3),
                "backup_source": source,
                "reason": reason,
            }
            self.locked_result = None
            self.pending_rotation = None
            self.goal_published = False
            self.last_query_at = 0.0
        self.publish_rotation_command(0.0)
        self.publish_backup_command(0.0)
        if announce:
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "walkable": False,
                            "action": "backup",
                            "backup_approval_required": True,
                            "backup_distance_m": round(requested, 3),
                            "backup_requested_m": round(raw_requested, 3),
                            "backup_rear_clearance_m": round(
                                rear_distance, 3
                            ),
                            "backup_source": source,
                            "reason": reason,
                            "approval_required": True,
                        },
                        ensure_ascii=False,
                    )
                )
            )
        self.get_logger().info(
            "Backup proposal from %s: requested %.2f m, %.2f m available "
            "(rear clearance %.2f m); waiting for approval"
            % (source, raw_requested, requested, rear_distance)
        )
        return True, None

    def start_backup(self, distance=None, source="manual", reason=""):
        if not self.args.drive:
            return False, "drive mode is disabled"
        with self.lock:
            if self.backup_active:
                return False, "a backup is already active"
            if self.rotation_active:
                return False, "wait for the current rotation"
            odom = self.latest_odom
        if odom is None:
            return False, "odometry is unavailable"
        yaw = self.current_yaw()
        if yaw is None:
            return False, "base yaw is unavailable"
        rear = self.rear_clearance()
        if rear is None:
            return False, "rear LiDAR clearance is unavailable"
        rear_distance = float(rear["distance_m"])
        usable = rear_distance - self.args.backup_rear_margin
        raw_requested = (
            self.args.backup_distance
            if distance is None
            else float(distance)
        )
        requested = min(raw_requested, usable)
        if requested < self.args.backup_min_distance:
            return False, "not enough clear space behind the robot"

        self.publish_execution_pause(True)
        position = odom.pose.pose.position
        now = time.monotonic()
        with self.lock:
            self.backup_active = True
            self.backup_start_x = float(position.x)
            self.backup_start_y = float(position.y)
            self.backup_start_yaw = yaw
            self.backup_target_distance = requested
            self.backup_travel = 0.0
            self.backup_deadline = (
                now
                + requested / max(self.args.backup_speed, 0.03)
                + 3.0
            )
            self.locked_result = None
            self.pending_rotation = None
            self.pending_backup = None
            self.goal_published = False
            self.last_query_at = 0.0
        self.clear_detected_target()
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        self.marker_pub.publish(markers)
        self.publish_rotation_command(0.0)
        self.publish_backup_command(0.0)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "backup",
                        "backup_started": True,
                        "backup_distance_m": round(requested, 3),
                        "backup_requested_m": round(raw_requested, 3),
                        "backup_rear_clearance_m": round(
                            rear_distance, 3
                        ),
                        "backup_source": source,
                        "reason": reason,
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.get_logger().info(
            "Recovery backup started from %s: requested %.2f m, executing "
            "%.2f m (rear clearance %.2f m)"
            % (source, raw_requested, requested, rear_distance)
        )
        return True, None

    def backup_tick(self):
        with self.lock:
            active = self.backup_active
            start_x = self.backup_start_x
            start_y = self.backup_start_y
            start_yaw = self.backup_start_yaw
            target_distance = self.backup_target_distance
            deadline = self.backup_deadline
            odom = self.latest_odom
        if not active:
            return
        if odom is None:
            self.finish_backup(False, "odometry unavailable")
            return
        yaw = self.current_yaw()
        if yaw is None:
            self.finish_backup(False, "base yaw unavailable")
            return
        position = odom.pose.pose.position
        travel = (
            (float(position.x) - start_x) * math.cos(start_yaw)
            + (float(position.y) - start_y) * math.sin(start_yaw)
        )
        travel = max(0.0, -travel)
        with self.lock:
            self.backup_travel = travel
        stop_lead = min(
            self.args.backup_stop_lead,
            0.5 * target_distance,
        )
        if travel >= max(0.0, target_distance - stop_lead):
            self.finish_backup(True, "target distance reached")
            return
        if time.monotonic() >= deadline:
            self.finish_backup(
                False,
                "backup timeout after %.3f m" % travel,
            )
            return
        rear = self.rear_clearance()
        if (
            rear is not None
            and float(rear["distance_m"])
            <= self.args.backup_rear_margin
        ):
            self.finish_backup(False, "rear obstacle too close")
            return
        yaw_error = wrap_angle(start_yaw - yaw)
        yaw_command = 0.0
        if abs(yaw_error) > math.radians(2.0):
            yaw_command = max(-0.08, min(0.08, 1.2 * yaw_error))
        self.publish_backup_command(
            -self.args.backup_speed, yaw_command
        )

    def finish_backup(self, completed, reason):
        with self.lock:
            if not self.backup_active:
                return
            traveled = self.backup_travel
            self.backup_active = False
            self.backup_target_distance = 0.0
            self.backup_travel = 0.0
            self.backup_deadline = 0.0
            self.rotation_resume_at = (
                time.monotonic() + self.args.rotation_settle
            )
            self.last_query_at = 0.0
        for _ in range(3):
            self.publish_backup_command(0.0)
        self.publish_execution_pause(False)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "backup_done"
                        if completed
                        else "backup_failed",
                        "backup_complete": bool(completed),
                        "backup_result": reason,
                        "backup_travel_m": round(traveled, 3),
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        if completed:
            self.get_logger().info(
                "Manual recovery backup complete: %.3f m; re-querying VLM"
                % traveled
            )
        else:
            self.get_logger().warning(
                "Manual recovery backup stopped after %.3f m: %s"
                % (traveled, reason)
            )

    def motion_state(self):
        now = time.monotonic()
        with self.lock:
            if (
                self.last_odom_monotonic <= 0.0
                or now - self.last_odom_monotonic > 0.5
            ):
                return "unknown", 0.0
            if not self.motion_ready:
                return "settling", 0.0
            if self.is_moving:
                return "moving", 0.0
            stable_for = (
                0.0
                if self.stable_since <= 0.0
                else now - self.stable_since
            )
            return "stationary", stable_for

    def publish_auto_status(self, force=False):
        motion, stable_for = self.motion_state()
        now = time.monotonic()
        with self.lock:
            if not force and now - self.auto_last_publish < 0.5:
                return
            self.auto_last_publish = now
            mission_distance = 0.0
            mission_yaw_deg = 0.0
            if (
                self.mission_start_pose is not None
                and self.latest_odom is not None
            ):
                position = self.latest_odom.pose.pose.position
                current_yaw = yaw_from_quaternion(
                    self.latest_odom.pose.pose.orientation
                )
                mission_distance = math.hypot(
                    float(position.x) - self.mission_start_pose[0],
                    float(position.y) - self.mission_start_pose[1],
                )
                mission_yaw_deg = math.degrees(
                    wrap_angle(
                        current_yaw - self.mission_start_pose[2]
                    )
                )
            current_subtask = (
                self.instruction_tasks[self.subtask_index]
                if 0 <= self.subtask_index < len(self.instruction_tasks)
                else None
            )
            data = {
                "ok": True,
                "auto_active": self.auto_active,
                "auto_phase": self.auto_phase,
                "auto_stop_requested": self.auto_stop_requested,
                "auto_cycle": self.auto_cycle,
                "auto_action": self.auto_action,
                "auto_message": self.auto_message,
                "motion_state": motion,
                "motion_stable_s": round(stable_for, 2),
                "navigation_instruction": self.navigation_instruction,
                "navigation_guided": bool(self.navigation_instruction),
                "mission_complete": self.mission_completed,
                "mission_distance_m": round(mission_distance, 3),
                "mission_yaw_deg": round(mission_yaw_deg, 2),
                "subtask_index": self.subtask_index,
                "subtask_count": len(self.instruction_tasks),
                "current_subtask": (
                    "" if current_subtask is None
                    else current_subtask.get("task", "")
                ),
                "current_subtask_success": (
                    "" if current_subtask is None
                    else current_subtask.get("success", "")
                ),
                "subtask_verification_busy": (
                    self.subtask_verification_busy
                ),
                "last_subtask_result": self.last_subtask_result,
                "front_clearance_m": (
                    None
                    if self.last_subtask_front_clearance is None
                    else round(self.last_subtask_front_clearance, 3)
                ),
                "front_wall_stop_distance_m": (
                    self.args.front_wall_stop_distance
                ),
                "front_min_safe_distance_m": (
                    self.args.front_min_safe_distance
                ),
                "front_too_close": (
                    self.last_subtask_front_clearance is not None
                    and self.last_subtask_front_clearance
                    < self.args.front_min_safe_distance
                ),
                "selection_mode": self.selection_mode,
                "candidate_history_filter": dict(
                    getattr(
                        self,
                        "last_candidate_history_filter",
                        {},
                    )
                ),
            }
        self.auto_status_pub.publish(
            String(data=json.dumps(data, ensure_ascii=False))
        )

    def clear_selection_state(self):
        with self.lock:
            had_candidate = self.locked_result is not None
            self.locked_result = None
            self.pending_rotation = None
            self.pending_backup = None
            self.goal_published = False
            self.last_query_at = 0.0
            self.rotation_active = False
            self.rotation_start_yaw = 0.0
            self.rotation_requested_rad = 0.0
            self.rotation_target_yaw = None
            self.backup_active = False
            self._reset_bev_global_route_locked()
            self.mission_completed = False
            self.bev_display_target = None
            self.hsgm_display_target = None
            self.selected_panorama_target = None
        self.publish_rotation_command(0.0)
        self.publish_backup_command(0.0)
        self.publish_execution_pause(False)
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        self.marker_pub.publish(markers)
        return had_candidate

    def _reset_bev_global_route_locked(self):
        route = getattr(
            self,
            "bev_global_route_queue",
            None,
        )
        if route is not None:
            route.clear()
        self.bev_global_route_total = 0
        self.bev_global_route_index = 0

    def start_auto_mode(self, instruction="", subtasks=None):
        if not self.args.drive:
            self.get_logger().warning(
                "Auto execution ignored: drive mode is disabled"
            )
            return
        instruction = " ".join(str(instruction or "").split())[:240]
        subtasks = [
            dict(task) for task in (subtasks or [])
        ]
        with self.lock:
            if self.auto_active:
                self.auto_message = "自动执行已在运行"
            else:
                self.navigation_instruction = instruction
                self.mission_completed = False
                self.instruction_tasks = subtasks
                self.instruction_tasks_instruction = (
                    instruction if subtasks else ""
                )
                self.subtask_index = 0 if subtasks else -1
                self.subtask_verification_busy = False
                self.last_subtask_result = ""
                self.last_subtask_front_clearance = None
                if instruction and self.latest_odom is not None:
                    position = self.latest_odom.pose.pose.position
                    self.mission_start_pose = (
                        float(position.x),
                        float(position.y),
                        yaw_from_quaternion(
                            self.latest_odom.pose.pose.orientation
                        ),
                    )
                else:
                    self.mission_start_pose = None
                self.subtask_start_pose = self.mission_start_pose
                self.auto_active = True
                self.auto_phase = "waiting_still"
                self.auto_stop_requested = False
                self.auto_action_started_at = 0.0
                self.auto_action = "none"
                self.auto_cycle = 0
                self._reset_bev_global_route_locked()
                self.auto_message = (
                    "自主导航已启动：子任务 1/%d，等待机械狗停稳"
                    % len(subtasks)
                    if subtasks
                    else (
                        "无需拆分子任务，"
                        "将直接按完整指令自主导航，等待机械狗停稳"
                        if instruction
                        else "自动执行已启动，等待机械狗停稳"
                    )
                )
        self.publish_auto_status(force=True)
        if instruction:
            self.get_logger().info(
                "Natural-language navigation started: %s" % instruction
            )
        else:
            self.get_logger().info("Auto execution started")

    def request_auto_stop(self):
        now = time.monotonic()
        stop_now = False
        stop_message = None
        with self.lock:
            if not self.auto_active:
                self.auto_message = "自动执行未启动"
            elif self.auto_stop_requested:
                self.auto_message = "正在等待当前动作完成后结束"
            else:
                self.auto_stop_requested = True
                if self.auto_phase == "waiting_still":
                    stop_now = True
                    stop_message = "自动执行已结束"
                    self.auto_message = stop_message
                elif self.auto_phase == "selecting" and not self.busy:
                    stop_now = True
                    stop_message = "自动执行已结束（本次选点未执行）"
                    self.auto_message = stop_message
                else:
                    self.auto_message = (
                        "已请求结束，当前动作完成并停稳后停止"
                    )
        if stop_now:
            self.finish_auto(stop_message)
        else:
            self.publish_auto_status(force=True)
        self.get_logger().info(
            "Auto stop requested at %.2f s" % now
        )

    def task_cancel_callback(self, message):
        if message and message.data:
            self.cancel_all_tasks()

    def cancel_all_tasks(self, reason="用户结束当前任务"):
        """Invalidate every current VLM task and issue an immediate stop."""
        with self.lock:
            self.task_generation = int(
                getattr(self, "task_generation", 0)
            ) + 1
            self.busy = False
            self.selection_requested = False
            self.locked_result = None
            self.pending_rotation = None
            self.pending_backup = None
            self.goal_published = False
            self.rotation_active = False
            self.rotation_target_yaw = None
            self.backup_active = False
            self.rotation_resume_at = 0.0
            self._reset_bev_global_route_locked()
            self.auto_active = False
            self.auto_phase = "idle"
            self.auto_stop_requested = False
            self.auto_action_started_at = 0.0
            self.auto_action = "none"
            self.auto_message = "当前任务已结束"
            self.navigation_instruction = ""
            self.mission_completed = False
            self.mission_start_pose = None
            self.instruction_tasks = []
            self.instruction_tasks_instruction = ""
            self.instruction_decomposition_required = None
            self.instruction_decomposition_reason = ""
            self.instruction_decomposition_instruction = ""
            self.decomposition_busy = False
            self.subtask_index = -1
            self.subtask_start_pose = None
            self.subtask_verification_busy = False
            self.last_subtask_result = ""
            self.last_subtask_front_clearance = None
            self.auto_last_publish = 0.0
            generation = self.task_generation

        # Existing recovery actions publish directly to /cmd_vel.  Clear both
        # execution paths, release the closed-loop controller pause, and send
        # repeated zero commands through the normal safety bridge.
        self.clear_selection_state()
        self.clear_detected_target()
        self.clear_object_search_map_display()
        for _ in range(3):
            self.publish_rotation_command(0.0)
            self.publish_backup_command(0.0)
        self.publish_execution_pause(False)

        self.publish_auto_status(force=True)
        self.publish_instruction_tasks(
            {
                "ok": True,
                "cancelled": True,
                "busy": False,
                "instruction": "",
                "subtasks": [],
            }
        )
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "goal_publishing": False,
                        "approval_required": False,
                        "task_cancelled": True,
                        "message": reason,
                        "task_generation": generation,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.get_logger().info(
            "All VLM tasks cancelled: %s (generation %d)"
            % (reason, generation)
        )

    def start_auto_selection(self):
        had_candidate = self.clear_selection_state()
        with self.lock:
            self.auto_cycle += 1
            self.auto_phase = "selecting"
            self.auto_action = "none"
            self.auto_action_started_at = 0.0
            current_subtask = (
                self.instruction_tasks[self.subtask_index]
                if 0 <= self.subtask_index < len(self.instruction_tasks)
                else None
            )
            self.auto_message = (
                "子任务 %d/%d：正在规划下一步"
                % (
                    self.subtask_index + 1,
                    len(self.instruction_tasks),
                )
                if current_subtask is not None
                else (
                    (
                        "第 %d 轮：正在按指令规划下一中间点"
                        if self.navigation_instruction
                        else "第 %d 轮：正在让 VLM 重新选点"
                    )
                    % self.auto_cycle
                )
            )
            self.last_query_at = 0.0
            self.selection_requested = True
        self.publish_auto_status(force=True)
        self.get_logger().info(
            "Auto cycle %d: requesting a new VLM target "
            "(previous candidate=%s)"
            % (self.auto_cycle, had_candidate)
        )

    def finish_auto(self, message, failed=False, completed=False):
        with self.lock:
            self.auto_active = False
            self.auto_phase = "idle"
            self.auto_stop_requested = False
            self.auto_action_started_at = 0.0
            self.auto_action = "none"
            self.auto_message = message
            self.mission_completed = bool(completed)
            self._reset_bev_global_route_locked()
        self.publish_auto_status(force=True)
        if failed:
            self.get_logger().warning("Auto execution stopped: %s" % message)
        else:
            self.get_logger().info("Auto execution finished: %s" % message)

    def auto_approve_result(self, result):
        with self.lock:
            if (
                not self.auto_active
                or self.auto_phase != "selecting"
                or self.auto_stop_requested
            ):
                return False
        action = str(result.get("action", "none")).strip().lower()
        self.approval_callback(String(data="approve"))
        with self.lock:
            started = (
                self.goal_published
                or self.rotation_active
                or self.backup_active
            )
            if started:
                self.auto_action = (
                    action
                    if action in ("rotate", "backup")
                    else "goal"
                )
                self.auto_action_started_at = time.monotonic()
                self.auto_phase = "waiting_motion"
                self.auto_message = {
                    "rotate": "自动执行：正在旋转",
                    "backup": "自动执行：正在后退",
                    "goal": "自动执行：目标已发送，等待机械狗移动",
                }[self.auto_action]
        self.publish_auto_status(force=True)
        return started

    def mark_latest_goal_reached(self):
        """Mark the latest approved goal once the dog actually stopped near it."""
        with self.lock:
            memory = getattr(self, "spatial_memory", [])
            if not memory:
                return None
            entry = dict(memory[-1])
            if entry.get("reached") is True:
                return entry
            odom = self.latest_odom
        if odom is None:
            return None
        position = odom.pose.pose.position
        try:
            distance = math.hypot(
                float(position.x) - float(entry["world_x"]),
                float(position.y) - float(entry["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        radius = float(
            getattr(
                self.args,
                "agent_goal_reached_radius_m",
                0.75,
            )
        )
        if distance > radius:
            return None
        with self.lock:
            if not self.spatial_memory:
                return None
            current = self.spatial_memory[-1]
            if int(current.get("sequence", 0)) != int(
                entry.get("sequence", 0)
            ):
                return current
            current["reached"] = True
            current["reached_at"] = round(time.time(), 6)
            current["reached_distance_m"] = round(distance, 3)
            reached = dict(current)
        self.get_logger().info(
            "Spatial-memory goal #%s reached within %.3f m"
            % (
                reached.get("sequence", "?"),
                distance,
            )
        )
        return reached

    def auto_tick(self):
        with self.lock:
            if not self.auto_active:
                return
            phase = self.auto_phase
            stop_requested = self.auto_stop_requested
            busy = self.busy
            action = self.auto_action
            started_at = self.auto_action_started_at
            rotation_active = self.rotation_active
            backup_active = self.backup_active
        motion, stable_for = self.motion_state()
        now = time.monotonic()

        if phase == "waiting_still":
            if stop_requested:
                self.finish_auto("自动执行已结束")
                return
            if (
                motion == "stationary"
                and stable_for >= 0.8
                and not busy
            ):
                self.start_auto_selection()
                return
        elif phase == "selecting":
            if stop_requested and not busy:
                self.finish_auto("自动执行已结束（本次选点未执行）")
                return
        elif phase == "waiting_motion":
            if motion == "moving":
                with self.lock:
                    self.auto_phase = "waiting_stop"
                    self.auto_message = (
                        "自动执行：动作进行中，等待机械狗停稳"
                    )
                self.publish_auto_status(force=True)
            else:
                action_finished = (
                    now - started_at >= 0.5
                    and (
                        (action == "rotate" and not rotation_active)
                        or (action == "backup" and not backup_active)
                    )
                )
                if action_finished:
                    if stop_requested:
                        self.finish_auto(
                            "当前动作已完成，自动执行结束"
                        )
                        return
                    with self.lock:
                        self.auto_phase = "waiting_still"
                        self.auto_message = (
                            "自动执行：动作完成，等待重新选点"
                        )
                    self.publish_auto_status(force=True)
                elif now - started_at > 20.0:
                    self.finish_auto(
                        "动作启动超时，自动执行已停止",
                        failed=True,
                    )
                    return
        elif phase == "waiting_stop":
            if motion == "stationary" and stable_for >= 1.2:
                if (
                    action == "goal"
                    and not stop_requested
                    and self.continue_bev_global_route()
                ):
                    return
                if action == "goal":
                    self.mark_latest_goal_reached()
                if stop_requested:
                    self.finish_auto("当前动作已完成，自动执行结束")
                    return
                with self.lock:
                    has_subtask = (
                        0 <= self.subtask_index
                        < len(self.instruction_tasks)
                    )
                if has_subtask:
                    self.start_subtask_verification()
                    return
                with self.lock:
                    self.auto_phase = "waiting_still"
                    self.auto_message = (
                        "自动执行：已停稳，准备下一轮选点"
                    )
                self.publish_auto_status(force=True)
        elif phase == "verifying_subtask":
            if stop_requested and not self.subtask_verification_busy:
                self.finish_auto("当前动作已完成，自动执行结束")
                return

        self.publish_auto_status()

    def start_subtask_verification(self):
        with self.lock:
            if not self.auto_active or self.subtask_verification_busy:
                return
            if not 0 <= self.subtask_index < len(self.instruction_tasks):
                return
            subtask = dict(
                self.instruction_tasks[self.subtask_index]
            )
            index = self.subtask_index
            count = len(self.instruction_tasks)
            generation = self.task_generation
            self.subtask_verification_busy = True
            self.busy = True
            self.auto_phase = "verifying_subtask"
            self.auto_message = (
                "子任务 %d/%d：停稳后正在判定是否完成"
                % (index + 1, count)
            )
        self.publish_auto_status(force=True)
        self.get_logger().info(
            "Verifying subtask %d/%d: %s"
            % (index + 1, count, subtask.get("task", ""))
        )
        threading.Thread(
            target=self.subtask_verification_worker,
            args=(index, subtask, generation),
            name="vlm-subtask-verification",
            daemon=True,
        ).start()

    def subtask_verification_worker(self, index, subtask, generation):
        verification = None
        error = None
        try:
            verification = self.verify_subtask_completion(
                index,
                subtask,
            )
        except Exception as exc:
            error = str(exc)
            verification = {
                "completed": False,
                "confidence": 0.0,
                "reason": "判定失败：%s" % error,
            }
            self.get_logger().warning(
                "Subtask verification failed: %s" % error
            )

        action = "continue"
        with self.lock:
            if generation != self.task_generation:
                return
            front_clearance = verification.get("front_clearance")
            self.last_subtask_front_clearance = (
                float(front_clearance["distance_m"])
                if isinstance(front_clearance, dict)
                and "distance_m" in front_clearance
                else None
            )
            active = (
                self.auto_active
                and self.subtask_index == index
            )
            stop_requested = self.auto_stop_requested
            count = len(self.instruction_tasks)
            if active and verification.get("completed"):
                if 0 <= index < len(self.instruction_tasks):
                    self.instruction_tasks[index]["completed"] = True
                self.last_subtask_result = (
                    "已完成：" + verification.get("reason", "")
                )
                if index + 1 >= count:
                    action = "all_complete"
                else:
                    action = "advance"
                    self.subtask_index = index + 1
                    self.subtask_start_pose = (
                        self._current_pose_locked()
                    )
                    self.last_subtask_result = ""
                    self.last_subtask_front_clearance = None
                    self.auto_phase = "waiting_still"
                    self.auto_message = (
                        "子任务 %d/%d 已完成，开始子任务 %d/%d"
                        % (
                            index + 1,
                            count,
                            index + 2,
                            count,
                        )
                    )
                    self.last_query_at = 0.0
            elif active:
                action = "continue"
                self.last_subtask_result = (
                    "未完成：" + verification.get("reason", "")
                )
                self.auto_phase = "waiting_still"
                self.auto_message = (
                    "子任务 %d/%d 未完成，继续规划"
                    % (index + 1, count)
                )
                self.last_query_at = 0.0
            if stop_requested:
                action = "stopped"
            self.subtask_verification_busy = False
            self.busy = False

        if action == "all_complete":
            self.finish_auto(
                "所有子任务已完成",
                completed=True,
            )
        elif action == "stopped":
            self.finish_auto("当前动作已完成，自动执行结束")
        elif action == "advance":
            self.publish_auto_status(force=True)
        elif action == "continue":
            self.publish_auto_status(force=True)

    def _current_pose_locked(self):
        if self.latest_odom is None:
            return None
        position = self.latest_odom.pose.pose.position
        return (
            float(position.x),
            float(position.y),
            yaw_from_quaternion(
                self.latest_odom.pose.pose.orientation
            ),
        )

    def verify_subtask_completion(self, index, subtask):
        bev_snapshot = self.snapshot_vlm_bev()
        with self.lock:
            image = (
                None
                if self.latest_image is None
                else self.latest_image.copy()
            )
            header = self.latest_image_header
            instruction = self.navigation_instruction
            subtask_start_pose = self.subtask_start_pose
            latest_odom = self.latest_odom
        semantic_objects = bev_snapshot["semantic_objects"]
        if image is None or header is None:
            raise RuntimeError("front camera image is unavailable")

        distance = 0.0
        yaw_deg = 0.0
        robot_pose = None
        if latest_odom is not None:
            position = latest_odom.pose.pose.position
            current_yaw = yaw_from_quaternion(
                latest_odom.pose.pose.orientation
            )
            robot_pose = (
                float(position.x),
                float(position.y),
                float(current_yaw),
            )
        if subtask_start_pose is not None and latest_odom is not None:
            distance = math.hypot(
                float(position.x) - subtask_start_pose[0],
                float(position.y) - subtask_start_pose[1],
            )
            yaw_deg = math.degrees(
                wrap_angle(current_yaw - subtask_start_pose[2])
            )
        front_clearance = self.front_clearance()
        if front_clearance is None:
            front_distance_text = "不可用"
            front_wall_near = False
            front_too_close = False
        else:
            front_distance_text = "%.2f" % float(
                front_clearance["distance_m"]
            )
            front_wall_near = (
                float(front_clearance["distance_m"])
                <= self.args.front_wall_stop_distance
            )
            front_too_close = (
                float(front_clearance["distance_m"])
                < self.args.front_min_safe_distance
            )

        front = image
        if (
            self.args.vlm_image_width > 0
            and front.shape[1] > self.args.vlm_image_width
        ):
            scale = self.args.vlm_image_width / front.shape[1]
            front = cv2.resize(
                front,
                (
                    self.args.vlm_image_width,
                    max(1, int(round(front.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        front = annotate_temporal_image(
            front,
            "CURRENT_FRONT",
            header.stamp,
            0.0,
        )
        query_images = [
            {
                "label": (
                    "IMAGE 1 CURRENT_FRONT timestamp=%s "
                    "front fisheye camera"
                )
                % format_stamp(header.stamp),
                "jpeg": self._encode_vlm_image(
                    front, self.args.vlm_image_width
                ),
            }
        ]
        global_observations = (
            self.append_autonomous_global_bev_observations(
                query_images,
                bev_snapshot,
                header.stamp,
                hsgm_candidates=bev_snapshot.get("candidates") or [],
                panorama_candidates=[],
                robot_pose=robot_pose,
            )
        )
        panorama_rule, _ = self.append_vlm_panorama(
            query_images,
            header.stamp,
        )
        panorama_rule = (
            "当前实时全景是 IMAGE %d，用于核验当前实际可见目标、"
            "方向与近景遮挡；几何图和语义图用于判断全局道路、位置"
            "与历史语义，三者必须相互支持后才能判定完成。\n"
            % global_observations["panorama_number"]
        )
        bev_rule = (
            "判定分工：路口、拐角、走廊尽头、分叉和可停靠空间必须"
            "依据几何全局 BEV；饮水机、门、桌椅、人员等类别及全局"
            "位置必须对照几何-语义全局 BEV 的 S# 标签；当前外观、"
            "朝向和最近距离必须由实时全景与前置近景确认。全局图显示"
            "历史语义和结构，但若与当前全景中明确可见的遮挡冲突，"
            "不得忽略当前实际障碍。"
            + panorama_rule
        )
        semantic_block = self.hsgm_semantic_prompt_block(
            semantic_objects
        )
        count = len(self.instruction_tasks)
        prompt = (
            "下面按顺序附上图像：CURRENT_FRONT 是机械狗当前前置相机画面，"
            "随后依次是几何全局 BEV、几何-语义全局 BEV 和实时 360 度"
            "全景。\n%s\n"
            "用户完整导航指令：%s\n"
            "当前子任务 %d/%d：%s\n"
            "本子任务完成条件：%s\n"
            "自本子任务开始已移动 %.2f 米，净旋转 %+.1f 度。\n"
            "机器人当前已停稳：true（只有停稳后才会进入本判定）。\n"
            "前方雷达最近正面障碍/墙壁距离：%s 米；"
            "室内近墙阈值：%.2f 米；front_wall_near=%s；"
            "最小安全距离：%.2f 米；front_too_close=%s。\n"
            "距离语义：front_wall_near 表示已经接近障碍物，是停靠完成的"
            "正向证据，不是失败原因。距离在%.2f到%.2f米之间表示已经靠近"
            "但仍保持安全距离。只有 front_too_close=true 才表示过近危险；"
            "若 front_too_close=true，不应判定为安全停靠完成。"
            "%s"
            "当完成条件包含“接近墙壁、走到尽头、在墙前停下”时，"
            "若 front_wall_near=true、front_too_close=false 且机器人已"
            "停稳，应判定为已完成，可结合 BEV 的断头或端点结构确认；"
            "如果完成条件只是“走到路口后停下”，BEV 已清楚"
            "显示交汇、分叉或转向结构且机器人已停稳，即使没有近墙也可以"
            "判定完成。不得把下一子任务是否完成作为当前条件。"
            "请判断当前子任务是否已经完成；不确定时返回 false。"
            "严格只输出JSON："
            '{"completed":false,"front_wall_near":false,'
            '"front_too_close":false,"robot_stopped":true,'
            '"bev_structure_matches":false,"target_object_visible":false,'
            '"confidence":0.8,'
            '"reason":"20字内中文原因"}'
            % (
                global_observations["prompt_block"],
                instruction[:240],
                index + 1,
                count,
                subtask.get("task", ""),
                subtask.get("success", ""),
                distance,
                yaw_deg,
                front_distance_text,
                self.args.front_wall_stop_distance,
                "true" if front_wall_near else "false",
                self.args.front_min_safe_distance,
                "true" if front_too_close else "false",
                self.args.front_min_safe_distance,
                self.args.front_wall_stop_distance,
                bev_rule,
            )
        ) + semantic_block
        decision = query_json(
            self.args,
            prompt,
            query_images,
            max_tokens=256,
        )
        completed_value = decision.get("completed", False)
        if isinstance(completed_value, str):
            completed = completed_value.strip().lower() in (
                "1",
                "true",
                "yes",
            )
        else:
            completed = bool(completed_value)
        def decision_bool(name):
            value = decision.get(name, False)
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes")
            return bool(value)

        result = {
            "completed": completed,
            "front_wall_near": front_wall_near,
            "front_too_close": front_too_close,
            "robot_stopped": True,
            "bev_structure_matches": decision_bool(
                "bev_structure_matches"
            ),
            "target_object_visible": decision_bool(
                "target_object_visible"
            ),
            "confidence": max(
                0.0,
                min(1.0, float(decision.get("confidence", 0.0))),
            ),
            "reason": str(decision.get("reason", ""))[:100],
            "front_clearance": front_clearance,
        }
        self.get_logger().info(
            "Subtask %d verification: completed=%s front=%.2fm "
            "front_near=%s too_close=%s stopped=%s "
            "bev_match=%s object_visible=%s"
            % (
                index + 1,
                result["completed"],
                (
                    -1.0
                    if front_clearance is None
                    else float(front_clearance["distance_m"])
                ),
                result["front_wall_near"],
                result["front_too_close"],
                result["robot_stopped"],
                result["bev_structure_matches"],
                result["target_object_visible"],
            )
        )
        return result

    def _encode_vlm_image(self, image, width, quality=None):
        encoded = image
        if width > 0 and encoded.shape[1] > width:
            scale = width / encoded.shape[1]
            encoded = cv2.resize(
                encoded,
                (
                    width,
                    max(1, int(round(encoded.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        jpeg_quality = (
            int(self.args.vlm_jpeg_quality)
            if quality is None
            else int(quality)
        )
        ok, buffer = cv2.imencode(
            ".jpg",
            encoded,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                jpeg_quality,
            ],
        )
        if not ok:
            raise RuntimeError("failed to encode VLM image")
        return buffer.tobytes()

    def publish_instruction_tasks(self, payload):
        self.instruction_tasks_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def start_instruction_decomposition(
        self,
        instruction,
        then_start_navigation=False,
    ):
        instruction = " ".join(str(instruction or "").split())[:240]
        if not instruction:
            self.publish_instruction_tasks(
                {
                    "ok": False,
                    "error": "自然语言导航指令为空",
                    "instruction": "",
                    "subtasks": [],
                }
            )
            return
        with self.lock:
            if self.decomposition_busy or self.busy:
                error = "VLM 正在处理其他请求"
            elif self.auto_active:
                error = "请先停止自主导航再分析指令"
            else:
                error = None
                generation = self.task_generation
                self.decomposition_busy = True
                self.busy = True
                self.instruction_tasks = []
                self.instruction_tasks_instruction = instruction
                self.instruction_decomposition_required = None
                self.instruction_decomposition_reason = ""
                self.instruction_decomposition_instruction = instruction
        if error is not None:
            self.publish_instruction_tasks(
                {
                    "ok": False,
                    "error": error,
                    "instruction": instruction,
                    "subtasks": [],
                }
            )
            self.get_logger().warning(
                "Instruction decomposition ignored: %s" % error
            )
            return
        self.publish_instruction_tasks(
            {
                "ok": True,
                "busy": True,
                "instruction": instruction,
                "subtasks": [],
            }
        )
        self.get_logger().info(
            "Judging whether navigation instruction needs decomposition: %s"
            % instruction
        )
        threading.Thread(
            target=self.instruction_decomposition_worker,
            args=(instruction, then_start_navigation, generation),
            name="vlm-instruction-decomposition",
            daemon=True,
        ).start()

    def instruction_decomposition_worker(
        self,
        instruction,
        then_start_navigation,
        generation,
    ):
        try:
            decomposition = self.decompose_instruction(instruction)
            with self.lock:
                if generation != self.task_generation:
                    return
            decomposed = bool(decomposition.get("decompose"))
            tasks = (
                list(decomposition.get("subtasks") or [])
                if decomposed
                else []
            )
            elapsed_ms = decomposition.get("elapsed_ms", 0.0)
            reason = str(decomposition.get("reason", "")).strip()
            with self.lock:
                self.instruction_tasks = tasks
                self.instruction_tasks_instruction = instruction
                self.instruction_decomposition_required = decomposed
                self.instruction_decomposition_reason = reason
                self.instruction_decomposition_instruction = instruction
            self.publish_instruction_tasks(
                {
                    "ok": True,
                    "busy": False,
                    "decompose": decomposed,
                    "instruction": instruction,
                    "subtasks": tasks,
                    "elapsed_ms": elapsed_ms,
                    "reason": reason,
                }
            )
            if decomposed:
                self.get_logger().info(
                    "Instruction decomposed into %d subtasks"
                    % len(tasks)
                )
            else:
                self.get_logger().info(
                    "Instruction needs no decomposition; the Agent will "
                    "use the complete instruction directly"
                )
            if then_start_navigation:
                self.start_auto_mode(
                    instruction=instruction,
                    subtasks=tasks,
                )
        except Exception as exc:
            with self.lock:
                cancelled = generation != self.task_generation
            if cancelled:
                return
            self.publish_instruction_tasks(
                {
                    "ok": False,
                    "busy": False,
                    "instruction": instruction,
                    "subtasks": [],
                    "error": str(exc),
                }
            )
            self.get_logger().warning(
                "Instruction decomposition failed: %s" % exc
            )
        finally:
            with self.lock:
                if generation == self.task_generation:
                    self.decomposition_busy = False
                    self.busy = False

    def decompose_instruction(self, instruction):
        bev_snapshot = self.snapshot_vlm_bev()
        with self.lock:
            image = (
                None
                if self.latest_image is None
                else self.latest_image.copy()
            )
            header = self.latest_image_header
            odom = self.latest_odom
        semantic_objects = bev_snapshot["semantic_objects"]
        if image is None or header is None:
            raise RuntimeError("front camera image is unavailable")
        robot_pose = None
        if odom is not None:
            position = odom.pose.pose.position
            robot_pose = (
                float(position.x),
                float(position.y),
                yaw_from_quaternion(odom.pose.pose.orientation),
            )

        front = annotate_temporal_image(
            cv2.resize(
                image,
                (
                    self.args.vlm_image_width,
                    max(
                        1,
                        int(
                            round(
                                image.shape[0]
                                * self.args.vlm_image_width
                                / image.shape[1]
                            )
                        ),
                    ),
                ),
                interpolation=cv2.INTER_AREA,
            )
            if image.shape[1] > self.args.vlm_image_width
            else image,
            "CURRENT_FRONT",
            header.stamp,
            0.0,
        )
        query_images = [
            {
                "label": (
                    "IMAGE 1 CURRENT_FRONT timestamp=%s "
                    "front fisheye camera"
                )
                % format_stamp(header.stamp),
                "jpeg": self._encode_vlm_image(
                    front, self.args.vlm_image_width
                ),
            }
        ]
        global_observations = (
            self.append_autonomous_global_bev_observations(
                query_images,
                bev_snapshot,
                header.stamp,
                hsgm_candidates=[],
                panorama_candidates=[],
                robot_pose=robot_pose,
            )
        )
        panorama_rule, _ = self.append_vlm_panorama(
            query_images,
            header.stamp,
        )
        panorama_rule = (
            "\n当前实时全景是 IMAGE %d，与 IMAGE %d 是同一世界时刻下"
            "的真实 360 度视觉观测；它用于核对目标外观、当前朝向和"
            "近距离遮挡。\n"
            % (
                global_observations["panorama_number"],
                global_observations["geometry_number"],
            )
        )
        map_roles = (
            "自主导航输入定义：全景相机是当前时刻的 360 度真实视觉；"
            "几何全局 BEV 是跨帧维护的世界坐标可通行、障碍、未知与"
            "历史轨迹；几何-语义全局 BEV 在相同几何上叠加跨帧物体"
            "类别和位置。几何图用于判断道路和全局连通，语义图用于"
            "对应门、设备、椅子等目标，全景图用于确认当前可见事实。"
            "三者不是重复画面，规划时必须相互核验。"
        )
        semantic_block = self.hsgm_semantic_prompt_block(
            semantic_objects
        )
        prompt = (
            "下面按顺序附上图像：CURRENT_FRONT 是机械狗当前前置相机画面，"
            "随后依次提供几何全局 BEV、几何-语义全局 BEV 和当前全景。\n"
            "%s\n%s\n%s\n"
            "用户的长指令是：%s\n"
            "请先判断这条指令是否真的需要分解成多个阶段；本阶段不要"
            "选择运动目标，也不要执行导航。\n"
            "以下情况不要分解：查找、前往或靠近一个具体目标等单一目标，"
            "例如“找到白色的大门”“靠近饮水机”“走到有编号的椅子旁边”。"
            "这类指令应直接由 Agent 根据每一轮的当前画面决定下一步怎么走，"
            "不要为了凑子任务而拆开。\n"
            "只有指令明确包含两个以上不同阶段、目标或空间顺序时才分解，"
            "例如“先去某处，再转弯进入另一区域”“经过门口后继续到走廊"
            "尽头”。分解后保留最少必要步骤，通常为2到6个，每个步骤都必须"
            "是短距离可执行动作或明确中间目标，并给出可观察的完成条件。"
            "必须保持原指令的空间关系、转向关系和最终目的，不得增加用户"
            "没有要求的新目的地。\n"
            "严格只输出JSON。无需分解时："
            '{"decompose":false,"reason":"单一目标，不需要拆分",'
            '"subtasks":[]}。需要分解时：'
            '{"decompose":true,"reason":"包含多个可验证阶段",'
            '"subtasks":[{"id":1,"task":"子任务描述",'
            '"success":"完成条件"}]}'
            % (
                map_roles,
                global_observations["prompt_block"],
                panorama_rule,
                instruction[:240],
            )
        ) + semantic_block
        started = time.monotonic()
        decision = query_json(
            self.args,
            prompt,
            query_images,
            max_tokens=640,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        result = parse_instruction_decomposition(decision)
        result["elapsed_ms"] = round(elapsed_ms, 1)
        return result

    def maybe_query(self):
        with self.lock:
            if (
                not self.args.auto_select
                and not self.selection_requested
            ):
                return
            if self.decomposition_busy:
                return
            if self.mission_completed and not self.auto_active:
                return
            if self.args.lock_target and self.locked_result is not None:
                return
            if self.pending_rotation is not None:
                return
            if self.pending_backup is not None:
                return
        now = time.monotonic()
        with self.lock:
            if (
                self.rotation_active
                or self.backup_active
                or now < self.rotation_resume_at
            ):
                return
        if now - self.last_query_at < self.args.interval:
            return
        with self.lock:
            selection_mode = self.selection_mode
            if (
                self.busy
                or self.latest_image is None
                or (
                    self.latest_bev_image is None
                    and self.latest_hsgm_image is None
                )
                or (
                    selection_mode == "agent"
                    and (
                        self.latest_hsgm_image is None
                        or self.latest_global_bev_image is None
                        or self.latest_global_bev_meta is None
                        or (
                            self.latest_panorama_compressed is None
                            and self.latest_panorama_image is None
                        )
                        or self.latest_odom is None
                    )
                )
                or (
                    selection_mode == "panorama"
                    and self.latest_bev_image is None
                    and self.latest_global_bev_image is None
                )
                or (
                    selection_mode == "fused"
                    and (
                        self.latest_bev_image is None
                        or (
                            self.latest_panorama_compressed is None
                            and self.latest_panorama_image is None
                        )
                        or self.latest_odom is None
                    )
                )
                or self.latest_camera_info is None
                or self.latest_cloud is None
            ):
                return
            image = self.latest_image.copy()
            header = self.latest_image_header
            camera_info = self.latest_camera_info
            generation = self.task_generation
            self.busy = True
            self.last_query_at = now
            self.selection_requested = False
        threading.Thread(
            target=self.query_worker,
            args=(image, header, camera_info, generation),
            name="vlm-pixel-query",
            daemon=True,
        ).start()

    def query_worker(
        self,
        image,
        header,
        camera_info,
        generation,
    ):
        try:
            result = self.query(
                image,
                header,
                camera_info,
                task_generation=generation,
            )
            with self.lock:
                cancelled = generation != self.task_generation
            if cancelled:
                return
            with self.lock:
                guided_mission = bool(self.navigation_instruction)
                auto_selecting = (
                    self.auto_active
                    and self.auto_phase == "selecting"
                )
            if guided_mission and result.get("mission_complete"):
                if auto_selecting:
                    self.finish_auto(
                        "自主导航任务完成",
                        completed=True,
                    )
                else:
                    with self.lock:
                        self.mission_completed = True
                        self.auto_message = "自主导航任务完成"
                    self.publish_auto_status(force=True)
                self.get_logger().info(
                    "Natural-language navigation instruction completed: %s"
                    % result.get("reason", "")
                )
                result["approval_required"] = False
                self.publish_result(result, image, header)
                return
            if (
                self.args.lock_target
                and result.get("ok")
                and result.get("walkable")
                and result.get("target_xyz")
            ):
                result["locked"] = True
                with self.lock:
                    self.locked_result = result
                self.get_logger().info(
                    "VLM floor target locked at %s; use the RViz "
                    "reselect button to select a new target"
                    % (
                        "panorama pixel (%d,%d)"
                        % tuple(result["panorama_pixel"])
                        if result.get("panorama_pixel")
                        else (
                            "front pixel (%d,%d)"
                            % tuple(result["pixel"])
                            if result.get("pixel")
                            else "BEV normalized (%.3f,%.3f)"
                            % tuple(result["bev_pixel_normalized"])
                        )
                    )
                )
                if self.goal_pub is not None:
                    result["approval_required"] = True
                    self.get_logger().info(
                        "Waiting for RViz approval before publishing the goal"
                    )
            elif (
                result.get("action") == "backup"
                and self.goal_pub is not None
            ):
                started, error = self.propose_backup(
                    distance=result.get("backup_requested_m"),
                    source="vlm",
                    reason=result.get("reason", ""),
                    announce=False,
                )
                if started:
                    with self.lock:
                        pending = dict(self.pending_backup)
                    result.update(
                        {
                            "approval_required": True,
                            "backup_approval_required": True,
                            "backup_distance_m": pending[
                                "backup_distance_m"
                            ],
                            "backup_rear_clearance_m": pending[
                                "backup_rear_clearance_m"
                            ],
                            "backup_source": "vlm",
                        }
                    )
                    self.get_logger().info(
                        "VLM requested backup: %.2f m available "
                        "(rear clearance %.2f m); waiting for approval"
                        % (
                            pending["backup_distance_m"],
                            pending["backup_rear_clearance_m"],
                        )
                    )
                else:
                    result.update(
                        {
                            "ok": False,
                            "error": error,
                            "approval_required": False,
                            "backup_started": False,
                        }
                    )
                    self.get_logger().warning(
                        "VLM backup request ignored: %s" % error
                    )
            elif (
                result.get("action") == "rotate"
                and self.goal_pub is not None
            ):
                with self.lock:
                    self.locked_result = None
                    self.pending_rotation = dict(result)
                result["approval_required"] = True
                self.get_logger().info(
                    "No candidate in current view; VLM suggests %+.1f deg. "
                    "Click approval to rotate." % result["rotate_deg"]
                )
            auto_approved = False
            with self.lock:
                auto_selecting = (
                    self.auto_active
                    and self.auto_phase == "selecting"
                )
                auto_stop_requested = self.auto_stop_requested
            if auto_selecting and result.get("approval_required"):
                if auto_stop_requested:
                    self.finish_auto(
                        "自动执行已结束（本次选点未执行）"
                    )
                else:
                    auto_approved = self.auto_approve_result(result)
                    if not auto_approved:
                        self.finish_auto(
                            "自动批准失败，自动执行已停止",
                            failed=True,
                        )
            elif auto_selecting and not result.get("ok"):
                self.finish_auto(
                    "VLM 选点失败，自动执行已停止",
                    failed=True,
                )
            self.publish_result(
                result, image, header, republish=auto_approved
            )
        except Exception as exc:
            with self.lock:
                cancelled = generation != self.task_generation
            if cancelled:
                return
            result = {
                "ok": False,
                "error": str(exc),
                "goal_publishing": False,
                "unix_time": time.time(),
            }
            self.status_pub.publish(
                String(data=json.dumps(result, ensure_ascii=False))
            )
            self.get_logger().warning("VLM pixel query failed: %s" % exc)
            with self.lock:
                auto_selecting = (
                    self.auto_active
                    and self.auto_phase == "selecting"
                )
            if auto_selecting:
                self.finish_auto(
                    "VLM 查询异常，自动执行已停止",
                    failed=True,
                )
        finally:
            with self.lock:
                if generation == self.task_generation:
                    self.busy = False

    def publish_scan_waypoint(self, world_x, world_y):
        goal = PoseStamped()
        goal.header.frame_id = self.args.frame_id
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = float(world_x)
        goal.pose.position.y = float(world_y)
        goal.pose.position.z = 0.0
        goal.pose.orientation.w = 1.0
        self.goal_pub.publish(goal)
        return goal

    def continue_bev_global_route(self):
        """Publish the next waypoint from the current BEV A* route."""
        with self.lock:
            if not self.bev_global_route_queue:
                return False
            world_x, world_y = self.bev_global_route_queue.popleft()
            self.bev_global_route_index += 1
            index = self.bev_global_route_index
            total = self.bev_global_route_total
            self.auto_action = "goal"
            self.auto_action_started_at = time.monotonic()
            self.auto_phase = "waiting_motion"
            self.auto_message = (
                "BEV 全局 A* 路径航点 %d/%d：等待机械狗移动"
                % (index, total)
            )
        self.publish_scan_waypoint(world_x, world_y)
        self.get_logger().info(
            "Published BEV global A* route waypoint %d/%d: "
            "[%.3f, %.3f]"
            % (index, total, world_x, world_y)
        )
        self.publish_auto_status(force=True)
        return True

    def publish_goal(self, result):
        target = result["target_xyz"]
        publish_x = float(target[0])
        publish_y = float(target[1])
        route_total = 0
        route_index = 0
        with self.lock:
            auto_active = bool(
                getattr(self, "auto_active", False)
            )
            odom = getattr(self, "latest_odom", None)
            route_state = getattr(
                self,
                "bev_global_route_queue",
                None,
            )
            if route_state is not None:
                route_state.clear()
            self.bev_global_route_total = 0
            self.bev_global_route_index = 0
        global_plan = result.get("global_plan")
        route_queue = []
        if (
            auto_active
            and isinstance(global_plan, dict)
            and global_plan.get("waypoint_xy")
            and odom is not None
        ):
            position = odom.pose.pose.position
            route_queue = build_bev_global_route_queue(
                global_plan.get("waypoint_xy") or [],
                (float(position.x), float(position.y)),
                (publish_x, publish_y),
            )
        if route_queue:
            publish_x, publish_y = route_queue.pop(0)
            route_total = len(route_queue) + 1
            route_index = 1
            with self.lock:
                self.bev_global_route_queue = deque(route_queue)
                self.bev_global_route_total = route_total
                self.bev_global_route_index = route_index
        goal = self.publish_scan_waypoint(publish_x, publish_y)
        with self.lock:
            self.goal_published = True
        # Once an approved SCAN goal is emitted, the current panorama frame
        # will soon be replaced as the robot moves.  Do not carry the old
        # bounding box onto the new view.
        self.clear_detected_target()
        result["goal_publishing"] = True
        result["goal_topic"] = self.args.goal_topic
        with self.lock:
            memory_entry = append_spatial_goal(
                self.spatial_memory,
                result,
                goal.header.stamp,
                self.args.goal_topic,
            )
        if memory_entry is not None:
            self.get_logger().info(
                "Recorded spatial-memory goal #%d at [%.3f, %.3f] "
                "(distance from previous %.3f m)"
                % (
                    memory_entry["sequence"],
                    memory_entry["world_x"],
                    memory_entry["world_y"],
                    memory_entry["distance_from_previous_m"],
                )
            )
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        self.get_logger().info(
            "Published VLM goal to %s: [%.3f, %.3f, 0.000]"
            % (
                self.args.goal_topic,
                goal.pose.position.x,
                goal.pose.position.y,
            )
        )
        if route_total > 1:
            self.get_logger().info(
                "Using BEV Geometric Global A* route: published 1/%d "
                "waypoints; final target=[%.3f, %.3f]"
                % (route_total, float(target[0]), float(target[1]))
            )

    def approval_callback(self, message):
        raw = message.data.strip()
        command = raw.lower()
        instruction = ""
        object_name = ""
        payload = {}
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
                command = str(payload.get("command", "")).strip().lower()
                instruction = str(
                    payload.get("instruction", "")
                ).strip()
                object_name = str(
                    payload.get(
                        "object_name",
                        payload.get("name", ""),
                    )
                ).strip()
            except (ValueError, TypeError) as exc:
                self.get_logger().warning(
                    "Invalid VLM command JSON: %s" % exc
                )
                return
        if command == "find_object":
            self.start_object_search(object_name)
            return
        if command == "selection_mode":
            mode = str(
                payload.get("mode", "")
            ).strip().lower()
            if mode not in (
                "front",
                "bev",
                "panorama",
                "fused",
                "agent",
            ):
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "error": (
                                    "导航模式只能是 front、bev、panorama、"
                                    "fused 或 agent"
                                ),
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
                return
            with self.lock:
                auto_active = self.auto_active
            if auto_active:
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "error": "请先停止自主导航再切换导航模式",
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
                return
            with self.lock:
                self.selection_mode = mode
                self.bev_display_target = None
                self.hsgm_display_target = None
            self.clear_selection_state()
            self.clear_detected_target()
            self.publish_auto_status(force=True)
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "selection_mode": mode,
                            "approval_required": False,
                        },
                        ensure_ascii=False,
                    )
                )
            )
            self.get_logger().info(
                "VLM target selection mode: %s" % mode
            )
            return
        if command == "mission_decompose":
            self.start_instruction_decomposition(instruction)
            return
        if command == "mission_start":
            if not instruction:
                self.get_logger().warning(
                    "Navigation instruction is empty"
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "error": "自然语言导航指令为空",
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
                return
            self.clear_detected_target()
            with self.lock:
                # A natural-language instruction always enters the
                # autonomous loop and uses all three core observations.
                # This also makes the behavior independent of whichever
                # manual selection mode was active beforehand.
                self.selection_mode = "agent"
                decomposition_known = (
                    self.instruction_decomposition_instruction
                    == instruction
                    and self.instruction_decomposition_required
                    is not None
                )
                cached_tasks = (
                    [dict(task) for task in self.instruction_tasks]
                    if (
                        decomposition_known
                        and self.instruction_decomposition_required
                    )
                    else []
                )
            if decomposition_known:
                self.start_auto_mode(
                    instruction=instruction,
                    subtasks=cached_tasks,
                )
            else:
                self.start_instruction_decomposition(
                    instruction,
                    then_start_navigation=True,
                )
            return
        if command == "mission_stop":
            self.request_auto_stop()
            return
        if command == "task_stop":
            self.cancel_all_tasks()
            return
        if command == "auto_start":
            self.start_auto_mode(instruction="")
            return
        if command == "auto_stop":
            self.request_auto_stop()
            return
        if command in ("rotate_left_30", "rotate_right_30"):
            angle = 30.0 if command == "rotate_left_30" else -30.0
            started, error = self.start_rotation(angle)
            if not started:
                self.get_logger().warning(
                    "Direct 30-degree rotation ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "rotate",
                                "rotation_started": False,
                                "rotate_deg": angle,
                                "error": error,
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            else:
                self.get_logger().info(
                    "Direct %s 30-degree rotation started"
                    % ("left" if angle > 0.0 else "right")
                )
            return
        if command == "reselect":
            had_candidate = self.clear_selection_state()
            self.clear_detected_target()
            with self.lock:
                self.selection_requested = True
                self.last_query_at = 0.0
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "approval_required": False,
                            "reselecting": True,
                            "had_candidate": had_candidate,
                        }
                    )
                )
            )
            self.get_logger().info(
                "RViz requested reselect; clearing the locked VLM target"
            )
            return

        if command in ("backup", "backup_03"):
            started, error = self.propose_backup()
            if not started:
                self.get_logger().warning(
                    "Backup proposal ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "backup",
                                "backup_started": False,
                                "error": error,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            return

        if command != "approve":
            self.get_logger().warning(
                "Ignoring unknown VLM approval command: %s" % command
            )
            return

        with self.lock:
            pending_backup = (
                None
                if self.pending_backup is None
                else dict(self.pending_backup)
            )
            pending_rotation = (
                None
                if self.pending_rotation is None
                else dict(self.pending_rotation)
            )
        if pending_backup is not None:
            started, error = self.start_backup(
                pending_backup.get("backup_distance_m"),
                source=pending_backup.get("backup_source", "manual"),
                reason=pending_backup.get("reason", ""),
            )
            if not started:
                with self.lock:
                    self.pending_backup = None
                self.get_logger().warning(
                    "Approved backup ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "backup",
                                "backup_started": False,
                                "error": error,
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            return
        if pending_rotation is not None:
            started, error = self.start_rotation(
                pending_rotation.get("rotate_deg", 0.0)
            )
            if started:
                self.get_logger().info(
                    "Approved VLM rotation request executed"
                )
            else:
                self.get_logger().warning(
                    "Approved rotation ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "rotate",
                                "rotation_started": False,
                                "error": error,
                                "approval_required": True,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            return

        with self.lock:
            if self.locked_result is None:
                self.get_logger().warning(
                    "Approval ignored: no VLM candidate is locked"
                )
                return
            if self.goal_published:
                self.get_logger().warning(
                    "Approval ignored: this VLM candidate was already sent"
                )
                return
            self.locked_result = dict(self.locked_result)
            self.locked_result["approval_required"] = False
            self.locked_result["approved"] = True
            approved_result = dict(self.locked_result)
        self.publish_goal(approved_result)
        self.status_pub.publish(
            String(data=json.dumps(approved_result, ensure_ascii=False))
        )

    def query(
        self,
        image,
        header,
        camera_info,
        task_generation=None,
    ):
        def cancelled():
            if task_generation is None:
                return False
            with self.lock:
                return task_generation != self.task_generation

        def cancelled_result():
            return {
                "ok": True,
                "walkable": False,
                "action": "none",
                "goal_publishing": False,
                "approval_required": False,
                "task_cancelled": True,
                "reason": "当前任务已结束",
            }

        current_ns = stamp_ns(header.stamp)
        query_images = []
        frame_lines = []
        camera_image = image
        if (
            self.args.vlm_image_width > 0
            and camera_image.shape[1] > self.args.vlm_image_width
        ):
            scale = self.args.vlm_image_width / camera_image.shape[1]
            camera_image = cv2.resize(
                camera_image,
                (
                    self.args.vlm_image_width,
                    max(
                        1,
                        int(round(camera_image.shape[0] * scale)),
                    ),
                ),
                interpolation=cv2.INTER_AREA,
            )
        query_image = annotate_temporal_image(
            camera_image,
            "CURRENT_FRONT",
            header.stamp,
            0.0,
        )
        encoded_camera = cv2.imencode(
            ".jpg",
            query_image,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                self.args.vlm_jpeg_quality,
            ],
        )[1].tobytes()
        query_images.append(
            {
                "label": (
                    "IMAGE 1 CURRENT_FRONT timestamp=%s "
                    "front fisheye camera; normalized pixel coordinates"
                )
                % format_stamp(header.stamp),
                "jpeg": encoded_camera,
            }
        )
        frame_lines.append(
            "CURRENT_FRONT: %s" % format_stamp(header.stamp)
        )

        bev_snapshot = self.snapshot_vlm_bev()
        bev_image = bev_snapshot["image"]
        bev_header = bev_snapshot["header"]
        bev_meta = bev_snapshot["meta"]
        hsgm_candidates = bev_snapshot["candidates"]
        using_hsgm = bev_snapshot["using_hsgm"]
        with self.lock:
            navigation_instruction = self.navigation_instruction.strip()
            mission_start_pose = self.mission_start_pose
            instruction_tasks = [
                dict(task) for task in self.instruction_tasks
            ]
            subtask_index = self.subtask_index
            last_subtask_result = self.last_subtask_result
            selection_mode = self.selection_mode
            latest_odom = self.latest_odom
            semantic_objects = bev_snapshot["semantic_objects"]
            spatial_memory = [
                dict(item)
                for item in getattr(
                    self,
                    "spatial_memory",
                    [],
                )
            ]
        robot_pose = None
        if latest_odom is not None:
            position = latest_odom.pose.pose.position
            robot_pose = (
                float(position.x),
                float(position.y),
                yaw_from_quaternion(
                    latest_odom.pose.pose.orientation
                ),
            )
        history_filter_summary = {}
        history_filter_block = ""
        if selection_mode == "bev" and not using_hsgm:
            raise RuntimeError(
                "Semantic-Geometric Global BEV is unavailable; legacy "
                "Local BEV selection has been removed"
            )
        if selection_mode == "fused":
            # Current-frame fusion must not inherit the cross-frame global
            # semantic object list from HSGM.
            semantic_objects = (
                bev_snapshot.get("local_semantic_objects") or []
            )
        fused_selection = None
        agent_panorama_selection = None
        agent_global_observations = None
        if selection_mode == "fused":
            # Start each selection with a clean canvas.  The new target is
            # highlighted only after the VLM returns a valid candidate.
            with self.lock:
                self.selected_panorama_target = None
            wake_event = getattr(
                self,
                "panorama_overlay_wake_event",
                None,
            )
            if wake_event is not None:
                wake_event.set()
            fused_selection = self.snapshot_live_fused_selection()
            if (
                not fused_selection["ready"]
                or fused_selection["image"] is None
                or fused_selection["panorama_snapshot"] is None
            ):
                raise RuntimeError(
                    "fused local BEV selection requires fresh current "
                    "panorama, local BEV, LiDAR and localization data: %s"
                    % (
                        ", ".join(
                            fused_selection["missing_sources"]
                        )
                        or "source snapshot unavailable"
                    )
                )
        elif selection_mode == "agent":
            # The Agent always tries to present both independent candidate
            # sources.  Missing local-fusion evidence removes only the
            # panorama option; HSGM remains usable when it is fresh.
            agent_panorama_selection = (
                self.snapshot_live_fused_selection()
            )
            panorama_agent_candidates = []
            if isinstance(agent_panorama_selection, dict):
                panorama_agent_candidates = [
                    dict(item)
                    for item in agent_panorama_selection.get(
                        "candidates",
                        [],
                    )
                ]
            (
                hsgm_candidates,
                panorama_agent_candidates,
                history_filter_summary,
            ) = filter_agent_candidates_with_spatial_memory(
                hsgm_candidates,
                panorama_agent_candidates,
                spatial_memory,
                robot_pose if robot_pose is not None else None,
                recent_count=int(
                    getattr(
                        self.args,
                        "agent_history_window",
                        8,
                    )
                ),
                repeat_radius_m=float(
                    getattr(
                        self.args,
                        "agent_history_repeat_radius_m",
                        1.0,
                    )
                ),
            )
            if isinstance(agent_panorama_selection, dict):
                agent_panorama_selection = dict(
                    agent_panorama_selection
                )
                agent_panorama_selection["candidates"] = [
                    dict(item)
                    for item in panorama_agent_candidates
                ]
            if (
                not isinstance(agent_panorama_selection, dict)
                or agent_panorama_selection.get(
                    "panorama_snapshot"
                )
                is None
            ):
                raise RuntimeError(
                    "autonomous navigation requires a fresh 360-degree "
                    "panorama observation"
                )
            agent_global_observations = (
                self.append_autonomous_global_bev_observations(
                    query_images,
                    bev_snapshot,
                    header.stamp,
                    hsgm_candidates=hsgm_candidates,
                    panorama_candidates=panorama_agent_candidates,
                    robot_pose=robot_pose,
                )
            )
            frame_lines.extend(
                [
                    "GEOMETRIC GLOBAL BEV image %d"
                    % agent_global_observations["geometry_number"],
                    "SEMANTIC-GEOMETRIC GLOBAL BEV image %d"
                    % agent_global_observations["semantic_number"],
                ]
            )
            with self.lock:
                self.last_candidate_history_filter = dict(
                    history_filter_summary
                )
            if history_filter_summary.get("filter_active"):
                history_filter_block = (
                    "\n历史闭环抑制已启用：以下候选与最近已到达目标重合，"
                    "程序已将它们从可选集合中删除。HSGM 移除编号=%s；"
                    "全景移除编号=%s。不得猜选已删除编号，必须从剩余"
                    "候选继续推进，或选择未覆盖方向。\n"
                    % (
                        history_filter_summary.get(
                            "removed_hsgm_ids"
                        ),
                        history_filter_summary.get(
                            "removed_panorama_ids"
                        ),
                    )
                )
                if history_filter_summary.get(
                    "all_candidates_overlap_visited"
                ):
                    history_filter_block += (
                        "当前全部候选都已删除，画面中没有可执行的前进"
                        "目标。不得继续前往旧位置；应返回 rotate，"
                        "选择更靠近未探索方向的一侧原地转向后重新观察。\n"
                    )
            elif history_filter_summary.get(
                "all_candidates_overlap_visited"
            ):
                history_filter_block = (
                    "\n注意：当前全部候选都与最近已到达目标区域重合。"
                    "不得在两个历史位置之间直接往返；如果画面显示其他"
                    "可通方向，应建议旋转视角；必须选择时，只能选择"
                    "距离最近已访问目标最远、且当前画面明确安全的候选。\n"
                )
        if selection_mode == "fused":
            bev_candidates = list(fused_selection["candidates"])
            annotated_bev = fused_selection["image"].copy()
            if (
                self.args.bev_image_width > 0
                and annotated_bev.shape[1]
                > self.args.bev_image_width
            ):
                scale = (
                    self.args.bev_image_width
                    / annotated_bev.shape[1]
                )
                annotated_bev = cv2.resize(
                    annotated_bev,
                    (
                        self.args.bev_image_width,
                        max(
                            1,
                            int(
                                round(
                                    annotated_bev.shape[0] * scale
                                )
                            ),
                        ),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
            bev_header = fused_selection["header"]
            bev_age = max(
                0.0,
                (current_ns - stamp_ns(bev_header.stamp)) / 1e9,
            )
            bev_label = (
                "IMAGE 2 FUSED LOCAL BEV timestamp=%s age=%.2fs; "
                "robot-centered current-frame top-down map; forward=up; "
                "stateless fusion of current panorama RGB, LiDAR and "
                "local BEV with no history; green=traversable, "
                "red=blocked, cyan numbered circles=safe sparse "
                "short-range candidate waypoints; every candidate is in "
                "the robot-connected current free component with clearance "
                "and has also passed the Geometric Global BEV obstacle "
                "check; magenta arrow+dot=robot position and heading. "
                "Candidate IDs are identical to IMAGE 3"
            )
            hsgm_fallback_ids = sorted(
                int(item["id"])
                for item in bev_candidates
                if item.get("candidate_source")
                == "hsgm_global_bev_fallback"
            )
            panorama_fallback_ids = sorted(
                int(item["id"])
                for item in bev_candidates
                if item.get("candidate_source")
                == "panorama_ground_fallback"
            )
            if hsgm_fallback_ids:
                bev_label += (
                    "; SEMANTIC-GEOMETRIC GLOBAL FALLBACK IDs=%s "
                    "fill missing "
                    "directions and passed the current local obstacle veto"
                    % ",".join(
                        str(value) for value in hsgm_fallback_ids
                    )
                )
            if panorama_fallback_ids:
                bev_label += (
                    "; PANORAMA-GROUND EMERGENCY IDs=%s are visual-only "
                    "fallback when stronger geometry is unavailable"
                    % ",".join(
                        str(value) for value in panorama_fallback_ids
                    )
                )
            self.get_logger().info(
                "Current-frame fused local BEV candidates: %d (%s)"
                % (
                    len(bev_candidates),
                    fused_selection["source"] or "none",
                )
            )
            encoded_bev = cv2.imencode(
                ".jpg",
                annotated_bev,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    self.args.vlm_jpeg_quality,
                ],
            )[1].tobytes()
            query_images.append(
                {
                    "label": bev_label
                    % (
                        format_stamp(bev_header.stamp),
                        bev_age,
                    ),
                    "jpeg": encoded_bev,
                }
            )
            frame_lines.append(
                "FUSED LOCAL BEV: %s (%.2fs before current)"
                % (format_stamp(bev_header.stamp), bev_age)
            )
        elif selection_mode == "agent":
            bev_candidates = [
                dict(item)
                for item in agent_global_observations[
                    "semantic_candidates"
                ]
            ]
            bev_image = agent_global_observations["semantic_image"]
            bev_header = agent_global_observations["header"]
            bev_meta = agent_global_observations["semantic_meta"]
            self.get_logger().info(
                "Autonomous observations: P candidates=%d, "
                "H candidates=%d"
                % (
                    len(
                        agent_global_observations[
                            "geometric_candidates"
                        ]
                    ),
                    len(bev_candidates),
                )
            )
        elif bev_image is not None and bev_header is not None:
            bev_age = max(
                0.0,
                (current_ns - stamp_ns(bev_header.stamp)) / 1e9,
            )
            if using_hsgm:
                bev_candidates = list(hsgm_candidates)
                annotated_bev = (
                    annotate_hsgm_candidate_prefixes(
                        bev_image,
                        bev_candidates,
                        prefix="H",
                    )
                    if selection_mode == "agent"
                    else bev_image
                )
                annotated_bev = cv2.resize(
                    annotated_bev,
                    (
                        self.args.hsgm_vlm_image_width,
                        max(
                            1,
                            int(
                                round(
                                    annotated_bev.shape[0]
                                    * self.args.hsgm_vlm_image_width
                                    / annotated_bev.shape[1]
                                )
                            ),
                        ),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
                if selection_mode == "agent":
                    bev_label = (
                        "IMAGE 2 SEMANTIC-GEOMETRIC GLOBAL BEV "
                        "timestamp=%s "
                        "age=%.2fs; world-aligned global top-down "
                        "map; light gray=walkable; black=obstacle; "
                        "white hatch=unknown; cyan H# numbered circles="
                        "independently selectable semantic-geometric "
                        "candidates "
                        "(return the integer after H); blue arrow+dot="
                        "robot position and heading; colored diamonds "
                        "with S# and class text=cross-frame global "
                        "semantic objects"
                    )
                else:
                    bev_label = (
                        "IMAGE 2 SEMANTIC-GEOMETRIC GLOBAL BEV "
                        "timestamp=%s age=%.2fs; "
                        "world-aligned global top-down map; light gray="
                        "walkable; black=obstacle; white hatch=unknown; "
                        "cyan numbered circles=valid candidate waypoints; "
                        "blue arrow+dot=robot position and heading; "
                        "colored diamonds with S# and class text="
                        "cross-frame global semantic objects"
                    )
            else:
                if (
                    self.args.bev_image_width > 0
                    and bev_image.shape[1] > self.args.bev_image_width
                ):
                    scale = (
                        self.args.bev_image_width / bev_image.shape[1]
                    )
                    bev_image = cv2.resize(
                        bev_image,
                        (
                            self.args.bev_image_width,
                            max(
                                1,
                                int(round(bev_image.shape[0] * scale)),
                            ),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                bev_candidates = (
                    build_bev_candidates(
                        bev_image,
                        self.args.bev_range_m,
                    )
                    if selection_mode == "bev"
                    else []
                )
                annotated_bev = annotate_bev_for_vlm(bev_image)
                annotated_bev = draw_semantic_objects_on_bev(
                    annotated_bev,
                    semantic_objects,
                )
                if bev_candidates:
                    annotated_bev = annotate_bev_candidates(
                        annotated_bev,
                        bev_candidates,
                    )
                if selection_mode == "agent":
                    bev_label = (
                        "IMAGE 2 LOCAL BEV timestamp=%s age=%.2fs; "
                        "SEMANTIC-GEOMETRIC GLOBAL BEV is unavailable in "
                        "this frame, so there is NO selectable "
                        "semantic-geometric candidate set; "
                        "this image is spatial context only; "
                        "role=current local top-down context; "
                        "magenta arrow+dot=robot position and heading"
                    )
                else:
                    bev_label = (
                        "IMAGE 2 BEV timestamp=%s age=%.2fs "
                        "robot-centered top-down; forward=up; "
                        "light grid=normalized coordinates; "
                        "cyan numbered circles=valid candidate targets; "
                        "teal fill=walkable road; yellow outline=road "
                        "boundary; dark red=obstacle; magenta "
                        "arrow+dot=robot position and heading; colored "
                        "numbered circles and text labels=high-confidence "
                        "YOLO semantic object instances"
                    )
            if selection_mode in ("bev", "agent"):
                self.get_logger().info(
                    "%s candidates available: %d"
                    % (
                        (
                            "Semantic-Geometric Global BEV"
                            if using_hsgm
                            else "Local BEV"
                        ),
                        len(bev_candidates),
                    )
                )
            encoded_bev = cv2.imencode(
                ".jpg",
                annotated_bev,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    self.args.vlm_jpeg_quality,
                ],
            )[1].tobytes()
            query_images.append(
                {
                    "label": bev_label
                    % (
                        format_stamp(bev_header.stamp),
                        bev_age,
                    ),
                    "jpeg": encoded_bev,
                }
            )
            frame_lines.append(
                "%s: %s (%.2fs before current)"
                % (
                    (
                        "SEMANTIC-GEOMETRIC GLOBAL BEV"
                        if using_hsgm
                        else "BEV"
                    ),
                    format_stamp(bev_header.stamp),
                    bev_age,
                )
            )
        panorama_input_candidates = []
        panorama_snapshot = None
        if selection_mode == "fused":
            panorama_input_candidates = [
                dict(item) for item in fused_selection["candidates"]
            ]
            panorama_snapshot = fused_selection["panorama_snapshot"]
        elif selection_mode == "agent":
            if (
                agent_panorama_selection is not None
                and agent_panorama_selection.get("panorama_ready")
                and agent_panorama_selection.get(
                    "panorama_snapshot"
                )
                is not None
            ):
                panorama_input_candidates = [
                    dict(item)
                    for item in agent_panorama_selection[
                        "candidates"
                    ]
                ]
                panorama_snapshot = (
                    agent_panorama_selection[
                        "panorama_snapshot"
                    ]
                )
        elif selection_mode == "panorama":
            (
                panorama_input_candidates,
                candidate_source,
            ) = self.snapshot_live_panorama_candidates()
            self.get_logger().info(
                "Current-frame fused BEV candidates: %d (%s)"
                % (
                    len(panorama_input_candidates),
                    candidate_source or "none",
                )
            )
        panorama_rule = ""
        panorama_candidates = []
        if (
            selection_mode != "agent"
            or panorama_snapshot is not None
        ):
            if panorama_snapshot is None:
                panorama_snapshot = self.snapshot_vlm_panorama(
                    header.stamp
                )
            panorama_rule, panorama_candidates = (
                self.append_vlm_panorama(
                    query_images,
                    header.stamp,
                    panorama_input_candidates,
                    panorama_snapshot=panorama_snapshot,
                    preserve_candidate_ids=(
                        selection_mode
                        in ("panorama", "fused", "agent")
                    ),
                    selection_view=(
                        selection_mode == "panorama"
                    ),
                    candidate_label_prefix=(
                        "P"
                        if selection_mode == "agent"
                        else ""
                    ),
                )
            )
            if selection_mode == "agent":
                panorama_rule = (
                    "\n当前实时全景是 IMAGE %d。它是三路核心观测中的"
                    "当前视觉证据：用于核对方向、可见目标和近距离障碍；"
                    "青色 P# 与 IMAGE %d 几何全局地图上的 P# 使用同一套"
                    "候选编号，并与 IMAGE %d 的 H# 相互独立。\n"
                    % (
                        agent_global_observations[
                            "panorama_number"
                        ],
                        agent_global_observations["geometry_number"],
                        agent_global_observations["semantic_number"],
                    )
                )
        if (
            selection_mode in ("panorama", "fused")
            and not panorama_rule
        ):
            raise RuntimeError(
                "%s selection mode requires a fresh panorama frame"
                % selection_mode
            )
        if panorama_rule:
            frame_lines.append("PANORAMA image")
        if (
            selection_mode == "agent"
            and len(query_images) != 4
        ):
            raise RuntimeError(
                "autonomous navigation requires CURRENT_FRONT plus "
                "geometric, semantic-geometric and panorama observations"
            )
        if selection_mode != "agent" and len(query_images) not in (2, 3):
            raise RuntimeError(
                "VLM requires CURRENT_FRONT and BEV, with an optional "
                "PANORAMA image"
            )

        mission_distance = 0.0
        mission_yaw_deg = 0.0
        if mission_start_pose is not None and latest_odom is not None:
            position = latest_odom.pose.pose.position
            current_yaw = yaw_from_quaternion(
                latest_odom.pose.pose.orientation
            )
            mission_distance = math.hypot(
                float(position.x) - mission_start_pose[0],
                float(position.y) - mission_start_pose[1],
            )
            mission_yaw_deg = math.degrees(
                wrap_angle(current_yaw - mission_start_pose[2])
            )
        current_subtask = (
            instruction_tasks[subtask_index]
            if 0 <= subtask_index < len(instruction_tasks)
            else None
        )
        semantic_block = (
            self.hsgm_semantic_prompt_block(semantic_objects)
            if using_hsgm and selection_mode != "fused"
            else self.semantic_prompt_block(semantic_objects)
        )
        spatial_memory_block = format_spatial_memory_prompt(
            spatial_memory,
            robot_pose,
        )
        subtask_active = current_subtask is not None
        if subtask_active:
            instruction_block = (
                "用户完整导航指令：%s\n"
                "当前执行子任务 %d/%d：%s\n"
                "本子任务完成条件：%s\n"
                "上一次子任务判定：%s\n"
                "现在只围绕当前子任务选择一个能推进它的短程中间点，"
                "不得提前执行后续子任务。当前选点环节 mission_complete "
                "必须返回 false；子任务是否完成由机械狗停稳后的独立判定"
                "环节决定。如果当前视角没有可推进的点，应旋转或后退。\n"
                % (
                    navigation_instruction[:240],
                    subtask_index + 1,
                    len(instruction_tasks),
                    current_subtask.get("task", ""),
                    current_subtask.get("success", ""),
                    last_subtask_result or "无",
                )
            )
        elif navigation_instruction:
            instruction_block = (
                "用户自然语言导航指令：%s\n"
                "自指令开始已移动 %.2f 米，净旋转 %+.1f 度。\n"
                "这条指令没有拆分为固定子任务，由你结合本轮实时全景、"
                "几何全局 BEV、几何-语义全局 BEV 和前置近景画面，"
                "自行判断下一步该朝哪里走。每轮"
                "只选择一个朝完整指令目标推进的短程中间点，持续朝正确"
                "区域、方向或物体前进，不要偏离指令，也不要自行增加用户"
                "没有要求的目的地。只有当全景中的当前外观、几何地图中的"
                "可通行与停靠空间、几何-语义地图中的目标类别和全局位置"
                "共同支持已经到达目标且距离足以安全停靠，或指令要求立即"
                "停止时，才返回 mission_complete=true、action=stop。仅仅暂时"
                "看不到目标或候选点不算完成，此时应旋转、后退或选择其他"
                "安全候选继续接近。\n"
                % (
                    navigation_instruction[:240],
                    mission_distance,
                    mission_yaw_deg,
                )
            )
        else:
            instruction_block = (
                "当前没有用户自然语言导航指令，请选择安全的可通行方向；"
                "mission_complete 必须返回 false。\n"
            )
        autonomous_observation_block = (
            agent_global_observations["prompt_block"]
            if selection_mode == "agent"
            and agent_global_observations is not None
            else ""
        )
        if selection_mode == "agent":
            hsgm_ids = (
                [int(item["id"]) for item in bev_candidates]
                if using_hsgm
                else []
            )
            panorama_ids = [
                int(item["id"])
                for item in panorama_candidates
            ]
            if hsgm_ids:
                hsgm_availability = (
                    "当前可选的 HSGM 候选编号是 %s，图中显示为 H#。"
                    % ", ".join("H%d" % value for value in hsgm_ids)
                )
            elif using_hsgm:
                hsgm_availability = (
                    "当前 Semantic-Geometric Global BEV 没有满足"
                    "安全条件的 H 候选点。"
                )
            else:
                hsgm_availability = (
                    "当前帧没有可用的 Semantic-Geometric 全局候选，"
                    "不得返回 "
                    "route_source=hsgm。"
                )
            if panorama_ids:
                panorama_availability = (
                    "当前可选的当前帧全景候选编号是 %s，图中显示为 P#。"
                    % ", ".join(
                        "P%d" % value for value in panorama_ids
                    )
                )
            elif panorama_snapshot is not None:
                panorama_availability = (
                    "当前全景画面没有满足连通性、净空和间隔要求的 "
                    "P 候选点。"
                )
            else:
                panorama_availability = (
                    "当前帧全景候选不可用，不得返回 "
                    "route_source=panorama。"
                )
            selection_rule = (
                "你是机械狗的自主导航 Agent。用户自然语言指令是最高层"
                "任务目标；系统每轮同时提供实时全景、几何全局 BEV、"
                "几何-语义全局 BEV 和前置近景补充，由你按需要联合使用，"
                "不存在预设的来源优先级。\n"
                "自主决策流程：第一步，把用户指令理解为最终目标，并结合"
                "当前子任务及其完成条件确定本轮要验证什么；第二步，用"
                "几何-语义全局 BEV 的 S# 类别和全局位置判断目标可能在哪，"
                "用几何全局 BEV 核对那里及沿线是否可通行、是否存在障碍"
                "或未知区域，再用当前全景核对真实外观、方向、近景遮挡"
                "和机器人侧后方情况；第三步，先判断完整目标或当前子任务"
                "是否已经完成，证据不足时不得判定完成；第四步，未完成时"
                "优先在几何全局 BEV 的连续可通行路面上直接标一个能安全"
                "推进目标的点；只有直接标点不清晰或不合适时，才从真实"
                "存在的 P#/H# 候选中选择。\n"
                "两张全局图使用同一世界坐标和几何底图：几何图只表达"
                "可通行、障碍、未知、连通性和历史轨迹，不包含物体类别；"
                "几何-语义图在相同几何上增加跨帧 S# 物体标签，并提供"
                "独立的 H# 全局候选。当前全景中的 P# 与几何全局图上的"
                "P# 是同一批近距融合候选，编号一一对应；H# 是另一套"
                "独立编号。两个候选集合分别是：H#，适合指令要求利用"
                "全局道路拓扑、远端房间、分叉方向或跨帧语义位置的路线；"
                "P#，适合利用当前 360 度真实视野、机器人周围通道和近景"
                "遮挡的局部路线。若标签注明 SEMANTIC-GEOMETRIC GLOBAL "
                "FALLBACK，该 H 候选来自全局方向补齐；若注明 "
                "PANORAMA-GROUND EMERGENCY，该 P 候选只是全景地面兜底，"
                "必须确认道路连续无遮挡。\n"
                "正常优先返回 route_source=\"geometric\"，并在几何全局 "
                "BEV 的可通行连通路面上给出 geometric_x、geometric_y。"
                "坐标以方形地图边框归一化：左上(0,0)、右下(1,1)，x 向右"
                "增大，y 向下增大；不是整张图片坐标，也不是世界坐标。"
                "标点必须落在浅灰色道路内部、属于机器人当前连通可走区域、"
                "远离黑色障碍和白色斜纹未知区，尽量选两个候选之间的连续"
                "位置。也可以选择离散候选：H# 返回 route_source=\"hsgm\" "
                "和数字 candidate_id；P# 返回 route_source=\"panorama\" "
                "和数字 candidate_id。candidate_id 只填写 H 或 P 后面的"
                "整数，不得填写 S# 标签或未编号候选编号。"
                "选择前检查：目标点是否朝用户目标推进、是否位于可通行道路"
                "中部、是否避开墙和桌椅腿、是否与最近已走目标重复。"
                "若当前视野无法支持安全选择，你可以直接返回 rotate，"
                "自主导航系统将自动原地旋转后重新调用三路观测；需要腾出"
                "空间时可返回 backup。只有三路观测和当前位置共同明确"
                "证明目标已经到达且可安全停靠时，才返回 mission_complete。"
                "%s%s"
                % (
                    hsgm_availability,
                    panorama_availability,
                )
            )
            candidate_json = (
                '{"walkable":true,"route_source":"geometric",'
                '"geometric_x":0.62,"geometric_y":0.41,"action":"none",'
                '"backup_required":false,"mission_complete":false,'
                '"confidence":0.8,"reason":"20字内中文原因"}'
            )
            output_note = (
                "优先使用 route_source=geometric 和一个位于道路内部的"
                "geometric_x/geometric_y。只有改用 P#/H# 时才返回实际"
                "存在的 candidate_id。不要返回整张图片的像素坐标或世界"
                "坐标；程序会验证并执行你的几何地图点。"
                "你的动作不会等待人工批准：选点、rotate 和 backup 都会"
                "在自主导航中连续执行。"
            )
        elif selection_mode == "fused":
            selection_rule = (
                "任务：把 IMAGE 2 融合局部 BEV 作为唯一选点主视图，"
                "结合 CURRENT_FRONT 和 IMAGE 3 全景画面，为机械狗选择"
                "下一步要到达的道路候选点。IMAGE 2 是由同一时刻的全部"
                "当前全景 RGB、当前局部雷达点云和当前局部 BEV 融合得到"
                "的无历史地图；候选几何不取自全局 BEV、历史子图或旧"
                "候选，仅用 Geometric Global BEV 的已知障碍作安全否决。"
                "图中"
                "绿色是可通行区域，红色是障碍，青色带编号圆点是在当前"
                "融合自由区内经过机器人连通性、通道宽度和障碍净空检查"
                "后，再投影到 Geometric Global BEV 排除已知全局障碍与"
                "障碍边缘，并限制为短程距离后得到的稀疏可达候选；"
                "若图标签为 SEMANTIC-GEOMETRIC GLOBAL FALLBACK，"
                "该点来自 Semantic-Geometric Global BEV "
                "可达候选补齐缺失方向，并已用当前局部障碍再次否决；"
                "若标为 PANORAMA-GROUND EMERGENCY，则是更强几何证据"
                "暂不可用时的全景视觉兜底，只能选择画面中明确连续、"
                "无遮挡的地面。"
                "洋红色箭头和圆点是机械狗位置与朝向，图上方是前进方向。"
                "IMAGE 3 是把 IMAGE 2 中"
                "完全相同编号、完全相同物理位置的候选投影到同一次快照"
                "的全景画面上，用于看清每个编号对应的通道、门和障碍，"
                "不是第二个独立候选集合。必须从 IMAGE 2 中实际存在的"
                "青色编号里选择一个并返回 candidate_id。编号绑定固定"
                "方向扇区，某方向暂时不可用时其他编号不会重排，因此编号"
                "可以不连续。程序会自动把该"
                "编号映射到 IMAGE 3 全景并用橙色 SELECTED 标记。应结合"
                "全景和前置相机里的场景语义选择最符合用户指令的安全"
                "方向，避免道路边缘、墙、门框、家具腿和其他障碍。如果"
                "没有青色编号，不要猜测未编号位置，应返回原地旋转或"
                "后退。任务和当前场景允许时，优先选择沿当前朝向平滑"
                "前进、无需大幅掉头的候选，避免机械狗来回转向。"
                "candidate_id=3 只是 JSON 格式示例，不得默认照抄。"
            )
            candidate_json = (
                '{"walkable":true,"candidate_id":3,'
                '"action":"none","backup_required":false,'
                '"mission_complete":false,'
                '"confidence":0.8,"reason":"20字内中文原因"}'
            )
            output_note = (
                "有候选点时只返回 IMAGE 2 融合局部 BEV 中实际存在的"
                " candidate_id；不要返回 BEV 像素坐标、全景像素坐标"
                "或世界坐标。"
            )
        elif selection_mode == "panorama":
            selection_rule = (
                "任务：把 IMAGE 3 PANORAMA 作为选点主视图，结合 "
                "CURRENT_FRONT 和 BEV 为机械狗选择下一步要到达的道路点。"
                "全景图覆盖机器人周围 360 度，画面中心是正前方，"
                "25% 是左侧，75% 是右侧，左右边缘是后方。青色带编号"
                "圆点是由同一时刻的全景 RGB、当前局部雷达点云和当前"
                "局部 BEV 融合生成的可达候选点，不是单张 RGB 猜测，"
                "也不从全局 BEV、历史子图或旧候选扩展可通行区域，仅"
                "用 Geometric Global BEV 已知障碍作安全否决。程序先从融合自由"
                "区验证机器人连通性、通道宽度和障碍净空，再按连续方向"
                "聚合为稀疏代表点并投影回全景；全景可见地面补足稀疏"
                "激光，激光或局部 BEV 障碍禁止通行；世界坐标投影后"
                "还会由 Geometric Global BEV 排除已知全局障碍与障碍"
                "边缘。候选只取适合 SCAN 连续规划的短程范围，点与点之间保持"
                "距离，不密集铺满。必须从图中实际存在的青色编号中选择"
                "一个并返回 candidate_id。"
                "图中若注明 SEMANTIC-GEOMETRIC GLOBAL FALLBACK，"
                "表示该编号用于补齐"
                "缺失方向并已通过当前局部障碍否决；若注明 "
                "PANORAMA-GROUND EMERGENCY，表示它只是全景地面视觉兜底，"
                "必须确认对应全景区域是清晰连续道路后才能选择。"
                "选择时应根据全景画面里的通道、门和语义物体判断哪个"
                "可走方向最符合用户指令；不得选择未编号位置、道路边缘、"
                "家具或障碍物遮挡的位置。如果没有看到任何编号候选点，"
                "不要猜测，应返回原地旋转或后退。任务与通道允许时优先"
                "保持当前前进方向，避免无必要的后方候选和大角度掉头。"
                "candidate_id=3 只是"
                "JSON格式示例，不得默认照抄。"
            )
            candidate_json = (
                '{"walkable":true,"candidate_id":3,'
                '"action":"none","backup_required":false,'
                '"mission_complete":false,'
                '"confidence":0.8,"reason":"20字内中文原因"}'
            )
            output_note = (
                "有候选点时只返回 PANORAMA 中实际存在的 candidate_id，"
                "不要返回全景像素坐标、BEV 坐标或世界坐标。"
            )
        elif selection_mode == "bev":
            selection_rule = (
                "任务：把 IMAGE 2 的 Semantic-Geometric Global BEV "
                "作为选点主视图，"
                "结合 CURRENT_FRONT 为机械狗选择下一步要到达的位置。"
                "该地图是固定世界方向俯视图，不是以机械狗为中心"
                "旋转的图；蓝色箭头表示机械狗当前位置和朝向。"
                "浅灰色是可通行区域，黑色是障碍物，白色斜纹区域是"
                "未知、不可作为目标。彩色菱形和 S 编号表示物体类别"
                "与全局位置，选路时应避开这些物体。"
                "青色带编号圆点是程序从全局可通行区域采样、经过连通性"
                "和障碍净空检查的安全候选航点。必须从图中实际存在的"
                "编号中选择一个，并返回 candidate_id；候选点已经在"
                "地图和避障约束内，不要因为颜色风格或朝向变化而拒绝"
                "所有候选。不得选择未编号位置、黑色障碍或白色斜纹未知"
                "区域。如果没有看到任何青色编号候选点，不要猜测，应"
                "返回原地旋转或后退。candidate_id=3 只是JSON格式示例，"
                "不得默认照抄。"
            )
            candidate_json = (
                '{"walkable":true,"candidate_id":3,'
                '"action":"none","backup_required":false,'
                '"mission_complete":false,'
                '"confidence":0.8,"reason":"20字内中文原因"}'
            )
            output_note = (
                "有候选点时只返回图中存在的 candidate_id，"
                "不要返回前视相机像素、BEV 像素坐标或世界坐标。"
            )
        else:
            selection_rule = (
                "任务：结合 CURRENT_FRONT 和 BEV，在前视相机画面中为"
                "机械狗选择一个下一步要到达的地面点。CURRENT_FRONT 是"
                "选点主视图，用于判断近景地面、障碍物和通道开口；BEV "
                "只用于辅助判断所选方向在道路结构中是否连通。候选点必须"
                "位于前视图中可见、连续且无遮挡的地面，并尽量靠近通道"
                "中心，远离人物、家具、桌椅腿、墙面和两侧边界。"
                "前视图使用归一化坐标：左上角(0,0)，右下角(1,1)，"
                "x向右增大，y向下增大。优先选择距机器人约3到5.5米的"
                "中近景地面点。"
            )
            candidate_json = (
                '{"walkable":true,"x":0.52,"y":0.76,'
                '"action":"none","backup_required":false,'
                '"mission_complete":false,'
                '"confidence":0.8,"reason":"20字内中文原因"}'
            )
            output_note = (
                "有候选点时只返回 CURRENT_FRONT 前视相机归一化坐标"
                "x、y，不要返回 BEV 坐标或世界坐标。"
            )
        cv2.imwrite(
            self.args.query_image_path,
            query_image,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if selection_mode == "agent":
            geometry_number = agent_global_observations[
                "geometry_number"
            ]
            semantic_number = agent_global_observations[
                "semantic_number"
            ]
            panorama_number = agent_global_observations[
                "panorama_number"
            ]
            bev_intro = (
                "图%d GEOMETRIC GLOBAL BEV 是几何全局地图，"
                "图%d SEMANTIC-GEOMETRIC GLOBAL BEV 是同一世界几何上"
                "叠加历史语义的全局地图，图%d PANORAMA 是当前360度"
                "全景。三者共同描述环境，但时间和信息职责不同。"
                % (
                    geometry_number,
                    semantic_number,
                    panorama_number,
                )
            )
            bev_scene_explanation = (
                "\n输入对应关系：全景回答“现在实际看到什么”，几何全局图"
                "回答“全局哪里能走、哪里确认有障碍、机器人走过哪里”，"
                "几何-语义图回答“这些可通行区域旁有哪些已知类别物体以及"
                "它们位于全局何处”。P# 只在几何全局图和全景之间一一对应，"
                "H# 只属于几何-语义图的独立全局候选。先完成或未完成的"
                "判断，再决定选哪套候选；证据冲突时优先保护当前可见障碍"
                "和全局不可通行区域，视角不足时主动旋转。"
            )
        elif selection_mode == "fused":
            bev_intro = (
                "图2 FUSED LOCAL BEV 是由同一时刻当前全景 RGB、当前"
                "局部雷达点云和当前局部 BEV 生成的无历史局部俯视图；"
                "绿色为可通行区域，红色为障碍，青色带编号圆点为经过"
                "连通性和净空检查的稀疏候选，洋红色箭头为机械狗位置"
                "和朝向。"
            )
            bev_scene_explanation = (
                "FUSED LOCAL BEV 含义：绿色和浅绿色是当前帧融合确认的"
                "可通行区域；红色是稳定障碍；深色为未知，不能作为目标；"
                "洋红色箭头和圆点是机械狗位置与朝向；青色编号圆点是"
                "当前融合地图中的安全候选。图2与图3来自同一次快照，"
                "编号一一对应；VLM 确认后，图2与图3会用橙色 SELECTED "
                "标出同一目标。不要使用全局地图或历史道路扩展当前"
                "融合结果；全局图只用于否决已知障碍。"
            )
        elif using_hsgm:
            bev_intro = (
                "图2 SEMANTIC-GEOMETRIC GLOBAL BEV 是固定世界方向"
                "的全局分层俯视图；"
                "浅灰色为可通行区域，黑色为障碍，白色斜纹为未知区域，"
                "彩色菱形 S 编号为语义物体类别与位置，青色编号圆点为"
                "安全候选航点，蓝色箭头为机械狗位置和朝向。"
            )
            bev_scene_explanation = (
                "Semantic-Geometric Global BEV 含义：浅灰色区域可通行；"
                "黑色区域是障碍；"
                "白色斜纹是未观测或未知区域，不能进入；蓝色箭头为机器人"
                "当前位置与朝向；彩色菱形及 S 编号文字是跨帧维护的语义"
                "物体类别和位置；青色编号圆点是经过全局地图连通性和障碍"
                "净空验证的候选航点；黄色 TARGET 是已选择目标。"
            )
        else:
            bev_intro = "图2 BEV 是机械狗周围道路结构的俯视图。"
            bev_scene_explanation = (
                "\nBEV图含义：图像以机械狗为中心，上方为前进方向；青绿色填充"
                "区域是可通行道路，亮黄色粗线是道路边界，暗红色区域是障碍物或"
                "不可通行区域，洋红色圆点表示机械狗当前位置，洋红色箭头表示其"
                "朝向。彩色编号圆点及文字标签是已投影的高置信度语义物体实例，"
                "应结合类别避开相应物体。黄色边界以外、暗红色区域和深色背景"
                "都不是可通行道路。"
            )
        panorama_target_rule = ""
        if panorama_rule:
            panorama_target_rule = (
                "\n目标检测输出（仅针对附带的 PANORAMA 图像）：如果用户指令"
                "要求寻找、前往或靠近某个具体物体，并且该物体清晰出现在"
                "当前全景中，必须在 JSON 顶层返回 detected_target："
                '{"label":"目标类别","confidence":0.95,'
                '"bbox_norm":[left,top,right,bottom]}。'
                "bbox_norm 使用该张全景图自身的归一化坐标，左上角为(0,0)，"
                "右下角为(1,1)，left/top/right/bottom 必须紧贴目标的可见"
                "范围，底部中心尽量落在物体与地面的接触位置；只允许填写"
                "全景框，不能把前置相机或 BEV 的坐标填进来。目标类别使用"
                "与用户指令一致、简短的中文名称。若目标被完全遮挡、当前"
                "不可见，或用户只是在要求普通道路导航，则返回 "
                "detected_target=null，绝不能猜测。正常选路 JSON 的"
                " route_source/action 等字段必须保留；选离散候选时保留"
                "candidate_id，选连续地图点时保留 geometric_x/"
                "geometric_y。只在顶层追加目标字段，例如加入 "
                ',"detected_target":{"label":"饮水机",'
                '"confidence":0.95,"bbox_norm":[0.62,0.32,0.66,0.65]}。'
                "图中已有的绿色框是系统"
                "上一帧跟踪到的目标，只能用来辅助确认，不能复制旧框；请按"
                "当前全景重新定位。该框只用于把物体映射到雷达地图并选择"
                "带安全距离的观察位置，不是候选编号，也不代替 route_source。"
                "全局 BEV 若出现红色 OBJECT，表示该"
                "目标的世界坐标；若同时出现绿色 OBSERVE，表示程序选定的"
                "安全观察终点，二者之间的连线表示保留的观察距离。"
                "选择几何地图自由点时要避开目标本体及其语义净空区；程序"
                "会再次验证该点属于机器人连通的可行路面。\n"
            ) + self.target_detection_prompt_block()
        prompt = (
            "下面按顺序附上图像：\n%s\n"
            "图1 CURRENT_FRONT 是机械狗前置鱼眼相机当前画面；"
            "%s\n"
            % ("\n".join(frame_lines), bev_intro)
        ) + autonomous_observation_block + panorama_rule + (
            instruction_block
        ) + semantic_block + (
            spatial_memory_block
        ) + history_filter_block + selection_rule + panorama_target_rule + (
            "如果存在候选点，action 返回 none，backup_required 返回 false。"
            "如果没有任何可靠候选点，不要猜测坐标。若三路观测显示道路在"
            "其他方向延伸或当前视角不足以判断，应直接请求原地旋转："
            "action=rotate，backup_required "
            "返回 false，direction 只能为 left 或 right，rotate_deg 填写"
            "旋转角度的正数幅值（0到90度），优先一次转向主选点图中与当前"
            "位置连通的道路方向。若正前方被墙、门框、家具等近距离封死，"
            "且地图也显示周围没有可走方向或空间不足以转身，应建议后退："
            "action 返回 backup，backup_required 返回 true，并根据前方阻挡"
            "程度给出0.1到0.3米的后退距离 backup_distance_m；机器人后方"
            "净空会由雷达再次限制。"
            "有多个合法候选时，优先选择当前朝向可平滑延续的短程候选；"
            "只有用户任务、唯一可通道路或通道拓扑确实要求时，才选择"
            "后方候选或建议大幅掉头。"
            + output_note
            + "上面关于‘不要返回像素坐标’只限制导航选点；"
            "detected_target.bbox_norm 是唯一允许返回的全景检测框。"
            + "严格只输出JSON："
            + candidate_json
            + "无候选点时："
            '{"walkable":false,"action":"rotate","backup_required":false,'
            '"direction":"left","rotate_deg":30,"mission_complete":false,'
            '"confidence":0.8,"reason":"正前方无可用地面通道"}'
            "需要后退时："
            '{"walkable":false,"action":"backup","backup_required":true,'
            '"backup_distance_m":0.3,"mission_complete":false,'
            '"confidence":0.8,'
            '"reason":"前方通道封死，需要后退恢复通行空间"}'
            "已完成指令时："
            '{"walkable":false,"action":"stop","backup_required":false,'
            '"mission_complete":true,"confidence":0.9,'
            '"reason":"已到达指令目标"}'
            + bev_scene_explanation
            + output_note
        )
        self.get_logger().info(
            "VLM %d-image input: %s"
            % (len(query_images), " | ".join(frame_lines))
        )
        started = time.monotonic()
        query_diagnostics = {}
        if cancelled():
            return cancelled_result()
        decision = query_json(
            self.args,
            prompt,
            query_images,
            diagnostics=query_diagnostics,
            max_tokens=512,
        )
        if cancelled():
            return cancelled_result()
        detected_target = self.update_detected_target_from_decision(
            decision,
            panorama_snapshot if panorama_rule else None,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        self.publish_vlm_reasoning(
            query_diagnostics,
            decision,
            selection_mode=selection_mode,
            attempt=1,
            elapsed_ms=elapsed_ms,
        )
        candidate_selection = selection_mode in (
            "bev",
            "panorama",
            "fused",
            "agent",
        )
        agent_geometric_candidate = None
        if candidate_selection:
            pre_action = str(decision.get("action", "none")).strip().lower()
            pre_walkable_value = decision.get("walkable", False)
            if isinstance(pre_walkable_value, str):
                pre_walkable = pre_walkable_value.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
            else:
                pre_walkable = bool(pre_walkable_value)
            retry_reason = None
            if pre_action in ("", "none") and pre_walkable:
                if selection_mode == "agent":
                    agent_validation = validate_agent_selection_decision(
                        decision,
                        bev_candidates,
                        panorama_candidates,
                        agent_global_observations.get(
                            "geometric_masks"
                        ),
                        agent_global_observations.get(
                            "geometric_meta"
                        ),
                        agent_global_observations.get(
                            "semantic_objects"
                        )
                        or semantic_objects,
                        min_geometric_range_m=getattr(
                            self.args,
                            "geometric_click_min_range_m",
                            0.35,
                        ),
                        max_geometric_range_m=getattr(
                            self.args,
                            "geometric_click_max_range_m",
                            5.5,
                        ),
                        geometric_clearance_m=getattr(
                            self.args,
                            "geometric_click_clearance_m",
                            0.28,
                        ),
                        geometric_semantic_clearance_m=getattr(
                            self.args,
                            "geometric_click_semantic_clearance_m",
                            0.5,
                        ),
                    )
                    route_source = agent_validation["route_source"]
                    candidate_id = agent_validation["candidate_id"]
                    if (
                        route_source == "geometric"
                        and not agent_validation["error"]
                    ):
                        agent_geometric_candidate = dict(
                            agent_validation["candidate"]
                        )
                    retry_reason = (
                        agent_validation["error"] or None
                    )
                else:
                    candidate_id = decision.get("candidate_id")
                    active_candidates = (
                        panorama_candidates
                        if selection_mode == "panorama"
                        else bev_candidates
                    )
                    valid_ids = {
                        int(item["id"]) for item in active_candidates
                    }
                    if candidate_id is not None:
                        try:
                            candidate_id = int(candidate_id)
                        except (TypeError, ValueError):
                            candidate_id = -1
                        if candidate_id not in valid_ids:
                            retry_reason = (
                                "候选 candidate_id=%s 不存在"
                                % candidate_id
                            )
                    elif (
                        selection_mode == "bev"
                        and not using_hsgm
                        and "bev_x" in decision
                        and "bev_y" in decision
                        and bev_image is not None
                    ):
                        try:
                            check_x = float(decision["bev_x"])
                            check_y = float(decision["bev_y"])
                            if check_x > 1.0 or check_y > 1.0:
                                check_x /= bev_image.shape[1]
                                check_y /= bev_image.shape[0]
                            support, _ = bev_road_support(
                                bev_image,
                                check_x,
                                check_y,
                            )
                            if support < 0.55:
                                retry_reason = (
                                    "道路颜色支持率只有 %.2f"
                                    % support
                                )
                        except (TypeError, ValueError) as exc:
                            retry_reason = (
                                "坐标格式无效: %s" % exc
                            )
                    else:
                        retry_reason = "没有返回 candidate_id"
            if retry_reason is not None:
                self.get_logger().warning(
                    "Rejecting %s target: %s; requesting one correction"
                    % (selection_mode, retry_reason)
                )
                if selection_mode == "agent":
                    image_number = "几何全局 BEV 地图"
                    selection_clause = (
                        "优先选择一个位于浅灰色连通道路内部的 "
                        "geometric_x、geometric_y，并返回 "
                        "route_source=geometric；也可以从实际存在的 H# "
                        "返回 hsgm，或从 P# 返回 panorama，candidate_id "
                        "只填写对应 H/P 后面的整数。"
                    )
                else:
                    image_number = (
                        "IMAGE 3 PANORAMA"
                        if selection_mode == "panorama"
                        else "IMAGE 2"
                    )
                    selection_clause = (
                        "必须选择一个实际存在的 candidate_id。"
                    )
                correction_prompt = prompt + (
                    "\n上一次返回的选点无效：%s。请重新观察 "
                    "%s 的道路结构。%s不要照抄示例坐标或编号，也不要返回"
                    "整张图片坐标、世界坐标、道路边缘、障碍物或未知区域。"
                    "如果没有可靠的可达路面点，返回旋转或后退。严格按原 JSON "
                    "格式输出。\n"
                    % (
                        retry_reason,
                        image_number,
                        selection_clause,
                    )
                )
                retry_started = time.monotonic()
                retry_diagnostics = {}
                if cancelled():
                    return cancelled_result()
                decision = query_json(
                    self.args,
                    correction_prompt,
                    query_images,
                    diagnostics=retry_diagnostics,
                    max_tokens=512,
                )
                if cancelled():
                    return cancelled_result()
                detected_target = (
                    self.update_detected_target_from_decision(
                        decision,
                        panorama_snapshot
                        if panorama_rule
                        else None,
                    )
                )
                retry_elapsed_ms = (
                    time.monotonic() - retry_started
                ) * 1000.0
                elapsed_ms += retry_elapsed_ms
                self.publish_vlm_reasoning(
                    retry_diagnostics,
                    decision,
                    selection_mode=selection_mode,
                    attempt=2,
                    elapsed_ms=retry_elapsed_ms,
                )
                if selection_mode == "agent":
                    final_action = str(
                        decision.get("action", "none")
                    ).strip().lower()
                    final_walkable_value = decision.get(
                        "walkable", False
                    )
                    if isinstance(final_walkable_value, str):
                        final_walkable = (
                            final_walkable_value.strip().lower()
                            in ("1", "true", "yes")
                        )
                    else:
                        final_walkable = bool(final_walkable_value)
                    final_route_source, _ = (
                        parse_agent_candidate_choice(decision)
                    )
                    if final_action in ("", "none") and (
                        final_walkable
                        or final_route_source == "geometric"
                    ):
                        final_validation = (
                            validate_agent_selection_decision(
                                decision,
                                bev_candidates,
                                panorama_candidates,
                                agent_global_observations.get(
                                    "geometric_masks"
                                ),
                                agent_global_observations.get(
                                    "geometric_meta"
                                ),
                                agent_global_observations.get(
                                    "semantic_objects"
                                )
                                or semantic_objects,
                                min_geometric_range_m=getattr(
                                    self.args,
                                    "geometric_click_min_range_m",
                                    0.35,
                                ),
                                max_geometric_range_m=getattr(
                                    self.args,
                                    "geometric_click_max_range_m",
                                    5.5,
                                ),
                                geometric_clearance_m=getattr(
                                    self.args,
                                    "geometric_click_clearance_m",
                                    0.28,
                                ),
                                geometric_semantic_clearance_m=getattr(
                                    self.args,
                                    "geometric_click_semantic_clearance_m",
                                    0.5,
                                ),
                            )
                        )
                        agent_geometric_candidate = None
                        if (
                            final_validation["route_source"]
                            == "geometric"
                        ):
                            if final_validation["error"]:
                                raise RuntimeError(
                                    "VLM geometric map point remained "
                                    "invalid after correction: %s"
                                    % final_validation["error"]
                                )
                            agent_geometric_candidate = dict(
                                final_validation["candidate"]
                            )
        action = str(decision.get("action", "none")).strip().lower()
        mission_complete_value = decision.get(
            "mission_complete", False
        )
        if isinstance(mission_complete_value, str):
            mission_complete = (
                mission_complete_value.strip().lower()
                in ("1", "true", "yes")
            )
        else:
            mission_complete = bool(mission_complete_value)
        if action in ("stop", "complete", "arrived", "mission_complete"):
            mission_complete = True
        if (
            mission_complete
            and navigation_instruction
            and not subtask_active
        ):
            return {
                "ok": True,
                "walkable": False,
                "action": "mission_complete",
                "mission_complete": True,
                "navigation_instruction": navigation_instruction,
                "goal_publishing": False,
                "confidence": max(
                    0.0,
                    min(1.0, float(decision.get("confidence", 0.0))),
                ),
                "reason": str(
                    decision.get("reason", "已到达指令目标")
                )[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }
        walkable_value = decision.get("walkable", False)
        if isinstance(walkable_value, str):
            walkable = walkable_value.strip().lower() in (
                "1",
                "true",
                "yes",
            )
        else:
            walkable = bool(walkable_value)
        if action in ("turn", "look_around", "look-around"):
            action = "rotate"
        backup_value = decision.get("backup_required", False)
        if isinstance(backup_value, str):
            backup_required = backup_value.strip().lower() in (
                "1",
                "true",
                "yes",
            )
        else:
            backup_required = bool(backup_value)
        if action in ("backup", "reverse", "back") or backup_required:
            with self.lock:
                self.bev_display_target = None
                self.hsgm_display_target = None
                self.selected_panorama_target = None
            requested = decision.get(
                "backup_distance_m",
                decision.get("distance_m", self.args.backup_distance),
            )
            try:
                requested = float(requested)
            except (TypeError, ValueError):
                requested = self.args.backup_distance
            if not math.isfinite(requested):
                requested = self.args.backup_distance
            requested = max(
                self.args.backup_min_distance,
                min(self.args.backup_distance, requested),
            )
            return {
                "ok": True,
                "walkable": False,
                "action": "backup",
                "backup_required": True,
                "backup_requested_by_vlm": True,
                "backup_requested_m": round(requested, 3),
                "backup_distance_m": round(requested, 3),
                "goal_publishing": False,
                "confidence": max(
                    0.0,
                    min(1.0, float(decision.get("confidence", 0.0))),
                ),
                "reason": str(decision.get("reason", ""))[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }
        if action == "rotate" or not walkable:
            with self.lock:
                self.bev_display_target = None
                self.hsgm_display_target = None
                self.selected_panorama_target = None
            angle = decision.get(
                "rotate_deg",
                decision.get("rotation_deg", 30.0),
            )
            try:
                angle = float(angle)
            except (TypeError, ValueError):
                angle = 30.0
            if not math.isfinite(angle) or abs(angle) < 1e-6:
                angle = 30.0
            direction = str(
                decision.get("direction", "")
            ).strip().lower()
            if direction in ("left", "ccw", "counterclockwise"):
                angle = abs(angle)
            elif direction in ("right", "cw", "clockwise"):
                angle = -abs(angle)
            angle = max(
                -self.args.max_rotate_deg,
                min(self.args.max_rotate_deg, angle),
            )
            if abs(angle) < self.args.min_rotate_deg:
                angle = math.copysign(self.args.min_rotate_deg, angle)
            return {
                "ok": True,
                "walkable": False,
                "action": "rotate",
                "rotate_deg": round(angle, 2),
                "rotation_started": False,
                "goal_publishing": False,
                "reason": str(decision.get("reason", ""))[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }

        target_mode = selection_mode
        agent_route_source = ""
        if selection_mode == "agent":
            agent_route_source, agent_candidate_id = (
                parse_agent_candidate_choice(decision)
            )
            if agent_route_source == "geometric":
                if agent_geometric_candidate is None:
                    raise RuntimeError(
                        "Agent selected a geometric map point without a "
                        "validated road point"
                    )
                selected_candidate = dict(
                    agent_geometric_candidate
                )
                target = np.array(
                    [
                        float(selected_candidate["world_x"]),
                        float(selected_candidate["world_y"]),
                        float(
                            selected_candidate.get(
                                "world_z", 0.0
                            )
                        ),
                    ],
                    dtype=np.float64,
                )
                try:
                    normal, offset, _ = self.ground_plane()
                    if abs(float(normal[2])) > 1e-4:
                        target[2] = -(
                            offset
                            + normal[0] * target[0]
                            + normal[1] * target[1]
                        ) / normal[2]
                except Exception:
                    pass
                if latest_odom is not None:
                    position = latest_odom.pose.pose.position
                    robot_origin = np.array(
                        [
                            float(position.x),
                            float(position.y),
                            float(position.z),
                        ],
                        dtype=np.float64,
                    )
                else:
                    robot_origin = np.array(
                        [
                            float(
                                agent_global_observations[
                                    "geometric_meta"
                                ].get("robot_x", 0.0)
                            ),
                            float(
                                agent_global_observations[
                                    "geometric_meta"
                                ].get("robot_y", 0.0)
                            ),
                            float(
                                agent_global_observations[
                                    "geometric_meta"
                                ].get("robot_z", 0.0)
                            ),
                        ],
                        dtype=np.float64,
                    )
                target_distance = math.hypot(
                    float(target[0] - robot_origin[0]),
                    float(target[1] - robot_origin[1]),
                )
                with self.lock:
                    self.bev_display_target = None
                    self.hsgm_display_target = (
                        float(target[0]),
                        float(target[1]),
                    )
                    self.selected_panorama_target = None
                    self.last_observation_selection = {}
                self.get_logger().info(
                    "Navigation agent selected free Geometric Global "
                    "BEV point=(%.3f, %.3f), world=[%.3f, %.3f], "
                    "clearance=%.2f m"
                    % (
                        selected_candidate["bev_x"],
                        selected_candidate["bev_y"],
                        target[0],
                        target[1],
                        selected_candidate.get("clearance_m", 0.0),
                    )
                )
                return {
                    "ok": True,
                    "walkable": True,
                    "action": "none",
                    "goal_publishing": False,
                    "bev_pixel": [
                        int(selected_candidate["canvas_u"]),
                        int(selected_candidate["canvas_v"]),
                    ],
                    "bev_pixel_normalized": [
                        round(
                            float(selected_candidate["bev_x"]),
                            5,
                        ),
                        round(
                            float(selected_candidate["bev_y"]),
                            5,
                        ),
                    ],
                    "geometric_x": round(
                        float(selected_candidate["bev_x"]),
                        6,
                    ),
                    "geometric_y": round(
                        float(selected_candidate["bev_y"]),
                        6,
                    ),
                    "geometric_clicked": True,
                    "candidate_id": None,
                    "agent_mode": True,
                    "route_source": "geometric",
                    "selected_map_source": "geometric_global_bev",
                    "coordinate_space": (
                        "geometric_global_bev_click"
                    ),
                    "target_xyz": [
                        round(float(value), 4) for value in target
                    ],
                    "robot_origin": [
                        round(float(value), 4)
                        for value in robot_origin
                    ],
                    "range_origin": self.args.distance_frame,
                    "target_source": "geometric_global_click",
                    "target_distance_m": round(
                        target_distance, 3
                    ),
                    "target_slant_range_m": round(
                        target_distance, 3
                    ),
                    "bev_forward_m": selected_candidate.get(
                        "forward_m"
                    ),
                    "bev_left_m": selected_candidate.get("left_m"),
                    "geometric_clearance_m": (
                        selected_candidate.get("clearance_m")
                    ),
                    "global_plan": {
                        "source": "bev_geometric_astar",
                        "points": int(
                            selected_candidate.get(
                                "global_plan_points", 0
                            )
                        ),
                        "waypoints": int(
                            selected_candidate.get(
                                "global_plan_waypoint_count", 0
                            )
                        ),
                        "length_m": float(
                            selected_candidate.get(
                                "global_plan_length_m", 0.0
                            )
                        ),
                        "message": str(
                            selected_candidate.get(
                                "global_plan_message", ""
                            )
                        ),
                        "waypoint_xy": list(
                            selected_candidate.get(
                                "global_plan_waypoints", []
                            )
                        ),
                    },
                    "tf_latest": False,
                    "confidence": max(
                        0.0,
                        min(
                            1.0,
                            float(
                                decision.get("confidence", 0.0)
                            ),
                        ),
                    ),
                    "reason": str(
                        decision.get("reason", "")
                    )[:80],
                    "elapsed_ms": round(elapsed_ms, 1),
                }
            if agent_route_source == "hsgm":
                target_mode = "bev"
            elif agent_route_source == "panorama":
                target_mode = "panorama"
            else:
                raise RuntimeError(
                    "Agent returned invalid route_source"
                )

        if target_mode in ("panorama", "fused"):
            using_fused_selection = target_mode == "fused"
            active_candidates = (
                bev_candidates
                if using_fused_selection
                else panorama_candidates
            )
            candidate_id = (
                agent_candidate_id
                if selection_mode == "agent"
                else decision.get("candidate_id")
            )
            if candidate_id is None:
                raise RuntimeError(
                    "%s selection requires candidate_id"
                    % target_mode
                )
            try:
                candidate_id = int(candidate_id)
            except (TypeError, ValueError):
                candidate_id = -1
            selected_candidate = next(
                (
                    item
                    for item in active_candidates
                    if int(item["id"]) == candidate_id
                ),
                None,
            )
            if selected_candidate is None:
                raise RuntimeError(
                    "VLM selected nonexistent %s candidate_id=%s"
                    % (target_mode, candidate_id)
                )
            vlm_candidate_id = candidate_id
            observation_candidate, observation_debug = (
                self.select_target_observation_candidate(
                    active_candidates,
                    detected_target,
                    robot_pose,
                )
            )
            if (
                isinstance(detected_target, dict)
                and detected_target.get("world_xyz") is not None
                and observation_candidate is None
            ):
                return self.observation_unavailable_result(
                    detected_target,
                    observation_debug,
                    elapsed_ms,
                    vlm_candidate_id,
                )
            if observation_candidate is not None:
                selected_candidate = observation_candidate
                candidate_id = int(selected_candidate["id"])
            observation_goal = self.observation_goal_payload(
                selected_candidate,
                observation_debug,
                detected_target or {},
                vlm_candidate_id,
            )
            panorama_time = selected_candidate.get(
                "panorama_frame_stamp_ns"
            )
            target, debug = self.panorama_target_to_world(
                float(selected_candidate["forward_m"]),
                float(selected_candidate["left_m"]),
                panorama_time,
            )
            target_slant_range = float(
                np.linalg.norm(target - np.asarray(debug["robot_origin"]))
            )
            panorama_pixel = selected_candidate["panorama_pixel"]
            panorama_normalized = [
                round(float(selected_candidate["panorama_x"]), 5),
                round(float(selected_candidate["panorama_y"]), 5),
            ]
            target_xyz = [
                round(float(value), 4) for value in target
            ]
            target_source = (
                "safe_observation_waypoint"
                if observation_goal is not None
                else (
                    "fused_local_bev_waypoint"
                    if using_fused_selection
                    else (
                        "agent_panorama_waypoint"
                        if selection_mode == "agent"
                        else "panorama_rgb_waypoint"
                    )
                )
            )
            selected_state = {
                "candidate_id": candidate_id,
                "forward_m": float(selected_candidate["forward_m"]),
                "left_m": float(selected_candidate["left_m"]),
                "panorama_x": panorama_normalized[0],
                "panorama_y": panorama_normalized[1],
                "panorama_pixel": [
                    int(panorama_pixel[0]),
                    int(panorama_pixel[1]),
                ],
                "panorama_frame_stamp_ns": panorama_time,
                "fusion_source_stamps_ns": dict(
                    selected_candidate.get(
                        "fusion_source_stamps_ns",
                    )
                    or {}
                ),
                "fused_bev_pixel": list(
                    selected_candidate.get("fused_bev_pixel")
                    or []
                ),
                "target_xyz": list(target_xyz),
                "target_source": target_source,
            }
            with self.lock:
                self.bev_display_target = None
                self.hsgm_display_target = (
                    None
                    if observation_goal is None
                    else (float(target[0]), float(target[1]))
                )
                self.selected_panorama_target = dict(selected_state)
                self.last_observation_selection = dict(
                    observation_goal or {}
                )
            wake_event = getattr(
                self,
                "panorama_overlay_wake_event",
                None,
            )
            if wake_event is not None:
                wake_event.set()
            if observation_goal is not None:
                self.get_logger().info(
                    "Target %s at %s: planner destination corrected from "
                    "VLM candidate #%s to safe observation candidate #%s "
                    "(target distance %.2fm, standoff %.2fm)"
                    % (
                        observation_goal["target_label"],
                        observation_goal["target_world_xyz"][:2],
                        observation_goal[
                            "vlm_selected_candidate_id"
                        ],
                        observation_goal["candidate_id"],
                        observation_goal[
                            "selected_target_distance_m"
                        ],
                        observation_goal["standoff_m"],
                    )
                )
            if selection_mode == "agent":
                self.get_logger().info(
                    "Navigation agent selected route_source=panorama "
                    "candidate_id=%d"
                    % candidate_id
                )
            return {
                "ok": True,
                "walkable": True,
                "action": "none",
                "goal_publishing": False,
                "panorama_pixel": [
                    int(panorama_pixel[0]),
                    int(panorama_pixel[1]),
                ],
                "panorama_pixel_normalized": panorama_normalized,
                "candidate_id": candidate_id,
                "coordinate_space": (
                    "fused_local_bev_selection"
                    if using_fused_selection
                    else (
                        "agent_panorama_selection"
                        if selection_mode == "agent"
                        else "fused_local_bev_panorama_projection"
                    )
                ),
                "agent_mode": selection_mode == "agent",
                "route_source": (
                    agent_route_source
                    if selection_mode == "agent"
                    else ""
                ),
                "selected_map_source": (
                    "fused_local_bev"
                    if using_fused_selection
                    else "panorama"
                ),
                "fused_bev_selected": using_fused_selection,
                "fused_bev_pixel": list(
                    selected_candidate.get("fused_bev_pixel")
                    or []
                ),
                "fused_bev_pixel_normalized": [
                    selected_candidate.get("fused_bev_x"),
                    selected_candidate.get("fused_bev_y"),
                ],
                "panorama_frame_stamp_ns": panorama_time,
                "fusion_source_stamps_ns": dict(
                    selected_candidate.get(
                        "fusion_source_stamps_ns",
                    )
                    or {}
                ),
                "target_xyz": list(target_xyz),
                "robot_origin": debug["robot_origin"],
                "range_origin": self.args.distance_frame,
                "target_source": target_source,
                "detected_target": self.detected_target_payload(
                    detected_target
                ),
                "observation_goal": observation_goal,
                "target_distance_m": debug["target_distance_m"],
                "target_slant_range_m": round(
                    target_slant_range,
                    3,
                ),
                "panorama_forward_m": selected_candidate[
                    "forward_m"
                ],
                "panorama_left_m": selected_candidate["left_m"],
                "panorama_bearing_deg": selected_candidate[
                    "bearing_deg"
                ],
                "panorama_radius_m": selected_candidate["radius_m"],
                "panorama_visual_margin_m": selected_candidate.get(
                    "visual_margin_m",
                    0.0,
                ),
                "panorama_visual_ground_support": selected_candidate.get(
                    "visual_ground_support",
                    selected_candidate.get(
                        "panorama_visual_support",
                        0.0,
                    ),
                ),
                "tf_latest": debug["tf_latest"],
                "confidence": max(
                    0.0,
                    min(
                        1.0,
                        float(decision.get("confidence", 0.0)),
                    ),
                ),
                "reason": str(
                    decision.get("reason", "")
                )[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }

        if target_mode == "bev":
            candidate_id = (
                agent_candidate_id
                if selection_mode == "agent"
                else decision.get("candidate_id")
            )
            if using_hsgm:
                if candidate_id is None:
                    raise RuntimeError(
                        "HSGM selection requires candidate_id"
                    )
                try:
                    candidate_id = int(candidate_id)
                except (TypeError, ValueError):
                    candidate_id = -1
                selected_candidate = next(
                    (
                        item
                        for item in bev_candidates
                        if int(item["id"]) == candidate_id
                    ),
                    None,
                )
                if selected_candidate is None:
                    raise RuntimeError(
                        "VLM selected nonexistent HSGM candidate_id=%s"
                        % candidate_id
                    )
                vlm_candidate_id = candidate_id
                observation_candidate, observation_debug = (
                    self.select_target_observation_candidate(
                        bev_candidates,
                        detected_target,
                        robot_pose,
                    )
                )
                if (
                    isinstance(detected_target, dict)
                    and detected_target.get("world_xyz") is not None
                    and observation_candidate is None
                ):
                    return self.observation_unavailable_result(
                        detected_target,
                        observation_debug,
                        elapsed_ms,
                        vlm_candidate_id,
                    )
                if observation_candidate is not None:
                    selected_candidate = observation_candidate
                    candidate_id = int(selected_candidate["id"])
                observation_goal = self.observation_goal_payload(
                    selected_candidate,
                    observation_debug,
                    detected_target or {},
                    vlm_candidate_id,
                )
                target = np.array(
                    [
                        float(selected_candidate["world_x"]),
                        float(selected_candidate["world_y"]),
                        float(selected_candidate.get("world_z", 0.0)),
                    ],
                    dtype=np.float64,
                )
                try:
                    normal, offset, _ = self.ground_plane()
                    if abs(float(normal[2])) > 1e-4:
                        target[2] = -(
                            offset
                            + normal[0] * target[0]
                            + normal[1] * target[1]
                        ) / normal[2]
                except Exception:
                    pass
                if latest_odom is not None:
                    position = latest_odom.pose.pose.position
                    robot_origin = np.array(
                        [
                            float(position.x),
                            float(position.y),
                            float(position.z),
                        ],
                        dtype=np.float64,
                    )
                else:
                    robot_origin = np.array(
                        [
                            float(bev_meta.get("robot_x", 0.0)),
                            float(bev_meta.get("robot_y", 0.0)),
                            float(bev_meta.get("robot_z", 0.0)),
                        ],
                        dtype=np.float64,
                    )
                target_distance = math.hypot(
                    float(target[0] - robot_origin[0]),
                    float(target[1] - robot_origin[1]),
                )
                if target_distance < max(self.args.min_target_range, 0.2):
                    raise RuntimeError(
                        "selected HSGM point is too close: %.3f m"
                        % target_distance
                    )
                if target_distance > self.args.max_target_distance:
                    raise RuntimeError(
                        "selected HSGM point is too far: %.3f m > %.3f m"
                        % (
                            target_distance,
                            self.args.max_target_distance,
                        )
                    )
                map_left, map_top, map_size, _ = bev_meta["map_rect"]
                scale = (
                    float(bev_image.shape[1])
                    / float(max(1, int(bev_meta.get("size", 1))))
                )
                hsgm_u = (
                    float(map_left)
                    + float(selected_candidate["bev_x"])
                    * (float(map_size) - 1.0)
                ) * scale
                hsgm_v = (
                    float(map_top)
                    + float(selected_candidate["bev_y"])
                    * (float(map_size) - 1.0)
                ) * scale
                with self.lock:
                    self.bev_display_target = None
                    self.hsgm_display_target = (
                        float(target[0]),
                        float(target[1]),
                    )
                    self.selected_panorama_target = None
                    self.last_observation_selection = dict(
                        observation_goal or {}
                    )
                if observation_goal is not None:
                    self.get_logger().info(
                        "Target %s at %s: planner destination corrected from "
                        "VLM candidate #%s to safe observation candidate #%s "
                        "(target distance %.2fm, standoff %.2fm)"
                        % (
                            observation_goal["target_label"],
                            observation_goal["target_world_xyz"][:2],
                            observation_goal[
                                "vlm_selected_candidate_id"
                            ],
                            observation_goal["candidate_id"],
                            observation_goal[
                                "selected_target_distance_m"
                            ],
                            observation_goal["standoff_m"],
                        )
                    )
                if selection_mode == "agent":
                    self.get_logger().info(
                        "Navigation agent selected route_source=hsgm "
                        "candidate_id=%d"
                        % candidate_id
                    )
                return {
                    "ok": True,
                    "walkable": True,
                    "action": "none",
                    "goal_publishing": False,
                    "bev_pixel": [
                        int(round(hsgm_u)),
                        int(round(hsgm_v)),
                    ],
                    "bev_pixel_normalized": [
                        round(float(selected_candidate["bev_x"]), 5),
                        round(float(selected_candidate["bev_y"]), 5),
                    ],
                    "candidate_id": candidate_id,
                    "agent_mode": selection_mode == "agent",
                    "route_source": (
                        agent_route_source
                        if selection_mode == "agent"
                        else ""
                    ),
                    "selected_map_source": "hsgm",
                    "coordinate_space": "hsgm_global_world_aligned",
                    "target_xyz": [
                        round(float(value), 4) for value in target
                    ],
                    "robot_origin": [
                        round(float(value), 4)
                        for value in robot_origin
                    ],
                    "range_origin": self.args.distance_frame,
                    "target_source": (
                        "safe_observation_waypoint"
                        if observation_goal is not None
                        else "hsgm_waypoint"
                    ),
                    "detected_target": self.detected_target_payload(
                        detected_target
                    ),
                    "observation_goal": observation_goal,
                    "target_distance_m": round(target_distance, 3),
                    "target_slant_range_m": round(target_distance, 3),
                    "bev_forward_m": selected_candidate.get(
                        "forward_m",
                    ),
                    "bev_left_m": selected_candidate.get("left_m"),
                    "bev_road_support": 1.0,
                    "tf_latest": False,
                    "confidence": max(
                        0.0,
                        min(
                            1.0,
                            float(decision.get("confidence", 0.0)),
                        ),
                    ),
                    "reason": str(
                        decision.get("reason", "")
                    )[:80],
                    "elapsed_ms": round(elapsed_ms, 1),
                }
            if candidate_id is not None:
                try:
                    candidate_id = int(candidate_id)
                except (TypeError, ValueError):
                    candidate_id = -1
                selected_candidate = next(
                    (
                        item
                        for item in bev_candidates
                        if int(item["id"]) == candidate_id
                    ),
                    None,
                )
                if selected_candidate is None:
                    raise RuntimeError(
                        "VLM selected nonexistent BEV candidate_id=%s"
                        % candidate_id
                    )
                bev_x = float(selected_candidate["bev_x"])
                bev_y = float(selected_candidate["bev_y"])
            else:
                if "bev_x" not in decision or "bev_y" not in decision:
                    raise RuntimeError(
                        "BEV selection mode requires candidate_id"
                    )
                bev_x = float(decision["bev_x"])
                bev_y = float(decision["bev_y"])
            if bev_x > 1.0 or bev_y > 1.0:
                if bev_image is None:
                    raise RuntimeError(
                        "BEV point is in pixels but BEV image is unavailable"
                    )
                bev_x /= bev_image.shape[1]
                bev_y /= bev_image.shape[0]
            bev_x = min(1.0, max(0.0, bev_x))
            bev_y = min(1.0, max(0.0, bev_y))
            road_support, road_pixel = bev_road_support(
                bev_image,
                bev_x,
                bev_y,
            )
            if road_support < 0.55:
                raise RuntimeError(
                    "VLM selected BEV point outside green road: "
                    "bev=(%.3f,%.3f) support=%.2f pixel=(%d,%d)"
                    % (
                        bev_x,
                        bev_y,
                        road_support,
                        road_pixel[0],
                        road_pixel[1],
                    )
                )
            target, debug = self.bev_target_to_world(
                bev_x,
                bev_y,
                bev_header,
            )
            robot_origin = debug["robot_origin"]
            slant_range = math.hypot(
                float(target[0] - robot_origin[0]),
                float(target[1] - robot_origin[1]),
            )
            with self.lock:
                self.bev_display_target = {
                    "bev_x": round(bev_x, 6),
                    "bev_y": round(bev_y, 6),
                }
            return {
                "ok": True,
                "walkable": True,
                "action": "none",
                "goal_publishing": False,
                "bev_pixel": [
                    int(round(bev_x * (bev_image.shape[1] - 1))),
                    int(round(bev_y * (bev_image.shape[0] - 1))),
                ],
                "bev_pixel_normalized": [
                    round(bev_x, 5),
                    round(bev_y, 5),
                ],
                "candidate_id": candidate_id,
                "target_xyz": [
                    round(float(value), 4) for value in target
                ],
                "robot_origin": robot_origin,
                "range_origin": self.args.distance_frame,
                "target_source": "bev_point",
                "target_distance_m": debug["target_distance_m"],
                "target_slant_range_m": round(slant_range, 3),
                "bev_forward_m": debug["bev_forward_m"],
                "bev_left_m": debug["bev_left_m"],
                "bev_road_support": round(road_support, 4),
                "tf_latest": debug["tf_latest"],
                "confidence": max(
                    0.0,
                    min(1.0, float(decision.get("confidence", 0.0))),
                ),
                "reason": str(decision.get("reason", ""))[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }

        if "x" not in decision or "y" not in decision:
            raise RuntimeError(
                "front-camera selection mode requires x and y"
            )
        with self.lock:
            self.bev_display_target = None
            self.hsgm_display_target = None
        x_norm = float(decision["x"])
        y_norm = float(decision["y"])
        if x_norm > 1.0 or y_norm > 1.0:
            x_norm /= image.shape[1]
            y_norm /= image.shape[0]
        x_norm = min(1.0, max(0.0, x_norm))
        y_norm = min(1.0, max(0.0, y_norm))
        u = min(image.shape[1] - 1, max(0, int(round(x_norm * (image.shape[1] - 1)))))
        v = min(image.shape[0] - 1, max(0, int(round(y_norm * (image.shape[0] - 1)))))

        camera_matrix = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
        distortion = np.asarray(camera_info.d, dtype=np.float64).reshape(-1, 1)
        normalized = cv2.fisheye.undistortPoints(
            np.asarray([[[float(u), float(v)]]], dtype=np.float64),
            camera_matrix,
            distortion,
        ).reshape(2)
        ray_camera = np.array(
            [normalized[0], normalized[1], 1.0], dtype=np.float64
        )
        ray_camera /= np.linalg.norm(ray_camera)

        camera_frame = header.frame_id or camera_info.header.frame_id
        query_time = Time.from_msg(header.stamp)
        transform, tf_latest = self.lookup_transform(camera_frame, query_time)
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        ray_world = rotation @ ray_camera
        ray_world /= np.linalg.norm(ray_world)

        ground_normal, ground_offset, ground_debug = self.ground_plane()
        denominator = float(np.dot(ground_normal, ray_world))
        if denominator >= -1e-5:
            raise RuntimeError("selected camera ray does not hit the ground")
        ray_length = -(
            float(np.dot(ground_normal, origin)) + ground_offset
        ) / denominator
        if ray_length < self.args.min_target_range:
            raise RuntimeError(
                "selected ground point is too close: %.3f m" % ray_length
            )
        if ray_length > self.args.max_range:
            raise RuntimeError(
                "ground intersection outside range: %.3f m" % ray_length
            )
        ground_intersection = origin + ray_length * ray_world
        target, target_debug = self.lidar_target_for_ray(
            origin,
            ray_world,
            ground_normal,
            ground_offset,
            ground_intersection,
            camera_frame,
            query_time,
            camera_info,
            np.asarray([u, v], dtype=np.float64),
        )
        camera_horizontal_range = math.hypot(
            float(target[0] - origin[0]),
            float(target[1] - origin[1]),
        )
        camera_slant_range = float(np.linalg.norm(target - origin))
        distance_transform, distance_tf_latest = self.lookup_transform(
            self.args.distance_frame, query_time
        )
        robot_origin = np.array(
            [
                distance_transform.transform.translation.x,
                distance_transform.transform.translation.y,
                distance_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        robot_horizontal_range = math.hypot(
            float(target[0] - robot_origin[0]),
            float(target[1] - robot_origin[1]),
        )
        robot_slant_range = float(np.linalg.norm(target - robot_origin))
        if robot_horizontal_range > self.args.max_target_distance:
            raise RuntimeError(
                "selected target is too far from dog center: %.3f m > %.3f m"
                % (
                    robot_horizontal_range,
                    self.args.max_target_distance,
                )
            )
        return {
            "ok": True,
            "walkable": True,
            "action": "none",
            "goal_publishing": False,
            "pixel": [u, v],
            "pixel_normalized": [round(x_norm, 5), round(y_norm, 5)],
            "target_xyz": [round(float(value), 4) for value in target],
            "camera_origin": [round(float(value), 4) for value in origin],
            "robot_origin": [
                round(float(value), 4) for value in robot_origin
            ],
            "range_origin": self.args.distance_frame,
            "ray_camera": [round(float(value), 6) for value in ray_camera],
            "ray_world": [round(float(value), 6) for value in ray_world],
            "target_distance_m": round(robot_horizontal_range, 3),
            "target_slant_range_m": round(robot_slant_range, 3),
            "camera_target_distance_m": round(camera_horizontal_range, 3),
            "camera_target_slant_range_m": round(camera_slant_range, 3),
            "target_source": target_debug["source"],
            "ground_intersection_xyz": [
                round(float(value), 4) for value in ground_intersection
            ],
            "lidar_target": target_debug,
            "ground_plane": ground_debug,
            "locked": False,
            "confidence": max(
                0.0, min(1.0, float(decision.get("confidence", 0.0)))
            ),
            "reason": str(decision.get("reason", ""))[:80],
            "tf_latest": tf_latest,
            "distance_tf_latest": distance_tf_latest,
            "elapsed_ms": round(elapsed_ms, 1),
        }

    def lookup_transform(self, source_frame, stamp):
        tf_latest = False
        try:
            transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                source_frame,
                stamp,
                timeout=Duration(seconds=0.3),
            )
        except TransformException:
            transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                source_frame,
                Time(),
                timeout=Duration(seconds=0.5),
            )
            tf_latest = True
        return transform, tf_latest

    def bev_target_to_world(self, bev_x, bev_y, bev_header):
        bev_x = min(1.0, max(0.0, float(bev_x)))
        bev_y = min(1.0, max(0.0, float(bev_y)))
        query_time = Time.from_msg(bev_header.stamp)
        transform, tf_latest = self.lookup_transform(
            self.args.distance_frame,
            query_time,
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        forward = (0.5 - bev_y) * self.args.bev_range_m
        left = (0.5 - bev_x) * self.args.bev_range_m
        local_target = np.array([forward, left, 0.0], dtype=np.float64)
        world_target = origin + rotation @ local_target
        try:
            normal, offset, _ = self.ground_plane()
            if abs(float(normal[2])) > 1e-4:
                world_target[2] = -(
                    offset
                    + normal[0] * world_target[0]
                    + normal[1] * world_target[1]
                ) / normal[2]
        except Exception:
            world_target[2] = origin[2]
        horizontal_range = math.hypot(
            float(world_target[0] - origin[0]),
            float(world_target[1] - origin[1]),
        )
        if horizontal_range < max(self.args.min_target_range, 0.2):
            raise RuntimeError(
                "selected BEV point is too close: %.3f m"
                % horizontal_range
            )
        if horizontal_range > self.args.max_target_distance:
            raise RuntimeError(
                "selected BEV point is too far: %.3f m > %.3f m"
                % (horizontal_range, self.args.max_target_distance)
            )
        return world_target, {
            "bev_x": round(bev_x, 5),
            "bev_y": round(bev_y, 5),
            "bev_forward_m": round(forward, 3),
            "bev_left_m": round(left, 3),
            "tf_latest": tf_latest,
            "robot_origin": [
                round(float(value), 4) for value in origin
            ],
            "target_distance_m": round(horizontal_range, 3),
        }

    def panorama_target_to_world(
        self,
        forward_m,
        left_m,
        panorama_header,
        max_distance_m=None,
    ):
        """Lift an RGB-derived panoramic ground point into the world frame."""
        forward = float(forward_m)
        left = float(left_m)
        if not (
            math.isfinite(forward)
            and math.isfinite(left)
        ):
            raise RuntimeError(
                "panorama candidate has invalid local coordinates"
            )
        if panorama_header is None:
            query_time = Time()
        elif hasattr(panorama_header, "stamp"):
            query_time = Time.from_msg(panorama_header.stamp)
        else:
            query_time = Time(
                nanoseconds=int(panorama_header)
            )
        transform, tf_latest = self.lookup_transform(
            self.args.distance_frame,
            query_time,
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        world_target = (
            origin
            + rotation
            @ np.array([forward, left, 0.0], dtype=np.float64)
        )
        ground_source = "ground_plane"
        try:
            normal, offset, _ = self.ground_plane()
            if abs(float(normal[2])) > 1e-4:
                world_target[2] = -(
                    offset
                    + normal[0] * world_target[0]
                    + normal[1] * world_target[1]
                ) / normal[2]
            else:
                world_target[2] = origin[2]
                ground_source = "robot_origin"
        except Exception:
            world_target[2] = origin[2]
            ground_source = "robot_origin"

        horizontal_range = math.hypot(forward, left)
        if horizontal_range < max(
            self.args.min_target_range,
            0.2,
        ):
            raise RuntimeError(
                "selected panorama point is too close: %.3f m"
                % horizontal_range
            )
        maximum_distance = (
            float(self.args.max_target_distance)
            if max_distance_m is None
            else float(max_distance_m)
        )
        if horizontal_range > maximum_distance:
            raise RuntimeError(
                "selected panorama point is too far: %.3f m > %.3f m"
                % (horizontal_range, maximum_distance)
            )
        return world_target, {
            "panorama_forward_m": round(forward, 3),
            "panorama_left_m": round(left, 3),
            "tf_latest": tf_latest,
            "ground_source": ground_source,
            "robot_origin": [
                round(float(value), 4) for value in origin
            ],
            "target_distance_m": round(horizontal_range, 3),
        }

    def lidar_target_for_ray(
        self,
        origin,
        ray_world,
        ground_normal,
        ground_offset,
        ground_intersection,
        camera_frame,
        query_time,
        camera_info,
        selected_pixel,
    ):
        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            raise RuntimeError("no LiDAR cloud available for target selection")

        points = np.asarray(
            list(
                point_cloud2.read_points(
                    cloud,
                    field_names=("x", "y", "z"),
                    skip_nans=True,
                )
            ),
            dtype=np.float64,
        )
        if points.ndim != 2 or points.shape[0] < 50:
            raise RuntimeError("LiDAR cloud is too sparse for target selection")

        transform, tf_latest = self.lookup_transform(
            cloud_header.frame_id, Time.from_msg(cloud_header.stamp)
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        cloud_origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        points_world = points @ rotation.T + cloud_origin
        floor_error = np.abs(
            points_world @ ground_normal + ground_offset
        )
        floor_indices = np.flatnonzero(floor_error <= 0.15)

        try:
            world_to_camera = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                query_time,
                timeout=Duration(seconds=0.3),
            )
            world_to_camera_latest = False
        except TransformException:
            world_to_camera = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                Time(),
                timeout=Duration(seconds=0.5),
            )
            world_to_camera_latest = True
        camera_rotation = quaternion_matrix(
            world_to_camera.transform.rotation
        )
        camera_translation = np.array(
            [
                world_to_camera.transform.translation.x,
                world_to_camera.transform.translation.y,
                world_to_camera.transform.translation.z,
            ],
            dtype=np.float64,
        )
        points_camera = (
            points_world @ camera_rotation.T + camera_translation
        )
        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        pixel_error = np.full(len(points_world), np.inf, dtype=np.float64)
        forward = points_camera[:, 2] > 0.05
        if np.any(forward):
            projected, _ = cv2.fisheye.projectPoints(
                points_camera[forward].reshape(-1, 1, 3),
                np.zeros((3, 1), dtype=np.float64),
                np.zeros((3, 1), dtype=np.float64),
                camera_matrix,
                distortion,
            )
            projected = projected.reshape(-1, 2)
            finite = np.all(np.isfinite(projected), axis=1)
            finite_indices = np.flatnonzero(forward)[finite]
            pixel_error[finite_indices] = np.linalg.norm(
                projected[finite] - selected_pixel[np.newaxis, :],
                axis=1,
            )

        support_distance = None
        matched_floor_indices = floor_indices[
            pixel_error[floor_indices] <= 20.0
        ]
        if matched_floor_indices.size:
            support_distance = float(
                np.min(
                    np.linalg.norm(
                        points_world[matched_floor_indices]
                        - ground_intersection,
                        axis=1,
                    )
                )
            )
        ground_horizontal_range = math.hypot(
            float(ground_intersection[0] - origin[0]),
            float(ground_intersection[1] - origin[1]),
        )
        support_limit = max(0.35, 0.20 * ground_horizontal_range)
        supported = (
            support_distance is not None and support_distance <= support_limit
        )
        debug = {
            "source": (
                "camera_ground_intersection"
                if supported
                else "camera_ground_intersection_sparse_lidar"
            ),
            "ground_support_distance_m": (
                None
                if support_distance is None
                else round(support_distance, 3)
            ),
            "ground_support_limit_m": round(support_limit, 3),
            "ground_support_available": supported,
            "support_points": int(matched_floor_indices.size),
            "support_pixel_error_px": (
                None
                if not matched_floor_indices.size
                else round(
                    float(np.min(pixel_error[matched_floor_indices])), 3
                )
            ),
            "cloud_points": int(len(points)),
            "cloud_age_s": round(
                max(
                    0.0,
                    self.get_clock().now().nanoseconds * 1e-9
                    - Time.from_msg(cloud_header.stamp).nanoseconds * 1e-9,
                ),
                3,
            ),
            "tf_latest": tf_latest,
            "camera_tf_latest": world_to_camera_latest,
        }
        return ground_intersection, debug

    def reproject_locked_result(self, result, header, camera_info):
        target_world = np.asarray(result["target_xyz"], dtype=np.float64)
        camera_frame = header.frame_id or camera_info.header.frame_id
        query_time = Time.from_msg(header.stamp)
        tf_latest = False
        try:
            transform = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                query_time,
                timeout=Duration(seconds=0.05),
            )
        except TransformException:
            transform = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            tf_latest = True

        rotation = quaternion_matrix(transform.transform.rotation)
        translation = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_camera = rotation @ target_world + translation
        try:
            robot_transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                self.args.distance_frame,
                query_time,
                timeout=Duration(seconds=0.05),
            )
            robot_tf_latest = False
        except TransformException:
            robot_transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                self.args.distance_frame,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            robot_tf_latest = True
        robot_origin = np.array(
            [
                robot_transform.transform.translation.x,
                robot_transform.transform.translation.y,
                robot_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_from_robot = target_world - robot_origin
        target_from_camera = target_camera
        projected = dict(result)
        projected["reprojected"] = True
        projected["reprojection_tf_latest"] = tf_latest
        projected["robot_origin"] = [
            round(float(value), 4) for value in robot_origin
        ]
        projected["range_origin"] = self.args.distance_frame
        projected["target_distance_m"] = round(
            float(np.linalg.norm(target_from_robot[:2])), 3
        )
        projected["target_slant_range_m"] = round(
            float(np.linalg.norm(target_from_robot)), 3
        )
        projected["camera_target_distance_m"] = round(
            float(np.linalg.norm(target_from_camera[:2])), 3
        )
        projected["camera_target_slant_range_m"] = round(
            float(np.linalg.norm(target_from_camera)), 3
        )
        projected["distance_tf_latest"] = robot_tf_latest
        projected["visible"] = False
        if target_camera[2] <= 0.05:
            projected["pixel"] = None
            return projected

        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        image_point, _ = cv2.fisheye.projectPoints(
            target_camera.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            camera_matrix,
            distortion,
        )
        u, v = image_point.reshape(2)
        if not np.isfinite(u) or not np.isfinite(v):
            projected["pixel"] = None
            return projected
        u_int = int(round(float(u)))
        v_int = int(round(float(v)))
        projected["pixel"] = [u_int, v_int]
        projected["visible"] = (
            0 <= u_int < camera_info.width
            and 0 <= v_int < camera_info.height
        )
        return projected

    def ground_plane(self):
        if self.args.ground_z is not None:
            return (
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                -float(self.args.ground_z),
                {
                    "source": "argument",
                    "z": round(float(self.args.ground_z), 4),
                    "normal": [0.0, 0.0, 1.0],
                },
            )

        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            raise RuntimeError("no LiDAR cloud available for ground estimation")
        try:
            points = np.asarray(
                list(
                    point_cloud2.read_points(
                        cloud,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            raise RuntimeError("cannot read LiDAR cloud: %s" % exc)
        if points.ndim != 2 or points.shape[0] < 50:
            raise RuntimeError("LiDAR cloud is too sparse for ground estimation")

        transform, tf_latest = self.lookup_transform(
            cloud_header.frame_id, Time.from_msg(cloud_header.stamp)
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        points_world = points @ rotation.T + origin
        radius = np.hypot(
            points_world[:, 0] - origin[0],
            points_world[:, 1] - origin[1],
        )
        ground_candidates = points_world[
            (radius > 0.45)
            & (radius < 6.0)
            & (points_world[:, 2] < origin[2] - 0.15)
        ]
        if len(ground_candidates) < 30:
            raise RuntimeError("not enough nearby points to estimate the ground")

        z_values = ground_candidates[:, 2]
        lower = min(float(np.percentile(z_values, 1)) - 0.04, origin[2] - 1.2)
        upper = float(origin[2] - 0.15)
        bins = np.arange(lower, upper + 0.0201, 0.02)
        counts, edges = np.histogram(z_values, bins=bins)
        if len(counts) < 9:
            raise RuntimeError("LiDAR ground histogram is too short")
        smoothed = np.convolve(counts, np.ones(5, dtype=np.int64), mode="same")
        minimum = max(25, int(0.40 * float(np.max(smoothed))))
        peak_indices = [
            index
            for index in range(2, len(smoothed) - 2)
            if smoothed[index] >= minimum
            and smoothed[index] >= smoothed[index - 2]
            and smoothed[index] >= smoothed[index + 2]
        ]
        if not peak_indices:
            raise RuntimeError("LiDAR ground histogram has no stable peak")
        groups = [[peak_indices[0]]]
        for index in peak_indices[1:]:
            if float(edges[index] - edges[groups[-1][-1]]) <= 0.10:
                groups[-1].append(index)
            else:
                groups.append([index])
        floor_group = min(
            groups, key=lambda group: float(np.mean([edges[index] for index in group]))
        )
        group_peak = max(floor_group, key=lambda index: int(smoothed[index]))
        run_low = float(edges[group_peak]) - 0.045
        run_high = float(edges[group_peak]) + 0.045
        inliers = ground_candidates[
            (ground_candidates[:, 2] >= run_low)
            & (ground_candidates[:, 2] <= run_high)
        ]
        required_inliers = max(12, int(0.015 * len(points)))
        if len(inliers) < required_inliers:
            run_low = float(edges[group_peak]) - 0.08
            run_high = float(edges[group_peak]) + 0.08
            inliers = ground_candidates[
                (ground_candidates[:, 2] >= run_low)
                & (ground_candidates[:, 2] <= run_high)
            ]
        if len(inliers) < required_inliers:
            raise RuntimeError("LiDAR ground fit has too few inliers")

        design = np.column_stack(
            (inliers[:, 0], inliers[:, 1], np.ones(len(inliers)))
        )
        slope_x, slope_y, intercept = np.linalg.lstsq(
            design, inliers[:, 2], rcond=None
        )[0]
        normal_raw = np.array(
            [-slope_x, -slope_y, 1.0], dtype=np.float64
        )
        normal_norm = float(np.linalg.norm(normal_raw))
        normal = normal_raw / normal_norm
        offset = -float(intercept) / normal_norm
        ground_z = float(
            np.median(
                slope_x * inliers[:, 0]
                + slope_y * inliers[:, 1]
                + intercept
            )
        )
        if abs(float(normal[2])) < 0.98:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            ground_z = float(np.median(inliers[:, 2]))
            offset = -ground_z
        return (
            normal,
            offset,
            {
                "source": "lidar",
                "z": round(ground_z, 4),
                "normal": [round(float(value), 5) for value in normal],
                "inliers": int(len(inliers)),
                "cloud_points": int(len(points)),
                "tf_latest": tf_latest,
            },
        )

    def publish_result(self, result, image, header, republish=False):
        if not republish:
            self.status_pub.publish(
                String(data=json.dumps(result, ensure_ascii=False))
            )
        if not result.get("ok"):
            return

        annotated = self.add_object_detections(image.copy())
        if result.get("pixel"):
            u, v = result["pixel"]
            orange = (0, 165, 255)
            red = (35, 35, 255)
            halo = annotated.copy()
            cv2.circle(halo, (u, v), 34, orange, -1, cv2.LINE_AA)
            cv2.addWeighted(halo, 0.18, annotated, 0.82, 0.0, annotated)
            cv2.circle(annotated, (u, v), 30, (15, 15, 15), 8, cv2.LINE_AA)
            cv2.circle(annotated, (u, v), 30, orange, 4, cv2.LINE_AA)
            cv2.circle(annotated, (u, v), 17, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.circle(annotated, (u, v), 6, red, -1, cv2.LINE_AA)
            cv2.line(
                annotated,
                (u - 42, v),
                (u - 20, v),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.line(
                annotated,
                (u + 20, v),
                (u + 42, v),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.line(
                annotated,
                (u, v - 42),
                (u, v - 20),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.line(
                annotated,
                (u, v + 20),
                (u, v + 42),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            distance = float(result.get("target_distance_m", 0.0))
            confidence = 100.0 * float(result.get("confidence", 0.0))
            label = (
                "VLM SAFE OBSERVATION GOAL"
                if result.get("observation_goal")
                else "VLM FLOOR TARGET"
            )
            detail = "px (%d,%d)  DOG %.2f m  %.0f%%" % (
                u,
                v,
                distance,
                confidence,
            )
            label_x = max(12, min(image.shape[1] - 360, u + 46))
            label_y = max(60, min(image.shape[0] - 76, v - 82))
            cv2.rectangle(
                annotated,
                (label_x, label_y),
                (label_x + 336, label_y + 62),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(
                annotated,
                (label_x, label_y),
                (label_x + 336, label_y + 62),
                orange,
                2,
            )
            cv2.circle(
                annotated,
                (label_x + 20, label_y + 20),
                6,
                red,
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                label,
                (label_x + 34, label_y + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                detail,
                (label_x + 14, label_y + 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                orange,
                2,
                cv2.LINE_AA,
            )
        else:
            distance = float(result.get("target_distance_m", 0.0))
            message = "WAYPOINT OUT OF VIEW  %.2f m" % distance
            if result.get("target_source") == "safe_observation_waypoint":
                target_label = str(
                    (result.get("observation_goal") or {}).get(
                        "target_label",
                        "TARGET",
                    )
                )
                message = (
                    "VLM: SAFE OBSERVE %s %.2f m - APPROVE"
                    % (target_label, distance)
                )
            elif result.get("target_source") == (
                "geometric_global_click"
            ):
                message = (
                    "VLM: GEOMETRIC MAP POINT %.2f m - APPROVE"
                    % distance
                )
            elif result.get("target_source") == "fused_local_bev_waypoint":
                message = (
                    "VLM: FUSED LOCAL BEV #%s -> PANORAMA "
                    "%.2f m - APPROVE"
                    % (
                        result.get("candidate_id", "?"),
                        distance,
                    )
                )
            elif result.get("target_source") in (
                "panorama_waypoint",
                "panorama_rgb_waypoint",
                "agent_panorama_waypoint",
            ):
                message = (
                    "VLM: PANORAMA WAYPOINT %.2f m - APPROVE"
                    % distance
                )
            elif result.get("bev_pixel_normalized"):
                message = "VLM: BEV WAYPOINT %.2f m - APPROVE" % distance
            elif result.get("pixel") is None:
                message = "WAYPOINT BEHIND CAMERA  %.2f m" % distance
            if result.get("action") == "backup":
                message = "VLM: BACKUP %.2f m - APPROVE" % float(
                    result.get("backup_distance_m", 0.0)
                )
            elif result.get("action") == "rotate":
                angle = float(result.get("rotate_deg", 0.0))
                side = "LEFT" if angle >= 0.0 else "RIGHT"
                message = "VLM: %s %.0f deg - APPROVE TO ROTATE" % (
                    side,
                    abs(angle),
                )
            box_width = min(image.shape[1] - 24, 430)
            box_left = (image.shape[1] - box_width) // 2
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (0, 165, 255),
                2,
            )
            cv2.putText(
                annotated,
                message,
                (box_left + 18, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        self.image_pub.publish(
            bgr_to_image_message(
                resize_display_image(
                    annotated,
                    self.args.display_image_width,
                ),
                header,
            )
        )

        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self.args.frame_id
        clear.header.stamp = self.get_clock().now().to_msg()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        if not result.get("walkable") or not result.get("target_xyz"):
            self.marker_pub.publish(markers)
            return

        target = result["target_xyz"]
        origin = result.get("camera_origin")
        if origin is None:
            origin = result.get("robot_origin", target)
        observation_goal = result.get("observation_goal")
        is_observation_goal = isinstance(observation_goal, dict)
        goal_color = (
            (0.10, 0.90, 0.20, 0.95)
            if is_observation_goal
            else (1.0, 0.05, 0.03, 0.95)
        )
        stamp = self.get_clock().now().to_msg()
        ray = Marker()
        ray.header.frame_id = self.args.frame_id
        ray.header.stamp = stamp
        ray.ns = "vlm_pixel_ray"
        ray.id = 1
        ray.type = Marker.LINE_LIST
        ray.action = Marker.ADD
        ray.pose.orientation.w = 1.0
        ray.scale.x = 0.025
        ray.color.r, ray.color.g, ray.color.b, ray.color.a = (
            1.0,
            0.75,
            0.05,
            0.95,
        )
        from geometry_msgs.msg import Point

        ray.points = [Point(x=origin[0], y=origin[1], z=origin[2]),
                      Point(x=target[0], y=target[1], z=target[2])]
        markers.markers.append(ray)

        base = Marker()
        base.header.frame_id = self.args.frame_id
        base.header.stamp = stamp
        base.ns = "vlm_pixel_target"
        base.id = 2
        base.type = Marker.CYLINDER
        base.action = Marker.ADD
        base.pose.position.x = target[0]
        base.pose.position.y = target[1]
        base.pose.position.z = target[2] + 0.015
        base.pose.orientation.w = 1.0
        base.scale.x = base.scale.y = 0.24
        base.scale.z = 0.03
        base.color.r, base.color.g, base.color.b, base.color.a = (
            goal_color
        )
        markers.markers.append(base)

        stem = Marker()
        stem.header.frame_id = self.args.frame_id
        stem.header.stamp = stamp
        stem.ns = "vlm_pixel_target"
        stem.id = 3
        stem.type = Marker.CYLINDER
        stem.action = Marker.ADD
        stem.pose.position.x = target[0]
        stem.pose.position.y = target[1]
        stem.pose.position.z = target[2] + 0.4
        stem.pose.orientation.w = 1.0
        stem.scale.x = stem.scale.y = 0.06
        stem.scale.z = 0.8
        stem.color.r, stem.color.g, stem.color.b, stem.color.a = (
            goal_color
        )
        markers.markers.append(stem)

        head = Marker()
        head.header.frame_id = self.args.frame_id
        head.header.stamp = stamp
        head.ns = "vlm_pixel_target"
        head.id = 4
        head.type = Marker.SPHERE
        head.action = Marker.ADD
        head.pose.position.x = target[0]
        head.pose.position.y = target[1]
        head.pose.position.z = target[2] + 0.86
        head.pose.orientation.w = 1.0
        head.scale.x = head.scale.y = head.scale.z = 0.22
        head.color.r, head.color.g, head.color.b, head.color.a = (
            goal_color
        )
        markers.markers.append(head)

        if is_observation_goal:
            detected_world = (
                observation_goal.get("target_world_xyz") or []
            )
            if len(detected_world) >= 2:
                detected_x = float(detected_world[0])
                detected_y = float(detected_world[1])
                detected_z = (
                    float(detected_world[2])
                    if len(detected_world) > 2
                    else float(target[2])
                )
                link = Marker()
                link.header.frame_id = self.args.frame_id
                link.header.stamp = stamp
                link.ns = "vlm_observation_link"
                link.id = 15
                link.type = Marker.LINE_LIST
                link.action = Marker.ADD
                link.pose.orientation.w = 1.0
                link.scale.x = 0.035
                link.color.r = 0.10
                link.color.g = 0.90
                link.color.b = 0.20
                link.color.a = 0.95
                link.points = [
                    Point(
                        x=detected_x,
                        y=detected_y,
                        z=detected_z + 0.04,
                    ),
                    Point(
                        x=float(target[0]),
                        y=float(target[1]),
                        z=float(target[2]) + 0.04,
                    ),
                ]
                markers.markers.append(link)

                detected_base = Marker()
                detected_base.header.frame_id = self.args.frame_id
                detected_base.header.stamp = stamp
                detected_base.ns = "vlm_detected_target"
                detected_base.id = 20
                detected_base.type = Marker.CYLINDER
                detected_base.action = Marker.ADD
                detected_base.pose.position.x = detected_x
                detected_base.pose.position.y = detected_y
                detected_base.pose.position.z = detected_z + 0.015
                detected_base.pose.orientation.w = 1.0
                detected_base.scale.x = detected_base.scale.y = 0.20
                detected_base.scale.z = 0.03
                detected_base.color.r = 1.0
                detected_base.color.g = 0.20
                detected_base.color.b = 0.08
                detected_base.color.a = 0.95
                markers.markers.append(detected_base)

                detected_head = Marker()
                detected_head.header.frame_id = self.args.frame_id
                detected_head.header.stamp = stamp
                detected_head.ns = "vlm_detected_target"
                detected_head.id = 21
                detected_head.type = Marker.SPHERE
                detected_head.action = Marker.ADD
                detected_head.pose.position.x = detected_x
                detected_head.pose.position.y = detected_y
                detected_head.pose.position.z = detected_z + 0.55
                detected_head.pose.orientation.w = 1.0
                detected_head.scale.x = 0.16
                detected_head.scale.y = 0.16
                detected_head.scale.z = 0.16
                detected_head.color.r = 1.0
                detected_head.color.g = 0.20
                detected_head.color.b = 0.08
                detected_head.color.a = 0.95
                markers.markers.append(detected_head)

                detected_label = Marker()
                detected_label.header.frame_id = self.args.frame_id
                detected_label.header.stamp = stamp
                detected_label.ns = "vlm_detected_target"
                detected_label.id = 22
                detected_label.type = Marker.TEXT_VIEW_FACING
                detected_label.action = Marker.ADD
                detected_label.pose.position.x = detected_x
                detected_label.pose.position.y = detected_y
                detected_label.pose.position.z = detected_z + 0.82
                detected_label.pose.orientation.w = 1.0
                detected_label.scale.z = 0.18
                detected_label.color.r = 1.0
                detected_label.color.g = 0.35
                detected_label.color.b = 0.15
                detected_label.color.a = 0.98
                detected_label.text = "TARGET: %s" % str(
                    observation_goal.get(
                        "target_label",
                        "object",
                    )
                )
                markers.markers.append(detected_label)

        label = Marker()
        label.header.frame_id = self.args.frame_id
        label.header.stamp = stamp
        label.ns = "vlm_pixel_target"
        label.id = 5
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = target[0]
        label.pose.position.y = target[1]
        label.pose.position.z = target[2] + 1.08
        label.pose.orientation.w = 1.0
        label.scale.z = 0.18
        label.color.r, label.color.g, label.color.b, label.color.a = (
            1.0,
            0.2,
            0.1,
            0.98,
        )
        if is_observation_goal:
            label.text = "SAFE OBSERVE %s  %.2fm" % (
                observation_goal.get("target_label", "TARGET"),
                result["target_distance_m"],
            )
        elif result.get("pixel"):
            label.text = "VLM (%d,%d) DOG %.2fm" % (
                result["pixel"][0],
                result["pixel"][1],
                result["target_distance_m"],
            )
        else:
            label.text = "VLM TARGET DOG %.2fm" % result[
                "target_distance_m"
            ]
        markers.markers.append(label)
        if not republish:
            self.marker_pub.publish(markers)
            self.get_logger().info(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-topic", default="/go2/front_camera/image_raw"
    )
    parser.add_argument(
        "--panorama-image-topic",
        default="/go2/panorama/image_raw",
        help="360-degree panorama image topic published by the TCP relay",
    )
    parser.add_argument(
        "--panorama-compressed-topic",
        default="/go2/panorama/image_raw/compressed",
        help="compressed panorama topic cached by the VLM node",
    )
    parser.add_argument(
        "--bev-image-topic", default="/bev_map/image"
    )
    parser.add_argument(
        "--camera-info-topic", default="/go2/front_camera/camera_info"
    )
    parser.add_argument(
        "--marker-topic", default="/vlm_pixel_shadow"
    )
    parser.add_argument(
        "--ground-cloud-topic", default="/LIO/clouds_lidar"
    )
    parser.add_argument(
        "--distance-frame",
        default="base",
        help="robot-center frame used for the displayed target range",
    )
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
    parser.add_argument("--imu-yaw-topic", default="/go2/imu_yaw")
    parser.add_argument(
        "--rear-scan-range",
        type=float,
        default=3.0,
        help="maximum rear LiDAR range used for backup safety",
    )
    parser.add_argument(
        "--front-scan-range",
        type=float,
        default=4.0,
        help="maximum front LiDAR range used for wall proximity",
    )
    parser.add_argument(
        "--front-wall-stop-distance",
        type=float,
        default=0.8,
        help="indoor distance treated as approaching a front wall",
    )
    parser.add_argument(
        "--front-min-safe-distance",
        type=float,
        default=0.4,
        help="front distance below which the robot is considered too close",
    )
    parser.add_argument(
        "--backup-distance",
        type=float,
        default=0.3,
        help="maximum manual backup distance in metres",
    )
    parser.add_argument(
        "--backup-speed",
        type=float,
        default=0.22,
        help="normalized Sport Move reverse speed",
    )
    parser.add_argument(
        "--backup-min-distance",
        type=float,
        default=0.02,
        help="minimum useful manual backup distance",
    )
    parser.add_argument(
        "--backup-rear-margin",
        type=float,
        default=0.02,
        help="clearance to preserve behind the robot",
    )
    parser.add_argument(
        "--backup-stop-lead",
        type=float,
        default=0.02,
        help="distance before the target at which reverse motion stops",
    )
    parser.add_argument(
        "--backup-max-linear-speed",
        type=float,
        default=0.10,
        help="maximum speed before a manual backup may start",
    )
    parser.add_argument("--cmd-vel-topic", default="/cmd_vel")
    parser.add_argument(
        "--rotate-rate",
        type=float,
        default=0.60,
        help="maximum normalized Sport Move yaw command",
    )
    parser.add_argument(
        "--rotate-min-command",
        type=float,
        default=0.50,
        help="minimum normalized yaw command that moves the robot",
    )
    parser.add_argument(
        "--rotate-position-gain",
        type=float,
        default=1.5,
        help="yaw command gain per radian of heading error",
    )
    parser.add_argument(
        "--rotate-tolerance-deg",
        type=float,
        default=3.0,
        help="yaw tolerance for an approved rotation",
    )
    parser.add_argument(
        "--rotate-slow-window-deg",
        type=float,
        default=6.0,
        help="remaining angle at which slow rotation begins",
    )
    parser.add_argument(
        "--rotate-slow-rate",
        type=float,
        default=0.50,
        help="normalized yaw command for the final slow phase",
    )
    parser.add_argument(
        "--rotate-slow-min-command",
        type=float,
        default=0.50,
        help="minimum normalized yaw command in the slow phase",
    )
    parser.add_argument(
        "--rotate-left-compensation-deg",
        type=float,
        default=-5.5,
        help="additional left rotation to offset settling drift",
    )
    parser.add_argument(
        "--rotate-right-compensation-deg",
        type=float,
        default=6.0,
        help="additional right rotation to offset settling drift",
    )
    parser.add_argument(
        "--min-rotate-deg",
        type=float,
        default=10.0,
        help="minimum approved rotation angle",
    )
    parser.add_argument(
        "--max-rotate-deg",
        type=float,
        default=90.0,
        help="maximum absolute approved rotation angle",
    )
    parser.add_argument(
        "--rotation-settle",
        type=float,
        default=1.0,
        help="seconds to wait after rotation before re-querying",
    )
    parser.add_argument(
        "--image-output-topic", default="/go2/front_camera/vlm_point_overlay"
    )
    parser.add_argument(
        "--display-image-width",
        type=int,
        default=960,
        help="maximum width of the RViz camera overlay; 0 keeps native size",
    )
    parser.add_argument(
        "--detections-url",
        default=os.environ.get("SCAN_YOLO_URL", ""),
        help="optional YOLO detection JSON URL used only for display overlays",
    )
    parser.add_argument("--detection-poll-interval", type=float, default=0.2)
    parser.add_argument("--detection-stale-after", type=float, default=0.8)
    parser.add_argument(
        "--semantic-objects-topic",
        default="/vlm_pixel_shadow/semantic_objects",
    )
    parser.add_argument(
        "--semantic-object-min-confidence",
        type=float,
        default=0.55,
    )
    parser.add_argument(
        "--semantic-object-max-distance",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--semantic-object-max-instances",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--semantic-object-merge-distance",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--semantic-object-hold-after",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--semantic-projection-interval",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--semantic-object-lidar-support",
        action="store_true",
        help="refine each semantic footprint with nearby LiDAR points",
    )
    parser.add_argument(
        "--status-topic", default="/vlm_pixel_shadow/status"
    )
    parser.add_argument("--frame-id", default="world")
    parser.add_argument(
        "--ground-z",
        type=float,
        default=None,
        help="override the LiDAR-estimated ground height in the world frame",
    )
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument(
        "--max-target-distance",
        type=float,
        default=5.5,
        help="maximum accepted horizontal target range from the distance frame",
    )
    parser.add_argument("--min-target-range", type=float, default=0.1)
    parser.add_argument("--interval", type=float, default=8.0)
    parser.add_argument(
        "--vlm-image-width",
        type=int,
        default=384,
        help="maximum image width sent to the VLM",
    )
    parser.add_argument(
        "--bev-image-width",
        type=int,
        default=384,
        help="maximum BEV image width sent to the VLM",
    )
    parser.add_argument(
        "--panorama-max-age",
        type=float,
        default=3.0,
        help="maximum panorama frame age relative to the front image",
    )
    parser.add_argument(
        "--panorama-vlm-image-width",
        type=int,
        default=1280,
        help="maximum panorama image width sent to the VLM",
    )
    parser.add_argument(
        "--panorama-vlm-jpeg-quality",
        type=int,
        default=85,
        help=(
            "JPEG quality used only for panorama images sent to the VLM; "
            "higher quality preserves small objects and text"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-overlay-topic",
        default="/go2/panorama/vlm_candidate_overlay",
        help="live annotated panorama topic for RViz",
    )
    parser.add_argument(
        "--panorama-calibration-file",
        default=os.path.expanduser(
            os.getenv(
                "SCAN_PANORAMA_CALIBRATION",
                "~/SuperMap/calibration_panorama.yaml",
            )
        ),
        help=(
            "shared Astra/Insta360 equirectangular calibration YAML; "
            "falls back to height/horizon projection when unavailable"
        ),
    )
    parser.add_argument(
        "--panorama-target-min-confidence",
        type=float,
        default=0.60,
        help=(
            "minimum VLM confidence for mapping a boxed panorama target "
            "onto the LiDAR/global BEV"
        ),
    )
    parser.add_argument(
        "--panorama-target-max-range-m",
        type=float,
        default=15.0,
        help=(
            "maximum floor-ray range accepted when projecting a panorama "
            "target box onto the LiDAR map"
        ),
    )
    parser.add_argument(
        "--panorama-target-standoff-m",
        type=float,
        default=1.10,
        help=(
            "preferred safe observation distance between the selected "
            "navigation goal and the detected target"
        ),
    )
    parser.add_argument(
        "--panorama-target-near-distance-m",
        type=float,
        default=2.0,
        help=(
            "targets at or below this estimated robot distance are "
            "reported as already found without LiDAR-map projection or a "
            "SCAN observation goal"
        ),
    )
    parser.add_argument(
        "--panorama-target-min-clearance-m",
        type=float,
        default=0.70,
        help=(
            "minimum distance kept between a navigation candidate and "
            "the detected target footprint"
        ),
    )
    parser.add_argument(
        "--fused-local-bev-topic",
        default="/vlm_pixel_shadow/fused_local_bev",
        help="current-frame panorama+LiDAR+local-BEV fused map topic",
    )
    parser.add_argument(
        "--fused-local-bev-size",
        type=int,
        default=320,
        help="square output size of the fused local BEV",
    )
    parser.add_argument(
        "--fused-source-max-age",
        type=float,
        default=0.85,
        help=(
            "maximum age for panorama, local BEV, LiDAR and localization "
            "sources to participate in the current fusion"
        ),
    )
    parser.add_argument(
        "--fused-cloud-coordinate-frame",
        choices=("world", "body"),
        default="body",
        help=(
            "coordinate frame of /LIO/clouds_lidar point values; FAST-LIO "
            "cloud_registered_body and the deployed bridge use body"
        ),
    )
    parser.add_argument(
        "--fused-candidate-clearance-m",
        type=float,
        default=0.18,
        help=(
            "required clearance for a fused-BEV reachable candidate; "
            "matches Astra's shared Go2 robot radius"
        ),
    )
    parser.add_argument(
        "--fused-candidate-max-range-m",
        type=float,
        default=2.95,
        help=(
            "farthest fused-BEV and panorama candidate range; short "
            "waypoints reduce SCAN A* replanning and reversing; "
            "matches Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--fused-candidate-max-count",
        type=int,
        default=12,
        help=(
            "safety cap for stable fused-BEV branch candidates; fixed "
            "direction sectors are clustered by their current connected branch"
        ),
    )
    parser.add_argument(
        "--fused-candidate-cluster-count",
        type=int,
        default=10,
        help=(
            "Astra-style K-means++ navigable center proposals per frame; "
            "0 disables the cluster-center bonus"
        ),
    )
    parser.add_argument(
        "--fused-candidate-cluster-iterations",
        type=int,
        default=64,
        help="maximum deterministic K-means++ iterations",
    )
    parser.add_argument(
        "--fused-candidate-cluster-seed",
        type=int,
        default=42,
        help="fixed K-means++ random seed for repeatable candidates",
    )
    parser.add_argument(
        "--fused-candidate-cluster-bonus",
        type=float,
        default=0.50,
        help="score bonus for an Astra-style navigable cluster center",
    )
    parser.add_argument(
        "--fused-global-obstacle-clearance-m",
        type=float,
        default=0.10,
        help=(
            "smaller clearance used only to reject known global-BEV "
            "obstacles; current local fusion owns the full robot clearance"
        ),
    )
    parser.add_argument(
        "--fused-global-map-max-age",
        type=float,
        default=3.0,
        help=(
            "maximum age of the Geometric Global BEV used for fused "
            "candidate obstacle validation; stale maps fail closed"
        ),
    )
    parser.add_argument(
        "--agent-history-window",
        type=int,
        default=8,
        help=(
            "number of recent approved goals used to suppress "
            "autonomous back-and-forth candidate loops"
        ),
    )
    parser.add_argument(
        "--agent-history-repeat-radius-m",
        type=float,
        default=1.0,
        help=(
            "Agent candidates within this distance of a recent visited "
            "goal are suppressed while fresh alternatives exist"
        ),
    )
    parser.add_argument(
        "--agent-goal-reached-radius-m",
        type=float,
        default=0.75,
        help=(
            "distance used to mark the latest approved goal as actually "
            "reached after the robot stops"
        ),
    )
    parser.add_argument(
        "--fused-candidate-hold-seconds",
        type=float,
        default=3.0,
        help=(
            "maximum stationary hold time for a direction candidate while "
            "current obstacle checks remain clear"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-overlay-width",
        type=int,
        default=960,
        help="width of the live panorama candidate overlay",
    )
    parser.add_argument(
        "--panorama-candidate-overlay-interval",
        type=float,
        default=0.25,
        help="maximum seconds between live overlay cache checks",
    )
    parser.add_argument(
        "--panorama-candidate-min-range-m",
        type=float,
        default=0.35,
        help=(
            "nearest valid panorama road candidate range; matches "
            "Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-max-range-m",
        type=float,
        default=2.95,
        help=(
            "farthest valid panorama road candidate range; matches "
            "Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--panorama-max-candidates",
        type=int,
        default=12,
        help="maximum number of aggregated fused-BEV candidates",
    )
    parser.add_argument(
        "--panorama-candidate-clearance-m",
        type=float,
        default=0.18,
        help=(
            "visual ground-depth margin kept before an observed obstacle "
            "when placing an RGB panorama candidate"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-min-region-deg",
        type=float,
        default=8.0,
        help="minimum angular width of a fused reachable region",
    )
    parser.add_argument(
        "--panorama-candidate-max-region-deg",
        type=float,
        default=60.0,
        help=(
            "maximum width represented by one candidate before a broad "
            "open region is split"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-min-spacing-m",
        type=float,
        default=0.60,
        help=(
            "minimum horizontal spacing between panorama candidates; "
            "matches Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--panorama-camera-height-m",
        type=float,
        default=0.45,
        help="panorama camera height above the ground plane",
    )
    parser.add_argument(
        "--panorama-horizon-fraction",
        type=float,
        default=0.50,
        help=(
            "fallback vertical image fraction corresponding to the "
            "horizon when the shared panorama calibration is unavailable"
        ),
    )
    parser.add_argument(
        "--panorama-forward-offset-deg",
        type=float,
        default=0.0,
        help="panorama image-center bearing offset from robot forward",
    )
    parser.add_argument(
        "--bev-range-m",
        type=float,
        default=9.0,
        help="total BEV width in metres, matching bev_map_node",
    )
    parser.add_argument(
        "--global-bev-image-topic",
        default="/bev_map/global_image",
    )
    parser.add_argument(
        "--global-bev-meta-topic",
        default="/bev_map/global_meta",
    )
    parser.add_argument(
        "--hsgm-image-topic",
        default="/bev_map/hsgm_image",
    )
    parser.add_argument(
        "--hsgm-meta-topic",
        default="/bev_map/hsgm_meta",
    )
    parser.add_argument(
        "--hsgm-geometry-image-topic",
        default="/bev_map/hsgm_geometry_image",
    )
    parser.add_argument(
        "--hsgm-geometry-meta-topic",
        default="/bev_map/hsgm_geometry_meta",
    )
    parser.add_argument(
        "--hsgm-output-size",
        type=int,
        default=768,
        help="size of the published Semantic-Geometric Global BEV",
    )
    parser.add_argument(
        "--hsgm-vlm-image-width",
        type=int,
        default=512,
        help="maximum HSGM image width sent to the VLM",
    )
    parser.add_argument(
        "--hsgm-render-interval",
        type=float,
        default=0.5,
        help="minimum seconds between HSGM overlay renders",
    )
    parser.add_argument(
        "--hsgm-candidate-min-range-m",
        type=float,
        default=1.2,
    )
    parser.add_argument(
        "--hsgm-candidate-max-range-m",
        type=float,
        default=4.5,
    )
    parser.add_argument(
        "--hsgm-max-candidates",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--geometric-click-min-range-m",
        type=float,
        default=0.35,
        help=(
            "minimum robot distance for a free point selected directly "
            "on Geometric Global BEV"
        ),
    )
    parser.add_argument(
        "--geometric-click-max-range-m",
        type=float,
        default=5.5,
        help=(
            "maximum robot distance for a free Geometric Global BEV point"
        ),
    )
    parser.add_argument(
        "--geometric-click-clearance-m",
        type=float,
        default=0.28,
        help=(
            "required distance from mapped obstacles for a free "
            "Geometric Global BEV point"
        ),
    )
    parser.add_argument(
        "--geometric-click-semantic-clearance-m",
        type=float,
        default=0.5,
        help=(
            "required distance from accumulated semantic objects for a "
            "free Geometric Global BEV point"
        ),
    )
    parser.add_argument(
        "--hsgm-semantic-merge-distance",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--hsgm-semantic-hold-seconds",
        type=float,
        default=180.0,
    )
    parser.add_argument(
        "--hsgm-semantic-max-objects",
        type=int,
        default=24,
    )
    parser.add_argument(
        "--hsgm-semantic-clearance-m",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--vlm-jpeg-quality",
        type=int,
        default=60,
        help="JPEG quality for images sent to the VLM",
    )
    parser.add_argument(
        "--drive",
        action="store_true",
        help="publish one goal only after RViz approval of the locked target",
    )
    parser.add_argument(
        "--auto-select",
        action="store_true",
        help="query VLM automatically instead of waiting for the RViz button",
    )
    parser.add_argument(
        "--goal-topic", default="/move_base_simple/goal"
    )
    parser.add_argument(
        "--approval-topic", default="/go2/vlm_approval"
    )
    parser.add_argument(
        "--lock-target", dest="lock_target", action="store_true"
    )
    parser.add_argument(
        "--no-lock-target", dest="lock_target", action="store_false"
    )
    parser.set_defaults(lock_target=True, drive=False)
    parser.add_argument(
        "--query-image-path", default="/tmp/vlm_pixel_query.jpg"
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8001/v1/chat/completions",
    )
    parser.add_argument("--model", default="unsloth/Qwen3.5-27B-GGUF")
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default="low",
    )
    parser.add_argument(
        "--thinking-max-tokens",
        type=int,
        default=1024,
        help=(
            "completion-token floor while thinking is enabled, including "
            "reasoning and final JSON"
        ),
    )
    parser.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=False,
        help="allow template-level reasoning in VLM responses",
    )
    parser.add_argument(
        "--disable-thinking",
        dest="enable_thinking",
        action="store_false",
        help="disable template-level VLM reasoning output",
    )
    parser.add_argument("--api-timeout", type=float, default=240.0)
    parser.add_argument(
        "--env-file", default=os.path.expanduser("~/.env")
    )
    args = parser.parse_args()
    if (
        args.interval <= 0.0
        or args.vlm_image_width <= 0
        or args.bev_image_width <= 0
        or args.panorama_max_age <= 0.0
        or args.panorama_vlm_image_width <= 0
        or args.panorama_vlm_jpeg_quality < 1
        or args.panorama_vlm_jpeg_quality > 100
        or not 0.0 <= args.panorama_target_min_confidence <= 1.0
        or args.panorama_target_max_range_m <= 0.0
        or args.panorama_target_standoff_m <= 0.0
        or args.panorama_target_near_distance_m <= 0.0
        or args.panorama_target_min_clearance_m <= 0.0
        or (
            args.panorama_target_min_clearance_m
            >= args.panorama_target_standoff_m
        )
        or args.panorama_candidate_overlay_width <= 0
        or args.panorama_candidate_overlay_interval <= 0.0
        or args.fused_local_bev_size < 64
        or args.fused_source_max_age <= 0.0
        or args.fused_candidate_clearance_m < 0.0
        or args.fused_global_obstacle_clearance_m < 0.0
        or args.fused_candidate_max_range_m
        <= args.panorama_candidate_min_range_m
        or args.fused_candidate_max_range_m
        > args.panorama_candidate_max_range_m
        or args.fused_candidate_max_range_m
        > args.max_target_distance
        or args.fused_global_map_max_age <= 0.0
        or args.agent_history_window < 1
        or args.agent_history_window > 64
        or args.agent_history_repeat_radius_m <= 0.0
        or args.agent_goal_reached_radius_m <= 0.0
        or args.thinking_max_tokens < 256
        or args.fused_candidate_hold_seconds < 0.0
        or args.fused_candidate_max_count <= 0
        or args.fused_candidate_max_count > 12
        or args.fused_candidate_cluster_count < 0
        or args.fused_candidate_cluster_count > 24
        or args.fused_candidate_cluster_iterations <= 0
        or args.fused_candidate_cluster_iterations > 256
        or args.fused_candidate_cluster_bonus < 0.0
        or args.panorama_candidate_min_range_m <= 0.0
        or (
            args.panorama_candidate_max_range_m
            <= args.panorama_candidate_min_range_m
        )
        or (
            args.panorama_candidate_max_range_m
            > args.max_target_distance
        )
        or args.panorama_max_candidates < 4
        or args.panorama_max_candidates > 48
        or args.panorama_candidate_clearance_m <= 0.0
        or args.panorama_candidate_min_region_deg <= 0.0
        or (
            args.panorama_candidate_max_region_deg
            < args.panorama_candidate_min_region_deg
        )
        or args.panorama_candidate_max_region_deg > 180.0
        or args.panorama_candidate_min_spacing_m < 0.0
        or args.panorama_camera_height_m <= 0.0
        or not 0.1 <= args.panorama_horizon_fraction <= 0.9
        or abs(args.panorama_forward_offset_deg) > 180.0
        or args.bev_range_m <= 0.1
        or args.hsgm_output_size < 512
        or args.hsgm_vlm_image_width <= 0
        or args.hsgm_render_interval <= 0.0
        or args.hsgm_candidate_min_range_m <= 0.0
        or (
            args.hsgm_candidate_max_range_m
            <= args.hsgm_candidate_min_range_m
        )
        or (
            args.hsgm_candidate_max_range_m
            > args.max_target_distance
        )
        or args.hsgm_max_candidates <= 0
        or args.geometric_click_min_range_m <= 0.0
        or (
            args.geometric_click_max_range_m
            <= args.geometric_click_min_range_m
        )
        or (
            args.geometric_click_max_range_m
            > args.max_target_distance
        )
        or args.geometric_click_clearance_m <= 0.0
        or args.geometric_click_semantic_clearance_m < 0.0
        or args.hsgm_semantic_merge_distance <= 0.0
        or args.hsgm_semantic_hold_seconds <= 0.0
        or args.hsgm_semantic_max_objects <= 0
        or args.hsgm_semantic_clearance_m < 0.0
        or args.vlm_jpeg_quality < 1
        or args.vlm_jpeg_quality > 100
        or args.detection_poll_interval <= 0.0
        or args.detection_stale_after <= 0.0
        or args.display_image_width < 0
        or not 0.0 <= args.semantic_object_min_confidence <= 1.0
        or args.semantic_object_max_distance <= 0.0
        or args.semantic_object_max_instances <= 0
        or args.semantic_object_merge_distance < 0.0
        or args.semantic_object_hold_after <= 0.0
        or args.semantic_projection_interval <= 0.0
        or args.max_range <= 0.1
        or args.max_target_distance <= args.min_target_range
        or args.min_target_range < 0.1
        or args.min_target_range >= args.max_range
        or args.rotate_rate <= 0.0
        or args.rotate_min_command <= 0.0
        or args.rotate_min_command > args.rotate_rate
        or args.rotate_position_gain <= 0.0
        or args.rotate_tolerance_deg <= 0.0
        or args.rotate_slow_window_deg <= 0.0
        or args.rotate_slow_rate <= 0.0
        or args.rotate_slow_rate > args.rotate_rate
        or args.rotate_slow_min_command <= 0.0
        or args.rotate_slow_min_command > args.rotate_slow_rate
        or abs(args.rotate_left_compensation_deg) > 15.0
        or args.rotate_right_compensation_deg < 0.0
        or args.rotate_right_compensation_deg > 15.0
        or args.min_rotate_deg <= 0.0
        or args.max_rotate_deg < args.min_rotate_deg
        or args.rotation_settle < 0.0
        or args.rear_scan_range <= 0.0
        or args.front_scan_range <= 0.0
        or args.front_wall_stop_distance <= 0.0
        or args.front_wall_stop_distance > args.front_scan_range
        or args.front_min_safe_distance <= 0.0
        or args.front_min_safe_distance >= args.front_wall_stop_distance
        or args.backup_distance <= 0.0
        or args.backup_speed <= 0.0
        or args.backup_min_distance <= 0.0
        or args.backup_rear_margin < 0.0
        or args.backup_stop_lead < 0.0
        or args.backup_max_linear_speed < 0.0
    ):
        parser.error("interval or target range settings are invalid")
    load_dotenv(args.env_file)
    rclpy.init()
    node = VlmPixelShadow(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
