#!/usr/bin/env python3
"""Publish a clean ego-centric BEV road-structure image."""

import argparse
import bisect
import json
import math
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from bev_astar import plan_bev_path
from cartographer_bev_map import (
    CartographerBEVMapper,
    IncrementalGlobalBEV,
    filter_mapping_points,
)
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String, UInt64
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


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


def rotation_matrix_from_quaternion(quaternion):
    x = float(quaternion.x)
    y = float(quaternion.y)
    z = float(quaternion.z)
    w = float(quaternion.w)
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def transform_xyz_points(points, transform):
    values = np.asarray(points, dtype=np.float64)
    rotation = rotation_matrix_from_quaternion(
        transform.rotation
    )
    translation = np.array(
        [
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
        ],
        dtype=np.float64,
    )
    return values @ rotation.T + translation


def build_global_safety_image(
    road_mask,
    obstacle_mask,
    unknown_mask,
):
    """Build an overlay-free colour image for safety-mask extraction.

    The human-facing global BEV draws the robot arrow, path, waypoints and
    contours onto the same bitmap.  Recovering occupancy by colour from that
    annotated bitmap corrupts the robot's own free-space seed and can cut
    valid roads into disconnected components.  This clean companion image
    preserves the exact occupancy layers before any visualization is added.
    """
    image = np.full(
        (int(road_mask.shape[0]), int(road_mask.shape[1]), 3),
        (24, 24, 26),
        dtype=np.uint8,
    )
    image[unknown_mask > 0] = (24, 24, 26)
    image[obstacle_mask > 0] = (48, 48, 92)
    image[(road_mask > 0) & (obstacle_mask == 0)] = (
        120,
        170,
        105,
    )
    return image


def _keep_large_components(mask, minimum_area):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        8,
    )
    cleaned = np.zeros(mask.shape, dtype=np.uint8)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= int(minimum_area):
            cleaned[labels == index] = 1
    return cleaned


def clean_geometric_bev_masks(
    road_mask,
    obstacle_mask,
    resolution_m,
    *,
    robot_pixel=None,
    robot_clearance_m=0.0,
):
    """Remove point spurs and isolated specks from the VLM geometry view.

    Cleaning happens at the metric map resolution, before the image is
    enlarged for display.  SCAN's collision layers are separate and are not
    modified by this visual/global-geometry cleanup.
    """
    road = (np.asarray(road_mask, dtype=np.uint8) > 0).astype(np.uint8)
    obstacle = (
        np.asarray(obstacle_mask, dtype=np.uint8) > 0
    ).astype(np.uint8)
    if road.shape != obstacle.shape:
        raise ValueError("road and obstacle masks must have equal shape")
    resolution = max(0.01, float(resolution_m))

    # Remove one-cell spurs, then discard small disconnected fragments.  A
    # continuous wall still has at least three cells in its 3x3 neighborhood;
    # a real compact furniture leg remains after the minimum-area check.
    neighbor_kernel = np.ones((3, 3), np.uint8)
    for _ in range(2):
        neighbors = cv2.filter2D(
            obstacle,
            -1,
            neighbor_kernel,
            borderType=cv2.BORDER_CONSTANT,
        )
        obstacle[(obstacle > 0) & (neighbors < 3)] = 0
    obstacle = cv2.morphologyEx(
        obstacle,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
    )
    min_obstacle_cells = max(
        4,
        int(math.ceil(0.04 / (resolution * resolution))),
    )
    obstacle = _keep_large_components(
        obstacle,
        min_obstacle_cells,
    )

    close_radius_cells = max(
        1,
        int(round(0.15 / resolution)),
    )
    close_size = close_radius_cells * 2 + 1
    road = cv2.morphologyEx(
        road,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (close_size, close_size),
        ),
    )
    road = cv2.morphologyEx(
        road,
        cv2.MORPH_OPEN,
        neighbor_kernel,
    )
    min_road_cells = max(
        30,
        int(math.ceil(0.60 / (resolution * resolution))),
    )
    road = _keep_large_components(road, min_road_cells)

    if (
        robot_pixel is not None
        and robot_clearance_m > 0.0
    ):
        radius = max(
            2,
            int(
                math.ceil(
                    float(robot_clearance_m) / resolution
                )
            ),
        )
        cv2.circle(
            obstacle,
            (
                int(round(float(robot_pixel[0]))),
                int(round(float(robot_pixel[1]))),
            ),
            radius,
            0,
            -1,
        )
        cv2.circle(
            road,
            (
                int(round(float(robot_pixel[0]))),
                int(round(float(robot_pixel[1]))),
            ),
            radius,
            1,
            -1,
        )

    road[obstacle > 0] = 0
    unknown = (
        (road == 0) & (obstacle == 0)
    ).astype(np.uint8) * 255
    return road * 255, obstacle * 255, unknown


def _message_stamp_ns(message):
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    try:
        return int(stamp.sec) * 1_000_000_000 + int(
            stamp.nanosec
        )
    except (AttributeError, TypeError, ValueError):
        return None


def _resize_mask(mask, size):
    resized = cv2.resize(
        np.asarray(mask, dtype=np.uint8),
        (int(size), int(size)),
        interpolation=cv2.INTER_LINEAR,
    )
    return (resized >= 127).astype(np.uint8) * 255


def _keep_component_near_pixel(mask, pixel, radius):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        8,
    )
    if count <= 1:
        return np.zeros(mask.shape, dtype=np.uint8)
    u = int(round(float(pixel[0])))
    v = int(round(float(pixel[1])))
    u0 = max(0, u - int(radius))
    u1 = min(mask.shape[1], u + int(radius) + 1)
    v0 = max(0, v - int(radius))
    v1 = min(mask.shape[0], v + int(radius) + 1)
    window = labels[v0:v1, u0:u1]
    values = window[window > 0]
    if values.size:
        keep = int(np.bincount(values).argmax())
    else:
        keep = 1 + int(
            np.argmax(stats[1:, cv2.CC_STAT_AREA])
        )
    return (labels == keep).astype(np.uint8)


def estimate_corridor_yaw(
    road_mask,
    resolution_m,
    robot_pixel,
    fallback_yaw,
    *,
    sample_radius_m=4.5,
):
    """Estimate the dominant straight corridor axis around the robot.

    The returned angle is modulo pi for filtering: corridor forward and
    backward are equivalent.  The robot heading only breaks symmetry and is
    the fallback when the observed road shape is not sufficiently elongated.
    """
    mask = (np.asarray(road_mask) > 0).astype(np.uint8)
    resolution = max(0.01, float(resolution_m))
    component = _keep_component_near_pixel(
        mask,
        robot_pixel,
        max(2, int(math.ceil(0.60 / resolution))),
    )
    ys, xs = np.nonzero(component)
    if xs.size < 20:
        return float(fallback_yaw)
    robot_u = float(robot_pixel[0])
    robot_v = float(robot_pixel[1])
    dx = (xs.astype(np.float64) - robot_u) * resolution
    dy = -(ys.astype(np.float64) - robot_v) * resolution
    radius = float(sample_radius_m)
    nearby = (dx * dx + dy * dy) <= radius * radius
    if np.count_nonzero(nearby) < 20:
        return float(fallback_yaw)
    points = np.column_stack((dx[nearby], dy[nearby]))
    centered = points - np.mean(points, axis=0)
    covariance = centered.T @ centered / float(len(centered))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if (
        eigenvalues[-1] <= 0.0
        or eigenvalues[-1]
        < 1.35 * max(float(eigenvalues[0]), 1e-6)
    ):
        return float(fallback_yaw)
    major = eigenvectors[:, -1]
    corridor_yaw = math.atan2(
        float(major[1]),
        float(major[0]),
    )
    heading = float(fallback_yaw)
    difference = math.atan2(
        math.sin(corridor_yaw - heading),
        math.cos(corridor_yaw - heading),
    )
    if abs(difference) > math.pi / 2.0:
        corridor_yaw += math.pi
    return math.atan2(
        math.sin(corridor_yaw),
        math.cos(corridor_yaw),
    )


def focus_geometric_bev_on_corridor(
    road_mask,
    obstacle_mask,
    resolution_m,
    *,
    robot_pixel,
    robot_yaw,
    corridor_mask,
    obstacle_margin_m=0.40,
    directional_length_m=1.20,
):
    """Keep the corridor aligned with the robot and its immediate walls.

    The underlying Cartographer store remains global and historical.  This
    function only filters one rendered view so side rooms, glass-door rays and
    unrelated obstacle clusters do not spread laterally away from the current
    corridor.
    """
    road = (
        np.asarray(road_mask, dtype=np.uint8) > 0
    ).astype(np.uint8)
    obstacle = (
        np.asarray(obstacle_mask, dtype=np.uint8) > 0
    ).astype(np.uint8)
    corridor = np.asarray(corridor_mask, dtype=np.uint8) > 0
    if not (
        road.shape == obstacle.shape == corridor.shape
    ):
        raise ValueError(
            "road, obstacle and corridor masks must have equal shape"
        )
    resolution = max(0.01, float(resolution_m))
    road[~corridor] = 0
    obstacle[~corridor] = 0
    robot_radius = max(2, int(math.ceil(0.60 / resolution)))
    road = _keep_component_near_pixel(
        road,
        robot_pixel,
        robot_radius,
    )

    # A thin structuring element along the robot heading preserves the
    # longitudinal corridor while opening away perpendicular side branches
    # that merely connect at the current position.
    kernel_cells = max(
        3,
        int(math.ceil(float(directional_length_m) / resolution)),
    )
    if kernel_cells % 2 == 0:
        kernel_cells += 1
    kernel = np.zeros(
        (kernel_cells, kernel_cells),
        dtype=np.uint8,
    )
    center = kernel_cells // 2
    reach = (kernel_cells - 1) / 2.0
    direction_x = math.cos(float(robot_yaw)) * reach
    direction_y = -math.sin(float(robot_yaw)) * reach
    cv2.line(
        kernel,
        (
            int(round(center - direction_x)),
            int(round(center - direction_y)),
        ),
        (
            int(round(center + direction_x)),
            int(round(center + direction_y)),
        ),
        1,
        1,
        cv2.LINE_8,
    )
    directional = cv2.morphologyEx(
        road,
        cv2.MORPH_OPEN,
        kernel,
    )
    # Preserve the corridor band if a sharp, real turn makes the current
    # heading temporarily inconsistent with most of the observed road.
    minimum_retained = max(
        12,
        int(0.20 * int(np.count_nonzero(road))),
    )
    if np.count_nonzero(directional) >= minimum_retained:
        road = directional
    road = cv2.morphologyEx(
        road,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    road = _keep_component_near_pixel(
        road,
        robot_pixel,
        robot_radius,
    )

    margin_radius = max(
        1,
        int(math.ceil(float(obstacle_margin_m) / resolution)),
    )
    obstacle_support = cv2.dilate(
        road * 255,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (
                margin_radius * 2 + 1,
                margin_radius * 2 + 1,
            ),
        ),
    )
    obstacle[
        (obstacle_support == 0) | (~corridor)
    ] = 0
    road[obstacle > 0] = 0
    road = _keep_component_near_pixel(
        road,
        robot_pixel,
        robot_radius,
    )
    return road * 255, obstacle * 255


class BevMapNode(Node):
    def _create_global_mapper(self):
        args = self.args
        return CartographerBEVMapper(
            local_resolution=args.global_resolution_m,
            local_size_m=args.global_local_map_size_m,
            global_resolution=args.global_resolution_m,
            global_size_m=args.global_map_size_m,
            hit_probability=0.72,
            miss_probability=0.38,
            min_log_odds=-4.0,
            max_log_odds=4.0,
            # Require two independent hits before showing an obstacle.  One
            # elevated stray return can no longer become a red global cell.
            occupied_threshold=1.05,
            free_threshold=-0.15,
            confirmed_free_threshold=-1.0,
            max_scan_range=args.global_lidar_max_range_m,
            min_scan_range=args.global_lidar_min_range_m,
            obstacle_height=0.18,
            ground_tolerance=0.14,
            max_height=args.global_lidar_max_height_m,
            ray_angle_bins=args.global_ray_angle_bins,
        )

    def _create_incremental_global(self):
        return IncrementalGlobalBEV(
            resolution=self.args.global_resolution_m,
            # Local obstacle filtering already requires repeated LiDAR
            # confirmation, so a committed local wall should become visible
            # in the global aggregate without an extra several-frame delay.
            hit_probability=0.78,
            miss_probability=0.38,
            min_log_odds=-4.0,
            max_log_odds=4.0,
            tile_size_cells=50,
        )

    def __init__(self, args):
        super().__init__("bev_map_node")
        self.args = args
        self.lock = threading.Lock()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest_cloud = None
        self.latest_odom = None
        self.odom_history_limit = max(
            2,
            int(args.global_odom_history_size),
        )
        # Keep the capacity explicit instead of using deque(maxlen=...):
        # out-of-order odometry is inserted in the middle, and a bounded
        # deque raises IndexError when that insertion would exceed maxlen.
        self.odom_history = deque()
        self.range_m = args.range_m
        self.stable_image = None
        self.stable_image_bytes = None
        self.stable_pose = None
        self.stable_cloud_stamp = None
        self.mapping_epoch = 0
        self.global_mapper = self._create_global_mapper()
        self.incremental_global = self._create_incremental_global()
        # Every SC-PGO pose session owns its own probability layer. Loop
        # corrections may warp the active layer; completed epochs are frozen
        # and remain available for sampling and global planning.
        self.mapping_layers = {
            self.mapping_epoch: (
                self.global_mapper,
                self.incremental_global,
            )
        }
        self.pending_mapping_corrections = deque()
        self.applied_pose_correction_stamps = set()
        self.applied_pose_correction_stamp_order = deque()
        self.global_last_update_monotonic = None
        self.global_last_cloud_stamp = None
        self.global_last_update_result = {}
        self.global_incremental_status = {}
        self.pose_reset_epoch = None
        self.pose_reset_count = 0
        self.pose_reset_pending = False
        self.pose_reset_min_cloud_stamp_ns = None
        self.pose_reset_status = {}
        self.pose_correction_pending = False
        self.pose_correction_min_cloud_stamp_ns = None
        self.pose_correction_count = 0
        self.pose_correction_status = {}
        self.pending_plan_goal = None
        self.global_path_world = None
        self.global_waypoints_world = None
        self.global_path_message = Path()
        self.global_path_message.header.frame_id = "world"
        self.global_waypoints_message = Path()
        self.global_waypoints_message.header.frame_id = "world"

        self.create_subscription(
            PointCloud2,
            args.cloud_topic,
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry,
            args.odom_topic,
            self.odom_callback,
            qos_profile_sensor_data,
        )
        reset_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            UInt64,
            args.pose_reset_epoch_topic,
            self.pose_reset_callback,
            reset_qos,
        )
        self.create_subscription(
            TransformStamped,
            args.map_correction_topic,
            self.pose_correction_callback,
            reset_qos,
        )
        self.create_subscription(
            String,
            args.zoom_topic,
            self.zoom_callback,
            10,
        )
        self.create_subscription(
            PoseStamped,
            "/bev_map/plan_request",
            self.plan_request_callback,
            10,
        )
        self.create_subscription(
            String,
            "/bev_map/plan_control",
            self.plan_control_callback,
            10,
        )
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.image_pub = self.create_publisher(
            Image, args.image_topic, image_qos
        )
        self.global_image_pub = self.create_publisher(
            Image, args.global_image_topic, image_qos
        )
        self.global_safety_image_pub = self.create_publisher(
            Image,
            args.global_safety_image_topic,
            image_qos,
        )
        self.global_meta_pub = self.create_publisher(
            String, args.global_meta_topic, 10
        )
        self.grid_pub = self.create_publisher(
            OccupancyGrid, args.grid_topic, image_qos
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, args.marker_topic, image_qos
        )
        self.global_plan_pub = self.create_publisher(
            Path, "/bev_map/global_plan", 10
        )
        self.global_waypoints_pub = self.create_publisher(
            Path, "/bev_map/global_waypoints", 10
        )
        self.global_plan_status_pub = self.create_publisher(
            String, "/bev_map/global_plan_status", 10
        )
        self.tf_broadcaster = StaticTransformBroadcaster(self)
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = "base"
        transform.child_frame_id = "bev"
        transform.transform.rotation.z = -math.sqrt(0.5)
        transform.transform.rotation.w = math.sqrt(0.5)
        self.tf_broadcaster.sendTransform(transform)
        self.create_timer(1.0 / args.rate, self.render)
        self.create_timer(
            args.global_update_interval_s,
            self.update_global_map,
        )
        self.create_timer(
            args.global_render_interval,
            self.render_global,
        )
        self.get_logger().info(
            "Clean BEV map ready: %s -> %s; geometric global map uses "
            "dual-LiDAR Cartographer log-odds"
            % (args.cloud_topic, args.image_topic)
        )

    def cloud_callback(self, message):
        with self.lock:
            self.latest_cloud = message

    def odom_callback(self, message):
        sample = self._odom_sample(message)
        with self.lock:
            self.latest_odom = message
            if (
                self.pose_reset_pending
                and sample is not None
            ):
                self.pose_reset_pending = False
                margin_ns = int(
                    round(
                        min(
                            0.05,
                            float(
                                self.args.global_pose_max_skew_s
                            ),
                        )
                        * 1e9
                    )
                )
                self.pose_reset_min_cloud_stamp_ns = int(
                    sample[0] - margin_ns
                )
            if (
                self.pose_correction_pending
                and sample is not None
            ):
                self.pose_correction_pending = False
                margin_ns = int(
                    round(
                        min(
                            0.05,
                            float(
                                self.args.global_pose_max_skew_s
                            ),
                        )
                        * 1e9
                    )
                )
                self.pose_correction_min_cloud_stamp_ns = int(
                    sample[0] - margin_ns
                )
            if sample is not None:
                self._record_odom_sample_locked(sample)

    def _record_odom_sample_locked(self, sample):
        """Keep a bounded, timestamp-sorted odometry history.

        The realtime UDP odometry stream can occasionally deliver a sample
        out of order.  MID insertions are valid and needed for LiDAR-cloud
        interpolation, but ``deque(maxlen=N)`` forbids them once full.  Keep
        an unbounded deque here and enforce the configured limit explicitly.
        """
        history = self.odom_history
        limit = max(
            2,
            int(
                getattr(
                    self,
                    "odom_history_limit",
                    getattr(
                        self.args,
                        "global_odom_history_size",
                        100,
                    ),
                )
            ),
        )
        # Normalize callers that still construct a bounded deque, including
        # older tests or replay helpers, before inserting into the middle.
        if history.maxlen is not None:
            history = deque(history)
            self.odom_history = history

        if history and sample[0] == history[-1][0]:
            history[-1] = sample
        elif not history or sample[0] > history[-1][0]:
            history.append(sample)
        elif sample[0] >= history[0][0]:
            timestamps = [item[0] for item in history]
            index = bisect.bisect_left(timestamps, sample[0])
            if (
                index < len(history)
                and history[index][0] == sample[0]
            ):
                history[index] = sample
            else:
                history.insert(index, sample)

        while len(history) > limit:
            history.popleft()

    def _bind_initial_mapping_epoch_locked(self, epoch):
        layers = getattr(self, "mapping_layers", None)
        if layers is None:
            layers = {}
            self.mapping_layers = layers
        current_epoch = int(
            getattr(self, "mapping_epoch", 0)
        )
        current_layer = (
            self.global_mapper,
            self.incremental_global,
        )
        if current_epoch != epoch:
            if layers.get(current_epoch) == current_layer:
                layers.pop(current_epoch, None)
            layers[epoch] = current_layer
            self.mapping_epoch = int(epoch)
        elif epoch not in layers:
            layers[epoch] = current_layer

    def _start_mapping_epoch_locked(self, epoch):
        layers = getattr(self, "mapping_layers", None)
        if layers is None:
            layers = {
                int(
                    getattr(self, "mapping_epoch", 0)
                ): (
                    self.global_mapper,
                    self.incremental_global,
                )
            }
            self.mapping_layers = layers
        if epoch in layers:
            self.mapping_epoch = int(epoch)
            self.global_mapper, self.incremental_global = layers[epoch]
            return False
        mapper = self._create_global_mapper()
        incremental = self._create_incremental_global()
        layers[int(epoch)] = (mapper, incremental)
        self.mapping_epoch = int(epoch)
        self.global_mapper = mapper
        self.incremental_global = incremental
        return True

    @staticmethod
    def _pose_correction_epoch(message):
        child_frame = str(
            getattr(message, "child_frame_id", "")
        ).strip()
        prefix = "epoch:"
        if not child_frame.startswith(prefix):
            return None
        try:
            return int(
                child_frame[len(prefix):].split(
                    ":",
                    1,
                )[0]
            )
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _pose_correction_tuple(message):
        transform = message.transform
        translation = transform.translation
        rotation = transform.rotation
        values = (
            float(translation.x),
            float(translation.y),
            float(rotation.x),
            float(rotation.y),
            float(rotation.z),
            float(rotation.w),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("non-finite pose correction")
        norm = math.sqrt(
            rotation.x * rotation.x
            + rotation.y * rotation.y
            + rotation.z * rotation.z
            + rotation.w * rotation.w
        )
        if norm < 1e-9:
            raise ValueError("zero pose correction quaternion")
        yaw = yaw_from_quaternion(rotation)
        return float(translation.x), float(translation.y), yaw

    def _apply_pose_correction_locked(
        self,
        epoch,
        correction,
    ):
        layers = getattr(self, "mapping_layers", {})
        layer = layers.get(int(epoch))
        if layer is None:
            if int(epoch) < int(
                getattr(self, "mapping_epoch", 0)
            ):
                return {
                    "applied": False,
                    "reason": "obsolete-less-than-current-epoch",
                    "mapper_cells": 0,
                    "global_cells": 0,
                    "active_layer": False,
                }
            pending = getattr(
                self,
                "pending_mapping_corrections",
                None,
            )
            if pending is None:
                pending = deque()
                self.pending_mapping_corrections = pending
            pending.append((int(epoch), correction))
            return None
        mapper, incremental = layer
        dx, dy, yaw = correction
        mapper_cells = mapper.transform_world(dx, dy, yaw)
        global_cells = incremental.transform_world(dx, dy, yaw)
        return {
            "applied": True,
            "mapper_cells": int(mapper_cells),
            "global_cells": int(global_cells),
            "active_layer": int(epoch)
            == int(
                getattr(self, "mapping_epoch", 0)
            ),
        }

    def _clear_cross_correction_odometry_locked(self):
        # Do not interpolate a cloud stamp across an old and a newly corrected
        # coordinate frame. The next odometry sample establishes the new
        # timestamp baseline.
        self.odom_history.clear()
        self.latest_odom = None
        self.latest_cloud = None
        self.global_last_cloud_stamp = None
        self.global_last_update_monotonic = None
        self.pose_correction_pending = True
        self.pose_correction_min_cloud_stamp_ns = None

    def pose_correction_callback(self, message):
        try:
            correction = self._pose_correction_tuple(message)
        except ValueError as error:
            self.get_logger().error(
                "Rejected map correction: %s" % error
            )
            return
        stamp = (
            int(message.header.stamp.sec),
            int(message.header.stamp.nanosec),
        )
        epoch = self._pose_correction_epoch(message)
        with self.lock:
            if stamp in self.applied_pose_correction_stamps:
                return
            if epoch is None:
                epoch = (
                    self.pose_reset_epoch
                    if self.pose_reset_epoch is not None
                    else self.mapping_epoch
                )
            if self.pose_reset_epoch is None:
                self._bind_initial_mapping_epoch_locked(epoch)
                self.pose_reset_epoch = int(epoch)
            result = self._apply_pose_correction_locked(
                int(epoch),
                correction,
            )
            self.applied_pose_correction_stamps.add(stamp)
            self.applied_pose_correction_stamp_order.append(stamp)
            while len(self.applied_pose_correction_stamp_order) > 1024:
                expired = (
                    self.applied_pose_correction_stamp_order.popleft()
                )
                self.applied_pose_correction_stamps.discard(
                    expired
                )
            if result is None:
                self.pose_correction_status = {
                    "source_epoch": int(epoch),
                    "pending": True,
                    "applied": int(self.pose_correction_count),
                }
                return
            if not result.get("applied", False):
                self.pose_correction_status = {
                    "source_epoch": int(epoch),
                    "ignored": result.get(
                        "reason",
                        "not-applicable",
                    ),
                    "applied": int(self.pose_correction_count),
                }
                return
            self.pose_correction_count += 1
            self.pose_correction_status = {
                "source_epoch": int(epoch),
                "sequence": int(self.pose_correction_count),
                "history_corrected": True,
                "translation_m": math.hypot(
                    correction[0],
                    correction[1],
                ),
                "yaw_deg": math.degrees(correction[2]),
                **result,
            }
            if result.get("active_layer"):
                self._clear_cross_correction_odometry_locked()
        self.get_logger().warning(
            "Applied SC-PGO map correction to BEV epoch %d: "
            "dx=%.3f m, dy=%.3f m, yaw=%.2f deg; "
            "mapper_cells=%d, global_cells=%d"
            % (
                epoch,
                correction[0],
                correction[1],
                math.degrees(correction[2]),
                result["mapper_cells"],
                result["global_cells"],
            )
        )

    def pose_reset_callback(self, message):
        epoch = int(message.data)
        with self.lock:
            if self.pose_reset_epoch is None:
                self.pose_reset_epoch = epoch
                self._bind_initial_mapping_epoch_locked(epoch)
                return
            if epoch == self.pose_reset_epoch:
                return
            old_epoch = int(
                getattr(self, "mapping_epoch", 0)
            )
            self.pose_reset_epoch = epoch
            self.pose_reset_count += 1
            self.pose_reset_pending = True
            self.pose_reset_min_cloud_stamp_ns = None
            self._clear_cross_correction_odometry_locked()
            started = self._start_mapping_epoch_locked(epoch)
            pending = getattr(
                self,
                "pending_mapping_corrections",
                deque(),
            )
            still_pending = deque()
            while pending:
                source_epoch, correction = pending.popleft()
                if source_epoch == int(epoch):
                    result = self._apply_pose_correction_locked(
                        source_epoch,
                        correction,
                    )
                    if result and result.get("applied"):
                        self.pose_correction_count += 1
                        self.pose_correction_status = {
                            "source_epoch": int(source_epoch),
                            "sequence": int(
                                self.pose_correction_count
                            ),
                            "history_corrected": True,
                            "translation_m": math.hypot(
                                correction[0],
                                correction[1],
                            ),
                            "yaw_deg": math.degrees(
                                correction[2]
                            ),
                            **result,
                        }
                elif source_epoch < int(epoch):
                    # A fresh BEV started after this old session completed.
                    # There is no local layer to move and no need to apply it
                    # to the new session.
                    continue
                else:
                    still_pending.append(
                        (source_epoch, correction)
                    )
            self.pending_mapping_corrections = still_pending
            self.pose_reset_status = {
                "epoch": int(epoch),
                "previous_epoch": old_epoch,
                "resets": int(self.pose_reset_count),
                "history_preserved": True,
                "stored_epochs": int(len(self.mapping_layers)),
            }
        self.get_logger().warning(
            "LIO pose reset epoch %d: sealed mapping epoch %d and "
            "started corrected epoch %d (new_layer=%s, stored=%d); "
            "historical global BEV retained"
            % (
                epoch,
                old_epoch,
                epoch,
                started,
                len(self.mapping_layers),
            )
        )

    def zoom_callback(self, message):
        command = message.data.strip().lower()
        with self.lock:
            if command in ("in", "zoom_in", "放大", "+"):
                self.range_m = max(
                    self.args.min_range_m,
                    self.range_m * 0.8,
                )
            elif command in ("out", "zoom_out", "缩小", "-"):
                self.range_m = min(
                    self.args.max_range_m,
                    self.range_m * 1.25,
                )
            elif command in ("reset", "重置"):
                self.range_m = self.args.range_m
            else:
                return
            self.stable_image = None
            self.stable_image_bytes = None
            self.stable_pose = None
            self.stable_cloud_stamp = None
        self.get_logger().info("BEV range: %.1f m" % self.range_m)

    def plan_request_callback(self, message):
        with self.lock:
            self.pending_plan_goal = (
                float(message.pose.position.x),
                float(message.pose.position.y),
            )

    def plan_control_callback(self, message):
        if message.data.strip().lower() != "clear":
            return
        with self.lock:
            self.pending_plan_goal = None
            self.global_path_world = None
            self.global_waypoints_world = None
            self.global_path_message = Path()
            self.global_path_message.header.frame_id = "world"
            self.global_waypoints_message = Path()
            self.global_waypoints_message.header.frame_id = "world"
        self.global_plan_pub.publish(Path())
        self.global_waypoints_pub.publish(Path())

    def _publish_plan_status(
        self,
        goal,
        success,
        message,
        points=None,
        length_m=0.0,
        waypoints=None,
    ):
        payload = {
            "ok": bool(success),
            "goal_x": float(goal[0]),
            "goal_y": float(goal[1]),
            "message": message,
            "points": int(points or 0),
            "length_m": round(float(length_m), 3),
            "waypoints": int(waypoints or 0),
        }
        self.global_plan_status_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def _process_global_plan(
        self,
        current_pose,
        road_mask,
        unknown_mask,
        center_x,
        center_y,
        view_range,
    ):
        with self.lock:
            goal = self.pending_plan_goal
            self.pending_plan_goal = None
        if goal is None:
            return
        if road_mask is None or view_range <= 0.0:
            self._publish_plan_status(
                goal,
                False,
                "全局 BEV 地图尚未建立",
            )
            return
        resolution = float(view_range) / road_mask.shape[0]
        origin = (
            float(center_x) - float(view_range) / 2.0,
            float(center_y) - float(view_range) / 2.0,
        )
        free_grid = np.flipud(road_mask > 0)
        ground_grid = free_grid.astype(np.float32)
        obstacle_grid = np.zeros_like(ground_grid)
        unknown_grid = np.flipud(unknown_mask > 0)
        points, waypoints, message = plan_bev_path(
            ground_grid,
            obstacle_grid,
            0.5,
            0.5,
            resolution,
            origin,
            (current_pose[0], current_pose[1]),
            goal,
            robot_radius_m=self.args.global_plan_robot_radius_m,
            search_margin_m=self.args.global_plan_margin_m,
            unknown=unknown_grid,
            preferred_clearance_m=(
                self.args.global_plan_preferred_clearance_m
            ),
            clearance_weight=self.args.global_plan_clearance_weight,
            turn_weight=self.args.global_plan_turn_weight,
        )
        if points is None:
            with self.lock:
                self.global_path_world = None
                self.global_waypoints_world = None
                self.global_path_message = Path()
                self.global_path_message.header.frame_id = "world"
                self.global_waypoints_message = Path()
                self.global_waypoints_message.header.frame_id = "world"
            self.global_plan_pub.publish(Path())
            self.global_waypoints_pub.publish(Path())
            self._publish_plan_status(goal, False, message)
            return

        path = Path()
        path.header.frame_id = "world"
        path.header.stamp = self.get_clock().now().to_msg()
        length = 0.0
        for index, point in enumerate(points):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(point[0])
            pose.pose.position.y = float(point[1])
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
            if index > 0:
                length += math.hypot(
                    point[0] - points[index - 1][0],
                    point[1] - points[index - 1][1],
                )
        with self.lock:
            self.global_path_world = points
            self.global_path_message = path
        self.global_plan_pub.publish(path)
        waypoint_path = Path()
        waypoint_path.header = path.header
        for point in waypoints:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(point[0])
            pose.pose.position.y = float(point[1])
            pose.pose.orientation.w = 1.0
            waypoint_path.poses.append(pose)
        with self.lock:
            self.global_waypoints_world = waypoints
            self.global_waypoints_message = waypoint_path
        self.global_waypoints_pub.publish(waypoint_path)
        self._publish_plan_status(
            goal,
            True,
            message,
            points=len(points),
            length_m=length,
            waypoints=len(waypoints),
        )

    @staticmethod
    def _read_xyz(message):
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
                "itemsize": message.point_step,
            }
        )
        count = int(message.width) * int(message.height)
        cloud = np.frombuffer(
            message.data,
            dtype=dtype,
            count=count,
        )
        points = np.column_stack(
            (cloud["x"], cloud["y"], cloud["z"])
        ).astype(np.float64, copy=False)
        return points[np.isfinite(points).all(axis=1)]

    @staticmethod
    def _estimate_ground_z(points_z):
        if points_z.size < 20:
            return None
        low_limit = float(np.percentile(points_z, 40.0))
        low_z = points_z[points_z <= low_limit]
        if low_z.size == 0:
            low_z = points_z
        bins = np.round(low_z / 0.05) * 0.05
        values, counts = np.unique(bins, return_counts=True)
        return float(values[int(np.argmax(counts))])

    @staticmethod
    def _apply_local_masks(free_mask, obstacle_mask, center):
        size = free_mask.shape[0]
        yy, xx = np.ogrid[:size, :size]
        circle = (
            (xx - center) ** 2 + (yy - center) ** 2
            <= (center - 2) ** 2
        )
        ground_mask = cv2.dilate(
            (free_mask > 0).astype(np.uint8) * 255,
            np.ones((7, 7), np.uint8),
        )
        ground_mask = cv2.morphologyEx(
            ground_mask,
            cv2.MORPH_CLOSE,
            np.ones((21, 21), np.uint8),
        )
        ground_mask = cv2.morphologyEx(
            ground_mask,
            cv2.MORPH_OPEN,
            np.ones((9, 9), np.uint8),
        )
        ground_mask[~circle] = 0
        obstacle_result = cv2.dilate(
            (obstacle_mask > 0).astype(np.uint8) * 255,
            np.ones((7, 7), np.uint8),
        )
        obstacle_result = cv2.morphologyEx(
            obstacle_result,
            cv2.MORPH_CLOSE,
            np.ones((9, 9), np.uint8),
        )
        obstacle_result = cv2.morphologyEx(
            obstacle_result,
            cv2.MORPH_OPEN,
            np.ones((5, 5), np.uint8),
        )
        obstacle_result[~circle] = 0
        return ground_mask, obstacle_result

    def _local_layers(self, cloud, odom, size, range_m):
        if cloud is None:
            return None
        points = self._read_xyz(cloud)
        if points is None or points.shape[0] == 0:
            return None
        px_per_m = size / range_m
        center = size // 2
        half = range_m / 2.0
        cloud_frame = (
            "" if cloud is None else (cloud.header.frame_id or "")
        )
        if cloud_frame in ("body", "base"):
            # cloud_registered_body is expressed in the tilted IMU/body
            # frame.  Convert through the same body -> base TF used by Astra
            # before projecting the ego-centric BEV.
            if cloud_frame == "body":
                tf_buffer = getattr(self, "tf_buffer", None)
                if tf_buffer is not None:
                    try:
                        query_time = Time.from_msg(
                            cloud.header.stamp
                        )
                    except Exception:
                        query_time = Time()
                    try:
                        transform = tf_buffer.lookup_transform(
                            "base",
                            "body",
                            query_time,
                        )
                    except Exception:
                        try:
                            transform = tf_buffer.lookup_transform(
                                "base",
                                "body",
                                Time(),
                            )
                        except Exception:
                            transform = None
                    if transform is not None:
                        points = transform_xyz_points(
                            points,
                            transform.transform,
                        )
            forward = points[:, 0]
            left = points[:, 1]
        else:
            position = odom.pose.pose.position
            yaw = yaw_from_quaternion(
                odom.pose.pose.orientation
            )
            cos_yaw = math.cos(yaw)
            sin_yaw = math.sin(yaw)
            dx = points[:, 0] - float(position.x)
            dy = points[:, 1] - float(position.y)
            forward = dx * cos_yaw + dy * sin_yaw
            left = -dx * sin_yaw + dy * cos_yaw
        valid = (
            (np.abs(forward) <= half)
            & (np.abs(left) <= half)
        )
        u = np.rint(center - left * px_per_m).astype(np.int32)
        v = np.rint(center - forward * px_per_m).astype(np.int32)
        valid &= (u >= 0) & (u < size) & (v >= 0) & (v < size)
        if not np.any(valid):
            return None
        u = u[valid]
        v = v[valid]
        points_z = points[valid, 2]
        ground_z = self._estimate_ground_z(points_z)
        if ground_z is None:
            return None
        ground_mask = np.zeros((size, size), dtype=np.uint8)
        ground_points = np.abs(points_z - ground_z) <= 0.14
        if np.any(ground_points):
            ground_mask[v[ground_points], u[ground_points]] = 255
        obstacle_mask = np.zeros((size, size), dtype=np.uint8)
        obstacle_points = points_z > ground_z + 0.20
        if np.any(obstacle_points):
            obstacle_mask[v[obstacle_points], u[obstacle_points]] = 255
        return self._apply_local_masks(
            ground_mask,
            obstacle_mask,
            center,
        )

    @staticmethod
    def _largest_component_near_center(mask, center, seed_radius):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask,
            8,
        )
        if count <= 1:
            return mask
        y0 = max(0, center - seed_radius)
        y1 = min(mask.shape[0], center + seed_radius + 1)
        x0 = max(0, center - seed_radius)
        x1 = min(mask.shape[1], center + seed_radius + 1)
        seed = labels[y0:y1, x0:x1]
        seed_values = seed[seed > 0]
        if seed_values.size:
            keep = int(np.bincount(seed_values).argmax())
        else:
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == keep).astype(np.uint8) * 255

    @staticmethod
    def _pose_anchor(odom):
        position = odom.pose.pose.position
        return (
            float(position.x),
            float(position.y),
            yaw_from_quaternion(odom.pose.pose.orientation),
        )

    @staticmethod
    def _odom_sample(odom):
        stamp_ns = _message_stamp_ns(odom)
        if stamp_ns is None:
            return None
        position = odom.pose.pose.position
        return (
            stamp_ns,
            float(position.x),
            float(position.y),
            float(getattr(position, "z", 0.0)),
            yaw_from_quaternion(odom.pose.pose.orientation),
        )

    def _pose_for_cloud(self, cloud, fallback_pose=None):
        """Return cloud-aligned ``(x, y, yaw, z)`` in the world frame."""
        with self.lock:
            latest_odom = getattr(self, "latest_odom", None)
            history = list(
                getattr(self, "odom_history", ())
            )
            minimum_cloud_stamp_ns = getattr(
                self,
                "pose_reset_min_cloud_stamp_ns",
                None,
            )
        correction_minimum_cloud_stamp_ns = getattr(
            self,
            "pose_correction_min_cloud_stamp_ns",
            None,
        )
        cloud_stamp = _message_stamp_ns(cloud)
        if (
            cloud_stamp is not None
            and minimum_cloud_stamp_ns is not None
            and cloud_stamp < minimum_cloud_stamp_ns
        ):
            return None
        if (
            cloud_stamp is not None
            and correction_minimum_cloud_stamp_ns is not None
            and cloud_stamp
            < correction_minimum_cloud_stamp_ns
        ):
            return None
        if fallback_pose is None and latest_odom is not None:
            anchor = self._pose_anchor(latest_odom)
            position = latest_odom.pose.pose.position
            fallback_pose = (
                anchor[0],
                anchor[1],
                anchor[2],
                float(getattr(position, "z", 0.0)),
            )
        if fallback_pose is None:
            return None
        if len(fallback_pose) == 3:
            fallback_pose = (
                float(fallback_pose[0]),
                float(fallback_pose[1]),
                float(fallback_pose[2]),
                0.0,
            )

        if cloud_stamp is None or not history:
            return tuple(float(value) for value in fallback_pose)

        first = history[0]
        last = history[-1]
        max_skew_ns = int(
            round(self.args.global_pose_max_skew_s * 1e9)
        )
        if cloud_stamp < first[0]:
            if first[0] - cloud_stamp > max_skew_ns:
                return None
            sample = first
        elif cloud_stamp > last[0]:
            if cloud_stamp - last[0] > max_skew_ns:
                return None
            sample = last
        else:
            timestamps = [item[0] for item in history]
            index = bisect.bisect_left(timestamps, cloud_stamp)
            if index < len(history) and history[index][0] == cloud_stamp:
                sample = history[index]
            else:
                before = history[index - 1]
                after = history[index]
                span = max(1, after[0] - before[0])
                ratio = float(cloud_stamp - before[0]) / span
                yaw_delta = math.atan2(
                    math.sin(after[4] - before[4]),
                    math.cos(after[4] - before[4]),
                )
                return (
                    before[1] + (after[1] - before[1]) * ratio,
                    before[2] + (after[2] - before[2]) * ratio,
                    before[4] + yaw_delta * ratio,
                    before[3] + (after[3] - before[3]) * ratio,
                )
        return (
            float(sample[1]),
            float(sample[2]),
            float(sample[4]),
            float(sample[3]),
        )

    def _cloud_points_in_robot_frame(
        self,
        cloud,
        points,
        current_pose,
    ):
        """Convert a dual-LiDAR cloud to the level robot ``base`` frame."""
        frame = (
            str(getattr(cloud.header, "frame_id", "") or "")
            .strip()
            .lstrip("/")
        )
        if frame in ("base", "base_link"):
            return np.asarray(points, dtype=np.float64)
        if frame == "body":
            tf_buffer = getattr(self, "tf_buffer", None)
            if tf_buffer is None:
                return None
            try:
                query_time = Time.from_msg(cloud.header.stamp)
            except (AttributeError, TypeError, ValueError):
                query_time = Time()
            try:
                transform = tf_buffer.lookup_transform(
                    "base",
                    "body",
                    query_time,
                )
            except Exception:
                try:
                    transform = tf_buffer.lookup_transform(
                        "base",
                        "body",
                        Time(),
                    )
                except Exception:
                    return None
            return transform_xyz_points(
                points,
                transform.transform,
            )
        if frame in ("world", "map", "odom"):
            x, y, yaw, z = [float(value) for value in current_pose]
            cosine = math.cos(yaw)
            sine = math.sin(yaw)
            dx = points[:, 0] - x
            dy = points[:, 1] - y
            result = np.empty_like(points, dtype=np.float64)
            result[:, 0] = dx * cosine + dy * sine
            result[:, 1] = -dx * sine + dy * cosine
            result[:, 2] = points[:, 2] - z
            return result
        return None

    def _pose_changed(self, anchor, current):
        dx = current[0] - anchor[0]
        dy = current[1] - anchor[1]
        dyaw = math.atan2(
            math.sin(current[2] - anchor[2]),
            math.cos(current[2] - anchor[2]),
        )
        return (
            math.hypot(dx, dy) > self.args.stable_translation_m
            or abs(dyaw) > math.radians(self.args.stable_yaw_deg)
        )

    def _publish_image(self, image, encoded=None):
        message = Image()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "base"
        message.height = self.args.size
        message.width = self.args.size
        message.encoding = "bgr8"
        message.is_bigendian = 0
        message.step = self.args.size * 3
        message._data = (
            image.tobytes() if encoded is None else encoded
        )
        self.image_pub.publish(message)

    def _record_global_update(self, ok, **details):
        payload = {"ok": bool(ok)}
        payload.update(details)
        with self.lock:
            self.global_last_update_result = payload

    def _update_global_map(self, cloud, current_pose=None):
        """Add one fresh fused Mid-360 + L1 sweep to the global mapper."""
        if cloud is None or not hasattr(self, "global_mapper"):
            return False
        now = time.monotonic()
        last_update = getattr(
            self,
            "global_last_update_monotonic",
            None,
        )
        if (
            last_update is not None
            and now - last_update
            < float(self.args.global_update_interval_s)
        ):
            return False
        cloud_stamp = _message_stamp_ns(cloud)
        cloud_key = (
            ("stamp", cloud_stamp)
            if cloud_stamp is not None
            else ("object", id(cloud))
        )
        if cloud_key == getattr(
            self,
            "global_last_cloud_stamp",
            None,
        ):
            return False

        points = self._read_xyz(cloud)
        if points is None or points.shape[0] < 20:
            self._record_global_update(
                False,
                reason="point_cloud_missing_xyz",
            )
            return False

        pose = self._pose_for_cloud(cloud, current_pose)
        if pose is None:
            self._record_global_update(
                False,
                reason="odometry_not_aligned_with_cloud",
            )
            return False
        points_base = self._cloud_points_in_robot_frame(
            cloud,
            points,
            pose,
        )
        if points_base is None or points_base.shape[0] < 20:
            self._record_global_update(
                False,
                reason="unsupported_or_untransformed_cloud_frame",
                frame_id=str(
                    getattr(cloud.header, "frame_id", "")
                ),
            )
            return False
        filtered_points, raw_filter = filter_mapping_points(
            points_base,
            min_range_m=float(
                self.args.global_lidar_min_range_m
            ),
            max_range_m=float(
                self.args.global_lidar_max_range_m
            ),
            ground_tolerance_m=float(
                self.global_mapper.ground_tolerance
            ),
            obstacle_height_m=float(
                self.global_mapper.obstacle_height
            ),
            max_height_m=float(
                self.args.global_lidar_max_height_m
            ),
            support_cell_m=float(
                getattr(
                    self.args,
                    "global_obstacle_support_cell_m",
                    0.12,
                )
            ),
            min_support_points=int(
                getattr(
                    self.args,
                    "global_min_support_points",
                    2,
                )
            ),
            min_output_points=20,
        )
        if filtered_points is None:
            self._record_global_update(
                False,
                reason=raw_filter.get(
                    "reason",
                    "raw_mapping_filter_rejected",
                ),
                raw_filter=dict(raw_filter),
            )
            return False
        points_base = filtered_points

        mapper_pose = (
            pose[0],
            pose[1],
            pose[3],
            pose[2],
        )
        if not self.global_mapper.insert_scan(
            points_base,
            mapper_pose,
        ):
            self._record_global_update(
                False,
                reason="cartographer_scan_rejected",
            )
            return False
        self.global_last_update_monotonic = now
        self.global_last_cloud_stamp = cloud_key
        self._record_global_update(
            True,
            frame_id=str(
                getattr(cloud.header, "frame_id", "")
            ),
            cloud_stamp_ns=cloud_stamp,
            raw_filter=dict(raw_filter),
            **dict(self.global_mapper.last_update),
        )
        return True

    def update_global_map(self):
        with self.lock:
            cloud = self.latest_cloud
            odom = self.latest_odom
        if cloud is None or odom is None:
            return False
        return self._update_global_map(
            cloud,
            self._pose_anchor(odom),
        )

    def _mapping_layer_items(self):
        layers = getattr(self, "mapping_layers", None)
        if not layers:
            epoch = int(getattr(self, "mapping_epoch", 0))
            return [
                (
                    epoch,
                    (
                        self.global_mapper,
                        self.incremental_global,
                    ),
                )
            ]
        items = sorted(
            (
                int(epoch),
                layer,
            )
            for epoch, layer in layers.items()
        )
        current_epoch = int(getattr(self, "mapping_epoch", 0))
        current_layer = (
            self.global_mapper,
            self.incremental_global,
        )
        if not any(
            layer[1] is self.incremental_global
            for _, layer in items
        ):
            items.append((current_epoch, current_layer))
            items.sort(key=lambda item: item[0])
        return items

    def _sample_incremental_layers(
        self,
        world_x,
        world_y,
    ):
        shape = np.shape(world_x)
        scores = np.zeros(shape, dtype=np.float32)
        observed = np.zeros(shape, dtype=bool)
        flat_scores = scores.reshape(-1)
        flat_observed = observed.reshape(-1)
        for _, layer in self._mapping_layer_items():
            incoming, inside = layer[1].sample_world(
                world_x,
                world_y,
            )
            incoming = incoming.reshape(-1)
            evidence = (
                inside.reshape(-1)
                & (np.abs(incoming) > 1e-6)
            )
            if not np.any(evidence):
                continue
            incoming = incoming[evidence]
            selected = np.flatnonzero(evidence)
            previously_observed = flat_observed[selected]
            update = ~previously_observed
            if np.any(previously_observed):
                current = flat_scores[
                    selected[previously_observed]
                ]
                incoming_existing = incoming[
                    previously_observed
                ]
                same_sign = (
                    current * incoming_existing > 0.0
                )
                stronger = same_sign & (
                    np.abs(incoming_existing)
                    > np.abs(current)
                )
                confirmed_clear = (
                    (
                        current
                        >= self.global_mapper.occupied_threshold
                    )
                    & (
                        incoming_existing
                        <= self.global_mapper.confirmed_free_threshold
                    )
                )
                confirmed_obstacle = (
                    (
                        current
                        <= self.global_mapper.free_threshold
                    )
                    & (
                        incoming_existing
                        >= self.global_mapper.occupied_threshold
                    )
                )
                update[previously_observed] = (
                    stronger
                    | confirmed_clear
                    | confirmed_obstacle
                )
            flat_scores[selected[update]] = incoming[update]
            flat_observed[selected] = True
        return scores, observed

    def _combined_incremental_bounds(self):
        all_bounds = []
        for _, layer in self._mapping_layer_items():
            bounds = layer[1].active_bounds()
            if bounds is not None:
                all_bounds.append(bounds)
        if not all_bounds:
            return None
        return (
            min(item[0] for item in all_bounds),
            max(item[1] for item in all_bounds),
            min(item[2] for item in all_bounds),
            max(item[3] for item in all_bounds),
        )

    def _global_world_bounds(self, current_pose):
        bounds = [
            tuple(float(value) for value in item)
            for item in getattr(
                self.global_mapper,
                "finished_submap_bounds",
                (),
            )
            if len(item) == 4
        ]
        active = getattr(
            self.global_mapper,
            "_active_bounds",
            None,
        )
        if active is not None:
            bounds.append(
                tuple(float(value) for value in active)
            )
        combined_incremental = (
            self._combined_incremental_bounds()
        )
        if combined_incremental is not None:
            bounds.append(combined_incremental)
        if not bounds:
            return None
        min_x = min(item[0] for item in bounds)
        max_x = max(item[1] for item in bounds)
        min_y = min(item[2] for item in bounds)
        max_y = max(item[3] for item in bounds)
        min_x = min(min_x, float(current_pose[0]))
        max_x = max(max_x, float(current_pose[0]))
        min_y = min(min_y, float(current_pose[1]))
        max_y = max(max_y, float(current_pose[1]))
        return min_x, max_x, min_y, max_y

    def _global_layers(self, cloud, current_pose, size):
        if cloud is None:
            return None
        self._update_global_map(cloud, current_pose)
        if not self.global_mapper.ready:
            return None
        bounds = self._global_world_bounds(current_pose)
        if bounds is None:
            return None
        view_range = float(
            self.args.global_focus_range_m
        )
        half_range = view_range / 2.0
        center_x = float(current_pose[0])
        center_y = float(current_pose[1])

        cells = max(
            8,
            int(
                math.ceil(
                    view_range
                    / self.args.global_resolution_m
                )
            ),
        )
        cell_resolution = view_range / cells
        origin_x = center_x - half_range
        origin_y = center_y - half_range
        coordinates = (
            np.arange(cells, dtype=np.float64) + 0.5
        ) * cell_resolution
        world_x = origin_x + coordinates[None, :]
        world_y = (
            origin_y
            + view_range
            - coordinates[:, None]
        )
        world_x, world_y = np.broadcast_arrays(
            world_x,
            world_y,
        )
        robot_yaw = float(current_pose[2])
        scores, observed = self.global_mapper.sample_global(
            world_x,
            world_y,
        )
        obstacle_raw = (
            observed
            & (
                scores
                >= self.global_mapper.occupied_threshold
            )
        ).astype(np.uint8) * 255
        road_raw = (
            observed
            & (scores <= self.global_mapper.free_threshold)
            & (obstacle_raw == 0)
        ).astype(np.uint8) * 255
        robot_u = int(
            math.floor(
                (float(current_pose[0]) - origin_x)
                / cell_resolution
            )
        )
        robot_v = int(
            math.floor(
                (origin_y + view_range - float(current_pose[1]))
                / cell_resolution
            )
        )
        robot_pixel = None
        if 0 <= robot_u < cells and 0 <= robot_v < cells:
            robot_pixel = (robot_u, robot_v)
        road_internal, obstacle_internal, _ = (
            clean_geometric_bev_masks(
                road_raw,
                obstacle_raw,
                cell_resolution,
                robot_pixel=robot_pixel,
                robot_clearance_m=min(
                    0.22,
                    float(self.args.map_robot_clearance_m),
                ),
            )
        )
        if robot_pixel is not None:
            corridor_yaw = estimate_corridor_yaw(
                road_internal,
                cell_resolution,
                robot_pixel,
                robot_yaw,
            )
            dx = world_x - center_x
            dy = world_y - center_y
            cosine = math.cos(corridor_yaw)
            sine = math.sin(corridor_yaw)
            forward = dx * cosine + dy * sine
            left = -dx * sine + dy * cosine
            corridor_mask = (
                (np.abs(forward) <= half_range)
                & (
                    np.abs(left)
                    <= self.args.global_corridor_half_width_m
                )
            )
            road_internal, obstacle_internal = (
                focus_geometric_bev_on_corridor(
                    road_internal,
                    obstacle_internal,
                    cell_resolution,
                    robot_pixel=robot_pixel,
                    robot_yaw=corridor_yaw,
                    corridor_mask=corridor_mask,
                    obstacle_margin_m=(
                        self.args.global_corridor_obstacle_margin_m
                    ),
                    directional_length_m=(
                        self.args.global_corridor_directional_length_m
                    ),
                )
            )
        commit = self.incremental_global.update_masks(
            road_internal,
            obstacle_internal,
            origin_x=origin_x,
            origin_y=origin_y,
            view_range_m=view_range,
        )
        global_bounds = self._combined_incremental_bounds()
        if global_bounds is None:
            return None
        min_x, max_x, min_y, max_y = global_bounds
        min_x = min(min_x, float(current_pose[0]))
        max_x = max(max_x, float(current_pose[0]))
        min_y = min(min_y, float(current_pose[1]))
        max_y = max(max_y, float(current_pose[1]))
        margin = 2.0
        raw_extent = max(
            max_x - min_x + 2.0 * margin,
            max_y - min_y + 2.0 * margin,
            float(self.args.global_focus_range_m),
        )
        display_range = min(
            float(self.args.global_map_size_m),
            math.ceil(raw_extent / 5.0) * 5.0,
        )
        half_display = display_range / 2.0
        display_center_x = 0.5 * (min_x + max_x)
        display_center_y = 0.5 * (min_y + max_y)
        display_center_x = min(
            max(
                display_center_x,
                float(current_pose[0]) - half_display,
            ),
            float(current_pose[0]) + half_display,
        )
        display_center_y = min(
            max(
                display_center_y,
                float(current_pose[1]) - half_display,
            ),
            float(current_pose[1]) + half_display,
        )
        display_cells = max(
            8,
            int(
                math.ceil(
                    display_range
                    / self.args.global_resolution_m
                )
            ),
        )
        display_resolution = (
            display_range / display_cells
        )
        display_origin_x = (
            display_center_x - half_display
        )
        display_origin_y = (
            display_center_y - half_display
        )
        display_coordinates = (
            np.arange(display_cells, dtype=np.float64) + 0.5
        ) * display_resolution
        display_world_x = (
            display_origin_x
            + display_coordinates[None, :]
        )
        display_world_y = (
            display_origin_y
            + display_range
            - display_coordinates[:, None]
        )
        display_world_x, display_world_y = np.broadcast_arrays(
            display_world_x,
            display_world_y,
        )
        global_scores, global_inside = (
            self._sample_incremental_layers(
                display_world_x,
                display_world_y,
            )
        )
        global_observed = (
            global_inside
            & (np.abs(global_scores) > 1e-6)
        )
        obstacle_raw = (
            global_observed
            & (
                global_scores
                >= self.global_mapper.occupied_threshold
            )
        ).astype(np.uint8) * 255
        road_raw = (
            global_observed
            & (global_scores <= self.global_mapper.free_threshold)
            & (obstacle_raw == 0)
        ).astype(np.uint8) * 255
        display_robot_u = int(
            math.floor(
                (float(current_pose[0]) - display_origin_x)
                / display_resolution
            )
        )
        display_robot_v = int(
            math.floor(
                (
                    display_origin_y
                    + display_range
                    - float(current_pose[1])
                )
                / display_resolution
            )
        )
        display_robot_pixel = None
        if (
            0 <= display_robot_u < display_cells
            and 0 <= display_robot_v < display_cells
        ):
            display_robot_pixel = (
                display_robot_u,
                display_robot_v,
            )
        road_internal, obstacle_internal, _ = (
            clean_geometric_bev_masks(
                road_raw,
                obstacle_raw,
                display_resolution,
                robot_pixel=display_robot_pixel,
                robot_clearance_m=min(
                    0.22,
                    float(self.args.map_robot_clearance_m),
                ),
            )
        )
        road_mask = _resize_mask(road_internal, size)
        obstacle_mask = _resize_mask(
            obstacle_internal,
            size,
        )
        display_resolution = display_range / float(size)
        obstacle_mask = (
            _keep_large_components(
                obstacle_mask,
                max(
                    16,
                    int(
                        math.ceil(
                            0.04
                            / (
                                display_resolution
                                * display_resolution
                            )
                        )
                    ),
                ),
            )
            * 255
        )
        road_mask[obstacle_mask > 0] = 0
        road_mask = (
            _keep_large_components(
                road_mask,
                max(
                    64,
                    int(
                        math.ceil(
                            0.20
                            / (
                                display_resolution
                                * display_resolution
                            )
                        )
                    ),
                ),
            )
            * 255
        )
        unknown_mask = (
            (road_mask == 0) & (obstacle_mask == 0)
        ).astype(np.uint8) * 255
        mapping_layers = self._mapping_layer_items()
        total_tiles = sum(
            len(layer[1].tiles)
            for _, layer in mapping_layers
        )
        with self.lock:
            self.global_incremental_status = {
                "mode": "incremental_local_to_global",
                "mapping_epoch": int(
                    getattr(self, "mapping_epoch", 0)
                ),
                "mapping_epochs": int(len(mapping_layers)),
                "revision": int(
                    self.incremental_global.revision
                ),
                "commit_count": int(
                    self.incremental_global.commit_count
                ),
                "tiles": int(
                    total_tiles
                ),
                "bounds": [round(value, 3) for value in (
                    global_bounds
                )],
                "last_commit": dict(commit),
            }
        return (
            road_mask,
            obstacle_mask,
            unknown_mask,
            display_center_x,
            display_center_y,
            display_range,
        )

    def render_global(self):
        with self.lock:
            cloud = self.latest_cloud
            odom = self.latest_odom
        if odom is None:
            return
        current_pose = self._pose_anchor(odom)
        size = self.args.size
        layers = self._global_layers(cloud, current_pose, size)
        if layers is None:
            return
        (
            road_mask,
            obstacle_mask,
            unknown_mask,
            center_x,
            center_y,
            view_range,
        ) = layers
        pixels_per_m = size / view_range
        center = size // 2
        robot_u = int(round(
            center + (current_pose[0] - center_x) * pixels_per_m
        ))
        robot_v = int(round(
            center - (current_pose[1] - center_y) * pixels_per_m
        ))
        robot_seed = np.zeros_like(road_mask)
        if 0 <= robot_u < size and 0 <= robot_v < size:
            cv2.circle(
                robot_seed,
                (robot_u, robot_v),
                max(
                    2,
                    int(round(
                        self.args.map_robot_clearance_m * pixels_per_m
                    )),
                ),
                255,
                -1,
                cv2.LINE_AA,
            )
            robot_seed[obstacle_mask > 0] = 0
            road_mask = cv2.bitwise_or(road_mask, robot_seed)
            unknown_mask[robot_seed > 0] = 0
        self._process_global_plan(
            current_pose,
            road_mask,
            unknown_mask,
            center_x,
            center_y,
            view_range,
        )
        with self.lock:
            path_world = (
                list(self.global_path_world)
                if self.global_path_world is not None
                else None
            )
            waypoints_world = (
                list(self.global_waypoints_world)
                if self.global_waypoints_world is not None
                else None
            )

        image = np.full((size, size, 3), (24, 24, 26), dtype=np.uint8)
        safety_image = build_global_safety_image(
            road_mask,
            obstacle_mask,
            unknown_mask,
        )
        image[obstacle_mask > 0] = (48, 48, 92)
        image[road_mask > 0] = (120, 170, 105)
        for contour in cv2.findContours(
            road_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )[0]:
            if cv2.contourArea(contour) < 40:
                continue
            cv2.drawContours(
                image,
                [cv2.approxPolyDP(contour, 2.0, True)],
                -1,
                (0, 225, 255),
                2,
                cv2.LINE_AA,
            )
        for contour in cv2.findContours(
            obstacle_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )[0]:
            if cv2.contourArea(contour) < 40:
                continue
            cv2.drawContours(
                image,
                [cv2.approxPolyDP(contour, 2.0, True)],
                -1,
                (65, 65, 175),
                1,
                cv2.LINE_AA,
            )

        robot_u = int(round(center + (current_pose[0] - center_x) * pixels_per_m))
        robot_v = int(round(center - (current_pose[1] - center_y) * pixels_per_m))
        if 0 <= robot_u < size and 0 <= robot_v < size:
            tip_u = int(
                round(
                    robot_u
                    + math.cos(current_pose[2]) * 0.7 * pixels_per_m
                )
            )
            tip_v = int(
                round(
                    robot_v
                    - math.sin(current_pose[2]) * 0.7 * pixels_per_m
                )
            )
            cv2.arrowedLine(
                image,
                (robot_u, robot_v),
                (tip_u, tip_v),
                (245, 245, 245),
                7,
                cv2.LINE_AA,
                tipLength=0.25,
            )
            cv2.arrowedLine(
                image,
                (robot_u, robot_v),
                (tip_u, tip_v),
                (255, 0, 255),
                4,
                cv2.LINE_AA,
                tipLength=0.25,
            )
            cv2.circle(
                image,
                (robot_u, robot_v),
                max(4, int(round(0.10 * pixels_per_m))),
                (255, 0, 255),
                -1,
                cv2.LINE_AA,
            )

        if path_world is not None and len(path_world) >= 2:
            path_pixels = np.array(
                [
                    [
                        int(round(
                            center
                            + (point[0] - center_x) * pixels_per_m
                        )),
                        int(round(
                            center
                            - (point[1] - center_y) * pixels_per_m
                        )),
                    ]
                    for point in path_world
                ],
                dtype=np.int32,
            )
            cv2.polylines(
                image,
                [path_pixels],
                False,
                (255, 110, 0),
                max(5, int(round(0.16 * pixels_per_m))),
                cv2.LINE_AA,
            )
            for point in (path_pixels[0], path_pixels[-1]):
                cv2.circle(
                    image,
                    tuple(point),
                    max(5, int(round(0.13 * pixels_per_m))),
                    (255, 110, 0),
                    -1,
                    cv2.LINE_AA,
                )
        if waypoints_world is not None:
            for point in waypoints_world:
                pixel = (
                    int(round(
                        center + (point[0] - center_x) * pixels_per_m
                    )),
                    int(round(
                        center - (point[1] - center_y) * pixels_per_m
                    )),
                )
                cv2.circle(
                    image,
                    pixel,
                    max(4, int(round(0.10 * pixels_per_m))),
                    (0, 255, 255),
                    -1,
                    cv2.LINE_AA,
                )

        stamp = self.get_clock().now().to_msg()
        safety_message = Image()
        safety_message.header.stamp = stamp
        safety_message.header.frame_id = "world"
        safety_message.height = size
        safety_message.width = size
        safety_message.encoding = "bgr8"
        safety_message.is_bigendian = 0
        safety_message.step = size * 3
        safety_message._data = safety_image.tobytes()
        self.global_safety_image_pub.publish(safety_message)

        message = Image()
        message.header.stamp = stamp
        message.header.frame_id = "world"
        message.height = size
        message.width = size
        message.encoding = "bgr8"
        message.is_bigendian = 0
        message.step = size * 3
        message._data = image.tobytes()
        self.global_image_pub.publish(message)
        with self.lock:
            update_result = dict(
                self.global_last_update_result
            )
            incremental_status = dict(
                self.global_incremental_status
            )
            reset_epoch = self.pose_reset_epoch
            reset_count = int(self.pose_reset_count)
            reset_status = dict(self.pose_reset_status)
            correction_count = int(
                self.pose_correction_count
            )
            correction_status = dict(
                self.pose_correction_status
            )
        global_meta = {
            "stamp": (
                message.header.stamp.sec
                + message.header.stamp.nanosec * 1e-9
            ),
            "size": size,
            "center_x": center_x,
            "center_y": center_y,
            "view_range_m": view_range,
            "robot_x": current_pose[0],
            "robot_y": current_pose[1],
            "robot_z": 0.0,
            "robot_yaw": current_pose[2],
            "map_source": "incremental_corridor_to_global_log_odds",
            "lidar_sources": ["Mid-360", "L1"],
            "geometry_cleanup": {
                "isolated_obstacle_spurs_removed": True,
                "small_obstacle_fragments_removed": True,
                "road_spurs_removed": True,
                "corridor_focus_filter": True,
                "clearance_blocks_collision_safety": False,
            },
            "corridor_focus": {
                "view_range_m": float(
                    self.args.global_focus_range_m
                ),
                "half_width_m": float(
                    self.args.global_corridor_half_width_m
                ),
                "orientation_source": (
                    "dominant_connected_corridor_axis"
                ),
                "obstacle_margin_m": float(
                    self.args.global_corridor_obstacle_margin_m
                ),
                "directional_length_m": float(
                    self.args.global_corridor_directional_length_m
                ),
                "internal_global_history_retained": True,
            },
            "incremental_global": incremental_status,
            "mapping_correction": {
                "pose_reset_epoch": reset_epoch,
                "pose_reset_count": reset_count,
                "pose_reset": reset_status,
                "map_correction_count": correction_count,
                "map_correction": correction_status,
                "history_preserved": True,
            },
            "revision": int(self.global_mapper.revision),
            "last_update": update_result,
        }
        self.global_meta_pub.publish(
            String(data=json.dumps(global_meta, ensure_ascii=False))
        )
    def render(self):
        with self.lock:
            cloud = self.latest_cloud
            odom = self.latest_odom
            range_m = self.range_m
            stable_image = self.stable_image
            stable_image_bytes = self.stable_image_bytes
            stable_pose = self.stable_pose
            stable_cloud_stamp = self.stable_cloud_stamp
        if odom is None:
            return

        current_pose = self._pose_anchor(odom)
        if cloud is None or cloud.header is None:
            current_cloud_stamp = None
        else:
            current_cloud_stamp = (
                int(cloud.header.stamp.sec),
                int(cloud.header.stamp.nanosec),
            )
        if (
            stable_image is not None
            and stable_pose is not None
            and not self._pose_changed(stable_pose, current_pose)
            and stable_cloud_stamp == current_cloud_stamp
        ):
            self._publish_image(
                stable_image,
                stable_image_bytes,
            )
            return
        if cloud is None:
            return

        size = self.args.size
        px_per_m = size / range_m
        center = size // 2
        half = range_m / 2.0
        yy, xx = np.ogrid[:size, :size]
        circle = (
            (xx - center) ** 2 + (yy - center) ** 2
            <= (center - 2) ** 2
        )
        layers = self._local_layers(
            cloud,
            odom,
            size,
            range_m,
        )
        if layers is None:
            return
        ground_mask, obstacle_mask = layers

        road_mask = ground_mask & (~obstacle_mask)
        cv2.circle(
            road_mask,
            (center, center),
            max(
                10,
                int(round(
                    self.args.map_robot_clearance_m * px_per_m
                )),
            ),
            255,
            -1,
        )
        road_mask = self._largest_component_near_center(
            road_mask,
            center,
            max(12, int(round(0.8 * px_per_m))),
        )
        # Keep measured obstacles even when their road component is
        # disconnected from the robot.
        obstacle_display = obstacle_mask

        road_contours, _ = cv2.findContours(
            road_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        obstacle_contours, _ = cv2.findContours(
            obstacle_display,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        image = np.full((size, size, 3), (24, 24, 26), dtype=np.uint8)
        image[obstacle_display > 0] = (48, 48, 92)
        image[road_mask > 0] = (120, 170, 105)

        for contour in road_contours:
            if cv2.contourArea(contour) < 250:
                continue
            simplified = cv2.approxPolyDP(contour, 3.0, True)
            cv2.drawContours(
                image,
                [simplified],
                -1,
                (0, 225, 255),
                3,
                cv2.LINE_AA,
            )
        for contour in obstacle_contours:
            if cv2.contourArea(contour) < 280:
                continue
            simplified = cv2.approxPolyDP(contour, 2.5, True)
            cv2.drawContours(
                image,
                [simplified],
                -1,
                (65, 65, 175),
                2,
                cv2.LINE_AA,
            )

        arrow_tip = (center, center - int(round(0.58 * px_per_m)))
        cv2.arrowedLine(
            image,
            (center, center),
            arrow_tip,
            (245, 245, 245),
            7,
            cv2.LINE_AA,
            tipLength=0.28,
        )
        cv2.arrowedLine(
            image,
            (center, center),
            arrow_tip,
            (255, 0, 255),
            4,
            cv2.LINE_AA,
            tipLength=0.28,
        )
        cv2.circle(
            image,
            (center, center),
            max(7, int(round(0.14 * px_per_m))),
            (245, 245, 245),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            image,
            (center, center),
            max(4, int(round(0.09 * px_per_m))),
            (255, 0, 255),
            -1,
            cv2.LINE_AA,
        )

        grid = OccupancyGrid()
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.header.frame_id = "bev"
        grid.info.resolution = 1.0 / px_per_m
        grid.info.width = size
        grid.info.height = size
        grid.info.origin.position.x = -half
        grid.info.origin.position.y = -half
        grid.info.origin.orientation.w = 1.0
        values = np.full((size, size), -1, dtype=np.int8)
        values[circle] = 0
        values[obstacle_display > 0] = 100
        values[road_mask > 0] = 0
        grid._data = np.flipud(values).tobytes()
        self.grid_pub.publish(grid)

        def to_bev(pixel_u, pixel_v):
            return (
                (float(pixel_u) - center) / px_per_m,
                (center - float(pixel_v)) / px_per_m,
                0.04,
            )

        def contour_marker(
            marker_id,
            contours,
            color,
            width,
            min_area,
        ):
            marker = Marker()
            marker.header.frame_id = "bev"
            marker.header.stamp = grid.header.stamp
            marker.ns = "bev_road_structure"
            marker.id = marker_id
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = width
            marker.color.r, marker.color.g, marker.color.b = color
            marker.color.a = 1.0
            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue
                simplified = cv2.approxPolyDP(
                    contour,
                    3.0,
                    True,
                )
                contour_points = simplified.reshape(-1, 2)
                for index in range(len(contour_points)):
                    x0, y0, z0 = to_bev(*contour_points[index])
                    x1, y1, z1 = to_bev(
                        *contour_points[
                            (index + 1) % len(contour_points)
                        ]
                    )
                    marker.points.append(Point(x=x0, y=y0, z=z0))
                    marker.points.append(Point(x=x1, y=y1, z=z1))
            return marker

        markers = MarkerArray()
        markers.markers.append(
            contour_marker(
                1,
                road_contours,
                (1.0, 0.88, 0.0),
                0.10,
                250,
            )
        )
        markers.markers.append(
            contour_marker(
                2,
                obstacle_contours,
                (0.68, 0.25, 0.25),
                0.08,
                280,
            )
        )

        robot_marker = Marker()
        robot_marker.header.frame_id = "bev"
        robot_marker.header.stamp = grid.header.stamp
        robot_marker.ns = "bev_robot"
        robot_marker.id = 3
        robot_marker.type = Marker.ARROW
        robot_marker.action = Marker.ADD
        robot_marker.pose.position.z = 0.08
        robot_marker.pose.orientation.z = math.sqrt(0.5)
        robot_marker.pose.orientation.w = math.sqrt(0.5)
        robot_marker.scale.x = 0.75
        robot_marker.scale.y = 0.18
        robot_marker.scale.z = 0.18
        robot_marker.color.r = 1.0
        robot_marker.color.g = 0.0
        robot_marker.color.b = 1.0
        robot_marker.color.a = 1.0
        markers.markers.append(robot_marker)
        self.marker_pub.publish(markers)

        encoded = image.tobytes()
        with self.lock:
            self.stable_image = image
            self.stable_image_bytes = encoded
            self.stable_pose = current_pose
            self.stable_cloud_stamp = current_cloud_stamp
        self._publish_image(image, encoded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cloud-topic",
        default="/LIO/clouds_lidar",
        help=(
            "fused Mid-360 + L1 point cloud; the legacy "
            "/grid_map/occupancy source is only used when explicitly set"
        ),
    )
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
    parser.add_argument(
        "--pose-reset-epoch-topic",
        default="/LIO/pgo/pose_reset_epoch",
    )
    parser.add_argument(
        "--map-correction-topic",
        default="/LIO/pgo/map_correction",
    )
    parser.add_argument("--image-topic", default="/bev_map/image")
    parser.add_argument(
        "--global-image-topic",
        default="/bev_map/global_image",
    )
    parser.add_argument(
        "--global-safety-image-topic",
        default="/bev_map/global_safety_image",
        help=(
            "overlay-free global occupancy image used for geometric "
            "BEV safety masks and BEV A* validation"
        ),
    )
    parser.add_argument(
        "--global-meta-topic",
        default="/bev_map/global_meta",
    )
    parser.add_argument("--grid-topic", default="/bev_map/occupancy")
    parser.add_argument("--marker-topic", default="/bev_map/markers")
    parser.add_argument("--zoom-topic", default="/bev_map/zoom")
    parser.add_argument("--range-m", type=float, default=9.0)
    parser.add_argument("--min-range-m", type=float, default=3.0)
    parser.add_argument("--max-range-m", type=float, default=20.0)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument(
        "--global-map-size-m", type=float, default=120.0
    )
    parser.add_argument(
        "--global-resolution-m", type=float, default=0.1
    )
    parser.add_argument(
        "--global-local-map-size-m", type=float, default=24.0
    )
    parser.add_argument(
        "--global-lidar-max-range-m", type=float, default=12.0
    )
    parser.add_argument(
        "--global-lidar-min-range-m", type=float, default=0.25
    )
    parser.add_argument(
        "--global-lidar-max-height-m", type=float, default=1.6
    )
    parser.add_argument(
        "--global-ray-angle-bins", type=int, default=720
    )
    parser.add_argument(
        "--global-obstacle-support-cell-m",
        type=float,
        default=0.12,
    )
    parser.add_argument(
        "--global-min-support-points",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--global-focus-range-m",
        type=float,
        default=12.0,
        help=(
            "corridor-focused view range centered on the robot; the "
            "underlying Cartographer history remains global"
        ),
    )
    parser.add_argument(
        "--global-corridor-half-width-m",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--global-corridor-obstacle-margin-m",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--global-corridor-directional-length-m",
        type=float,
        default=1.20,
    )
    parser.add_argument(
        "--global-update-interval-s", type=float, default=0.25
    )
    parser.add_argument(
        "--global-pose-max-skew-s", type=float, default=0.50
    )
    parser.add_argument(
        "--global-odom-history-size", type=int, default=100
    )
    parser.add_argument(
        "--global-render-interval", type=float, default=0.5
    )
    parser.add_argument(
        "--global-plan-robot-radius-m", type=float, default=0.12
    )
    parser.add_argument(
        "--global-plan-preferred-clearance-m",
        type=float,
        default=0.55,
    )
    parser.add_argument(
        "--global-plan-clearance-weight",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--global-plan-turn-weight",
        type=float,
        default=0.55,
    )
    parser.add_argument(
        "--global-plan-margin-m", type=float, default=5.0
    )
    parser.add_argument(
        "--stable-translation-m", type=float, default=0.04
    )
    parser.add_argument("--stable-yaw-deg", type=float, default=1.5)
    parser.add_argument(
        "--map-robot-clearance-m", type=float, default=0.42
    )
    args = parser.parse_args()
    if (
        args.range_m <= 0.0
        or args.min_range_m <= 0.0
        or args.min_range_m > args.range_m
        or args.range_m > args.max_range_m
        or args.size < 128
        or args.rate <= 0.0
        or args.stable_translation_m <= 0.0
        or args.stable_yaw_deg <= 0.0
        or args.global_map_size_m <= 10.0
        or args.global_resolution_m <= 0.0
        or args.global_local_map_size_m <= 0.0
        or args.global_local_map_size_m > args.global_map_size_m
        or args.global_lidar_min_range_m <= 0.0
        or args.global_lidar_min_range_m
        >= args.global_lidar_max_range_m
        or args.global_lidar_max_range_m
        > args.global_map_size_m
        or args.global_lidar_max_height_m <= 0.25
        or args.global_ray_angle_bins < 72
        or args.global_obstacle_support_cell_m <= 0.0
        or args.global_min_support_points < 1
        or args.global_focus_range_m < 8.0
        or args.global_focus_range_m > args.global_map_size_m
        or args.global_corridor_half_width_m <= 0.2
        or (
            args.global_corridor_half_width_m
            >= args.global_focus_range_m / 2.0
        )
        or args.global_corridor_obstacle_margin_m <= 0.0
        or args.global_corridor_directional_length_m <= 0.0
        or args.global_update_interval_s <= 0.0
        or args.global_pose_max_skew_s <= 0.0
        or args.global_odom_history_size < 2
        or args.global_render_interval <= 0.0
        or args.global_plan_robot_radius_m <= 0.0
        or args.global_plan_preferred_clearance_m <= 0.0
        or args.global_plan_clearance_weight < 0.0
        or args.global_plan_turn_weight < 0.0
        or args.global_plan_margin_m <= 0.0
        or args.map_robot_clearance_m <= 0.0
    ):
        parser.error("BEV range, size, rate or stability is invalid")
    rclpy.init()
    node = BevMapNode(args)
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
