#!/usr/bin/env python3
"""Publish a clean ego-centric BEV road-structure image."""

import argparse
import json
import math
import threading

import cv2
import numpy as np
import rclpy
from bev_astar import plan_bev_path
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String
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
    image[road_mask > 0] = (120, 170, 105)
    return image


class BevMapNode(Node):
    def __init__(self, args):
        super().__init__("bev_map_node")
        self.args = args
        self.lock = threading.Lock()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest_cloud = None
        self.latest_odom = None
        self.range_m = args.range_m
        self.stable_image = None
        self.stable_image_bytes = None
        self.stable_pose = None
        self.stable_cloud_stamp = None
        self.global_ground = None
        self.global_obstacle = None
        self.global_origin = None
        self.global_last_update_pose = None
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
            args.global_render_interval,
            self.render_global,
        )
        self.get_logger().info(
            "Clean BEV map ready: %s -> %s"
            % (args.cloud_topic, args.image_topic)
        )

    def cloud_callback(self, message):
        with self.lock:
            self.latest_cloud = message

    def odom_callback(self, message):
        with self.lock:
            self.latest_odom = message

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

    def _update_global_map(self, cloud, current_pose):
        if self.global_ground is None:
            cells = int(
                math.ceil(
                    self.args.global_map_size_m
                    / self.args.global_resolution_m
                )
            )
            self.global_ground = np.zeros(
                (cells, cells),
                dtype=np.float32,
            )
            self.global_obstacle = np.zeros(
                (cells, cells),
                dtype=np.float32,
            )
            half = self.args.global_map_size_m / 2.0
            self.global_origin = (
                current_pose[0] - half,
                current_pose[1] - half,
            )

        if self.global_last_update_pose is not None:
            dx = current_pose[0] - self.global_last_update_pose[0]
            dy = current_pose[1] - self.global_last_update_pose[1]
            dyaw = math.atan2(
                math.sin(current_pose[2] - self.global_last_update_pose[2]),
                math.cos(current_pose[2] - self.global_last_update_pose[2]),
            )
            if (
                math.hypot(dx, dy)
                < self.args.global_update_distance_m
                and abs(dyaw)
                < math.radians(self.args.global_update_yaw_deg)
            ):
                return

        points = self._read_xyz(cloud)
        if points is None or points.shape[0] < 20:
            return
        ground_z = self._estimate_ground_z(points[:, 2])
        if ground_z is None:
            return
        resolution = self.args.global_resolution_m
        origin_x, origin_y = self.global_origin
        ix = np.floor((points[:, 0] - origin_x) / resolution).astype(np.int32)
        iy = np.floor((points[:, 1] - origin_y) / resolution).astype(np.int32)
        cells = self.global_ground.shape[0]
        valid = (ix >= 0) & (ix < cells) & (iy >= 0) & (iy < cells)
        if not np.any(valid):
            return
        points = points[valid]
        ix = ix[valid]
        iy = iy[valid]
        z = points[:, 2]
        ground_sel = np.abs(z - ground_z) <= 0.14
        obstacle_sel = z > ground_z + 0.20

        ground_cells = np.unique(
            np.column_stack((iy[ground_sel], ix[ground_sel])),
            axis=0,
        )
        if ground_cells.size:
            gy, gx = ground_cells[:, 0], ground_cells[:, 1]
            self.global_ground[gy, gx] = np.minimum(
                8.0,
                self.global_ground[gy, gx] + 1.0,
            )
            self.global_obstacle[gy, gx] = np.maximum(
                -4.0,
                self.global_obstacle[gy, gx] - 0.4,
            )

        obstacle_cells = np.unique(
            np.column_stack((iy[obstacle_sel], ix[obstacle_sel])),
            axis=0,
        )
        if obstacle_cells.size:
            oy, ox = obstacle_cells[:, 0], obstacle_cells[:, 1]
            self.global_obstacle[oy, ox] = np.minimum(
                8.0,
                self.global_obstacle[oy, ox] + 1.0,
            )
            self.global_ground[oy, ox] = np.maximum(
                -4.0,
                self.global_ground[oy, ox] - 0.4,
            )

        self.global_last_update_pose = current_pose

    def _global_layers(self, cloud, current_pose, size):
        if cloud is None:
            return None
        self._update_global_map(cloud, current_pose)
        if self.global_ground is None:
            return None
        active = (
            (self.global_ground >= self.args.global_ground_threshold)
            | (
                self.global_obstacle
                >= self.args.global_obstacle_threshold
            )
        )
        ys, xs = np.nonzero(active)
        if ys.size == 0:
            return None
        resolution = self.args.global_resolution_m
        origin_x, origin_y = self.global_origin
        robot_ix = int(round((current_pose[0] - origin_x) / resolution))
        robot_iy = int(round((current_pose[1] - origin_y) / resolution))
        min_ix = min(int(xs.min()), robot_ix)
        max_ix = max(int(xs.max()), robot_ix)
        min_iy = min(int(ys.min()), robot_iy)
        max_iy = max(int(ys.max()), robot_iy)
        margin = 2.0
        min_x = origin_x + min_ix * resolution - margin
        max_x = origin_x + (max_ix + 1) * resolution + margin
        min_y = origin_y + min_iy * resolution - margin
        max_y = origin_y + (max_iy + 1) * resolution + margin
        center_x = 0.5 * (min_x + max_x)
        center_y = 0.5 * (min_y + max_y)
        view_range = max(
            10.0,
            max_x - min_x,
            max_y - min_y,
        )
        view_range = min(
            self.args.global_map_size_m,
            math.ceil(view_range / 5.0) * 5.0,
        )
        pixels_per_m = size / view_range
        center = size // 2
        yy, xx = np.mgrid[0:size, 0:size]
        world_x = center_x + (xx - center) / pixels_per_m
        world_y = center_y - (yy - center) / pixels_per_m
        gx = np.floor(
            (world_x - origin_x) / resolution
        ).astype(np.int32)
        gy = np.floor(
            (world_y - origin_y) / resolution
        ).astype(np.int32)
        inside = (
            (gx >= 0)
            & (gx < self.global_ground.shape[1])
            & (gy >= 0)
            & (gy < self.global_ground.shape[0])
        )
        gxc = np.clip(gx, 0, self.global_ground.shape[1] - 1)
        gyc = np.clip(gy, 0, self.global_ground.shape[0] - 1)
        ground_score = self.global_ground[gyc, gxc]
        obstacle_score = self.global_obstacle[gyc, gxc]
        ground_score[~inside] = 0.0
        obstacle_score[~inside] = 0.0
        obstacle_mask = (
            (obstacle_score >= self.args.global_obstacle_threshold)
            & inside
        ).astype(np.uint8) * 255
        road_mask = (
            (ground_score >= self.args.global_ground_threshold)
            & (obstacle_score < self.args.global_obstacle_threshold)
            & inside
        ).astype(np.uint8) * 255
        close_size = max(3, int(round(0.25 * pixels_per_m)) | 1)
        open_size = max(3, int(round(0.10 * pixels_per_m)) | 1)
        road_mask = cv2.morphologyEx(
            road_mask,
            cv2.MORPH_CLOSE,
            np.ones((close_size, close_size), np.uint8),
        )
        road_mask = cv2.morphologyEx(
            road_mask,
            cv2.MORPH_OPEN,
            np.ones((open_size, open_size), np.uint8),
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            road_mask,
            8,
        )
        min_road_area = max(
            120,
            int(round(1.0 * pixels_per_m * pixels_per_m)),
        )
        filtered_road = np.zeros_like(road_mask)
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] >= min_road_area:
                filtered_road[labels == index] = 255
        road_mask = filtered_road
        known_obstacle = (
            obstacle_score >= self.args.global_obstacle_threshold
        ) & inside
        known_free_raw = (
            (ground_score >= self.args.global_ground_threshold)
            & (obstacle_score < self.args.global_obstacle_threshold)
            & inside
        )
        unknown_mask = (
            (~known_free_raw & ~known_obstacle).astype(np.uint8) * 255
        )
        return (
            road_mask,
            obstacle_mask,
            unknown_mask,
            center_x,
            center_y,
            view_range,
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
    parser.add_argument("--cloud-topic", default="/grid_map/occupancy")
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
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
        "--global-update-distance-m", type=float, default=0.12
    )
    parser.add_argument(
        "--global-update-yaw-deg", type=float, default=2.0
    )
    parser.add_argument(
        "--global-render-interval", type=float, default=0.5
    )
    parser.add_argument(
        "--global-ground-threshold", type=float, default=1.0
    )
    parser.add_argument(
        "--global-obstacle-threshold", type=float, default=1.0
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
        or args.global_update_distance_m <= 0.0
        or args.global_update_yaw_deg <= 0.0
        or args.global_render_interval <= 0.0
        or args.global_ground_threshold <= 0.0
        or args.global_obstacle_threshold <= 0.0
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
