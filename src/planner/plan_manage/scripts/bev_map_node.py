#!/usr/bin/env python3
"""Project the SCAN occupancy cloud into an ego-centric BEV image."""

import argparse
import math
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster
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


class BevMapNode(Node):
    def __init__(self, args):
        super().__init__("bev_map_node")
        self.args = args
        self.lock = threading.Lock()
        self.latest_cloud = None
        self.latest_inflated = None
        self.latest_scan = None
        self.latest_odom = None
        self.cached_inflated_mask = None
        self.cached_inflated_at = 0.0
        self.range_m = args.range_m

        self.create_subscription(
            PointCloud2,
            args.cloud_topic,
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PointCloud2,
            args.inflate_topic,
            self.inflate_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PointCloud2,
            args.scan_topic,
            self.scan_callback,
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
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.image_pub = self.create_publisher(
            Image, args.image_topic, image_qos
        )
        self.grid_pub = self.create_publisher(
            OccupancyGrid, args.grid_topic, image_qos
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, args.marker_topic, image_qos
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
        self.get_logger().info(
            "BEV map ready: %s + %s + %s + %s -> %s, %s, %s"
            % (
                args.cloud_topic,
                args.inflate_topic,
                args.scan_topic,
                args.odom_topic,
                args.image_topic,
                args.grid_topic,
                args.marker_topic,
            )
        )

    def cloud_callback(self, message):
        with self.lock:
            self.latest_cloud = message

    def inflate_callback(self, message):
        with self.lock:
            self.latest_inflated = message

    def scan_callback(self, message):
        with self.lock:
            self.latest_scan = message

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
            self.cached_inflated_mask = None
            self.cached_inflated_at = 0.0
        self.get_logger().info(
            "BEV range: %.1f m" % self.range_m
        )

    def odom_callback(self, message):
        with self.lock:
            self.latest_odom = message

    def render(self):
        with self.lock:
            cloud = self.latest_cloud
            inflated = self.latest_inflated
            scan = self.latest_scan
            odom = self.latest_odom
        if cloud is None or inflated is None or odom is None:
            return

        size = self.args.size
        with self.lock:
            range_m = self.range_m
        px_per_m = size / range_m
        center = size // 2
        position = odom.pose.pose.position
        yaw = yaw_from_quaternion(odom.pose.pose.orientation)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        half = range_m / 2.0

        def read_xyz(message):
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

        def project(message, stride=1):
            points = read_xyz(message)
            if points is None or points.shape[0] == 0:
                return None
            if points.ndim != 2 or points.shape[0] == 0:
                return None
            points = points[::stride]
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
            return (
                u[valid],
                v[valid],
                points[valid, 2] - float(position.z),
            )

        actual = project(cloud)
        if actual is None:
            return

        scan_ground = None
        scan_obstacles = None
        if scan is not None:
            scan_points = read_xyz(scan)
            if scan_points is None:
                scan_points = np.empty((0, 3), dtype=np.float64)
            if scan_points.ndim == 2 and scan_points.shape[0] > 20:
                ground_z = float(np.percentile(scan_points[:, 2], 10))
                ground = scan_points[
                    scan_points[:, 2] <= ground_z + 0.12
                ]
                obstacles = scan_points[
                    scan_points[:, 2] > ground_z + 0.22
                ]
                scan_ground = (
                    ground[:, 0],
                    ground[:, 1],
                )
                scan_obstacles = (
                    obstacles[:, 0],
                    obstacles[:, 1],
                )

        actual_mask = np.zeros((size, size), dtype=np.uint8)
        height_map = np.zeros((size, size), dtype=np.float32)
        if actual[0].size:
            actual_mask[actual[1], actual[0]] = 255
            np.maximum.at(
                height_map,
                (actual[1], actual[0]),
                actual[2],
            )
        now = time.monotonic()
        if (
            self.cached_inflated_mask is None
            or now - self.cached_inflated_at >= 0.5
        ):
            inflated_mask = np.zeros((size, size), dtype=np.uint8)
            inflated_points = project(inflated, stride=2)
            if inflated_points is not None and inflated_points[0].size:
                inflated_mask[
                    inflated_points[1], inflated_points[0]
                ] = 255
            inflated_mask = cv2.morphologyEx(
                inflated_mask,
                cv2.MORPH_CLOSE,
                np.ones((3, 3), np.uint8),
            )
            self.cached_inflated_mask = inflated_mask
            self.cached_inflated_at = now
        else:
            inflated_mask = self.cached_inflated_mask

        def scan_mask(points_xy):
            mask = np.zeros((size, size), dtype=np.uint8)
            if points_xy is None or len(points_xy[0]) == 0:
                return mask
            forward = points_xy[0]
            left = points_xy[1]
            valid = (
                (np.abs(forward) <= half)
                & (np.abs(left) <= half)
            )
            u = np.rint(center - left * px_per_m).astype(np.int32)
            v = np.rint(center - forward * px_per_m).astype(np.int32)
            valid &= (u >= 0) & (u < size) & (v >= 0) & (v < size)
            mask[v[valid], u[valid]] = 255
            return mask

        scan_ground_mask = cv2.dilate(
            scan_mask(scan_ground),
            np.ones((5, 5), np.uint8),
        )
        scan_obstacle_mask = cv2.dilate(
            scan_mask(scan_obstacles),
            np.ones((3, 3), np.uint8),
        )
        actual_display = cv2.dilate(
            actual_mask,
            np.ones((3, 3), np.uint8),
        )
        inflated_eroded = cv2.erode(
            inflated_mask,
            np.ones((5, 5), np.uint8),
        )
        inflated_boundary = inflated_mask & (~inflated_eroded)

        free = (actual_display == 0).astype(np.uint8)
        clearance = (
            cv2.distanceTransform(free, cv2.DIST_L2, 5)
            / px_per_m
        )
        yy, xx = np.ogrid[:size, :size]
        circle = (
            (xx - center) ** 2 + (yy - center) ** 2
            <= (center - 3) ** 2
        )

        visible_ground = cv2.dilate(
            scan_ground_mask,
            np.ones((15, 15), np.uint8),
        )
        blocked = (
            (actual_display > 0)
            | (scan_obstacle_mask > 0)
            | (inflated_mask > 0)
        )
        corridor = (
            circle
            & (visible_ground > 0)
            & (~blocked)
        ).astype(np.uint8) * 255
        corridor = cv2.morphologyEx(
            corridor,
            cv2.MORPH_CLOSE,
            np.ones((9, 9), np.uint8),
        )
        corridor = cv2.morphologyEx(
            corridor,
            cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8),
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            corridor,
            8,
        )
        if count > 1:
            seed = labels[
                max(0, center - 20):min(size, center + 20),
                max(0, center - 20):min(size, center + 20),
            ]
            seed_values = seed[seed > 0]
            if seed_values.size:
                keep = int(np.bincount(seed_values).argmax())
            else:
                keep = 1 + int(np.argmax(stats[1:, 4]))
            corridor = (labels == keep).astype(np.uint8) * 255

        if np.count_nonzero(corridor) < 500:
            corridor = (
                circle
                & (actual_display == 0)
                & (inflated_mask == 0)
                & (clearance > 0.35)
            ).astype(np.uint8) * 255

        corridor_contours, _ = cv2.findContours(
            corridor,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        obstacle_contours, _ = cv2.findContours(
            inflated_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if hasattr(cv2, "ximgproc"):
            skeleton_size = 200
            skeleton_small = cv2.resize(
                corridor,
                (skeleton_size, skeleton_size),
                interpolation=cv2.INTER_NEAREST,
            )
            skeleton_small = cv2.ximgproc.thinning(skeleton_small)
            skeleton = cv2.resize(
                skeleton_small,
                (size, size),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            skeleton = cv2.morphologyEx(
                corridor,
                cv2.MORPH_GRADIENT,
                np.ones((3, 3), np.uint8),
            )
        inner_radius = max(8, center - 12)
        inner_mask = (
            (xx - center) ** 2 + (yy - center) ** 2
            <= inner_radius ** 2
        )
        skeleton[~inner_mask] = 0

        image = np.full((size, size, 3), 30, dtype=np.uint8)
        safe = circle & (actual_display == 0)
        norm = np.clip(clearance / 1.2, 0.0, 1.0)
        image[safe, 0] = (24 + 18 * norm[safe]).astype(np.uint8)
        image[safe, 1] = (48 + 82 * norm[safe]).astype(np.uint8)
        image[safe, 2] = (34 + 28 * norm[safe]).astype(np.uint8)

        near = safe & (clearance < 0.35)
        image[near] = (0, 120, 255)

        ground_pixels = safe & (scan_ground_mask > 0)
        image[ground_pixels, 1] = np.minimum(
            255,
            image[ground_pixels, 1].astype(np.int16) + 18,
        ).astype(np.uint8)

        corridor_pixels = corridor > 0
        image[corridor_pixels, 1] = np.maximum(
            image[corridor_pixels, 1],
            105,
        )

        boundary_pixels = circle & (inflated_boundary > 0)
        image[boundary_pixels] = (0, 220, 255)

        actual_pixels = circle & (actual_display > 0)
        if np.any(actual_pixels):
            image[actual_pixels, 0] = 20
            image[actual_pixels, 1] = 20
            image[actual_pixels, 2] = 255

        scan_obstacle_pixels = (
            circle
            & (scan_obstacle_mask > 0)
            & (actual_display == 0)
        )
        image[scan_obstacle_pixels] = (20, 20, 255)

        overlay = image.copy()
        for radius in range(1, int(half) + 1):
            r = int(round(radius * px_per_m))
            if r >= center:
                break
            cv2.circle(
                overlay,
                (center, center),
                r,
                (105, 105, 105),
                1,
                cv2.LINE_AA,
            )
        step = int(round(px_per_m))
        for offset in range(-center, center + 1, step):
            cv2.line(
                overlay,
                (center + offset, 0),
                (center + offset, size - 1),
                (80, 80, 80),
                1,
            )
            cv2.line(
                overlay,
                (0, center + offset),
                (size - 1, center + offset),
                (80, 80, 80),
                1,
            )
        image = cv2.addWeighted(image, 0.82, overlay, 0.18, 0.0)

        for contour in corridor_contours:
            if cv2.contourArea(contour) < 120:
                continue
            cv2.drawContours(
                image,
                [contour],
                -1,
                (30, 255, 30),
                2,
                cv2.LINE_AA,
            )
        for contour in obstacle_contours:
            if cv2.contourArea(contour) < 80:
                continue
            cv2.drawContours(
                image,
                [contour],
                -1,
                (0, 70, 255),
                1,
                cv2.LINE_AA,
            )
        skeleton_display = cv2.dilate(
            skeleton,
            np.ones((3, 3), np.uint8),
        )
        image[skeleton_display > 0] = (255, 255, 0)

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
        values[inflated_mask > 0] = 60
        values[(actual_display > 0) | (scan_obstacle_mask > 0)] = 100
        values[corridor > 0] = 0
        grid._data = np.flipud(values).tobytes()
        self.grid_pub.publish(grid)

        def to_bev(u, v):
            return (
                (float(u) - center) / px_per_m,
                (center - float(v)) / px_per_m,
                0.04,
            )

        def contour_marker(marker_id, contours, color, width):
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
                if cv2.contourArea(contour) < 80:
                    continue
                bx, by, bw, bh = cv2.boundingRect(contour)
                if (
                    bx <= 4
                    or by <= 4
                    or bx + bw >= size - 4
                    or by + bh >= size - 4
                ):
                    continue
                simplified = cv2.approxPolyDP(
                    contour,
                    1.5,
                    True,
                )
                points = simplified.reshape(-1, 2)
                for index in range(len(points)):
                    x0, y0, z0 = to_bev(*points[index])
                    x1, y1, z1 = to_bev(
                        *points[(index + 1) % len(points)]
                    )
                    marker.points.append(Point(x=x0, y=y0, z=z0))
                    marker.points.append(Point(x=x1, y=y1, z=z1))
            return marker

        markers = MarkerArray()
        markers.markers.append(
            contour_marker(
                1, corridor_contours, (0.0, 1.0, 0.0), 0.10
            )
        )
        markers.markers.append(
            contour_marker(
                2, obstacle_contours, (1.0, 0.1, 0.0), 0.08
            )
        )

        skeleton_marker = Marker()
        skeleton_marker.header.frame_id = "bev"
        skeleton_marker.header.stamp = grid.header.stamp
        skeleton_marker.ns = "bev_road_centerline"
        skeleton_marker.id = 3
        skeleton_marker.type = Marker.POINTS
        skeleton_marker.action = Marker.ADD
        skeleton_marker.pose.orientation.w = 1.0
        skeleton_marker.scale.x = 0.12
        skeleton_marker.scale.y = 0.12
        skeleton_marker.color.g = 1.0
        skeleton_marker.color.b = 1.0
        skeleton_marker.color.a = 1.0
        skeleton_y, skeleton_x = np.nonzero(skeleton)
        for index in range(0, len(skeleton_x), 6):
            x, y, z = to_bev(skeleton_x[index], skeleton_y[index])
            skeleton_marker.points.append(Point(x=x, y=y, z=z))
        markers.markers.append(skeleton_marker)

        robot_marker = Marker()
        robot_marker.header.frame_id = "bev"
        robot_marker.header.stamp = grid.header.stamp
        robot_marker.ns = "bev_robot"
        robot_marker.id = 4
        robot_marker.type = Marker.ARROW
        robot_marker.action = Marker.ADD
        robot_marker.pose.position.z = 0.08
        robot_marker.pose.orientation.z = math.sqrt(0.5)
        robot_marker.pose.orientation.w = math.sqrt(0.5)
        robot_marker.scale.x = 0.75
        robot_marker.scale.y = 0.18
        robot_marker.scale.z = 0.18
        robot_marker.color.r = 0.2
        robot_marker.color.g = 1.0
        robot_marker.color.b = 0.2
        robot_marker.color.a = 1.0
        markers.markers.append(robot_marker)
        self.marker_pub.publish(markers)

        cv2.line(
            image,
            (center, center),
            (center, center - int(0.9 * px_per_m)),
            (40, 230, 40),
            3,
            cv2.LINE_AA,
        )
        cv2.circle(
            image, (center, center), int(0.17 * px_per_m), (40, 230, 40), -1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            "FWD",
            (center - 18, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            "L",
            (8, center + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            "R",
            (size - 20, center + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        info = "BEV %.0fm  obstacle_cells=%d  yaw=%+.1f deg" % (
            range_m,
            int(np.count_nonzero(actual_pixels)),
            math.degrees(yaw),
        )
        cv2.putText(
            image,
            "green outline=drivable | cyan=centerline | red=blocked",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(image, (0, size - 28), (size - 1, size - 1), (20, 20, 20), -1)
        cv2.putText(
            image,
            info,
            (8, size - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

        message = Image()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "base"
        message.height = size
        message.width = size
        message.encoding = "bgr8"
        message.is_bigendian = 0
        message.step = size * 3
        # Bypass GeneratedMessage's byte-by-byte sequence validation.
        message._data = image.tobytes()
        self.image_pub.publish(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud-topic", default="/grid_map/occupancy")
    parser.add_argument(
        "--inflate-topic", default="/grid_map/occupancy_inflate"
    )
    parser.add_argument("--scan-topic", default="/LIO/clouds_lidar")
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
    parser.add_argument("--image-topic", default="/bev_map/image")
    parser.add_argument("--grid-topic", default="/bev_map/occupancy")
    parser.add_argument("--marker-topic", default="/bev_map/markers")
    parser.add_argument("--zoom-topic", default="/bev_map/zoom")
    parser.add_argument("--range-m", type=float, default=20.0)
    parser.add_argument("--min-range-m", type=float, default=6.0)
    parser.add_argument("--max-range-m", type=float, default=40.0)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--rate", type=float, default=8.0)
    args = parser.parse_args()
    if (
        args.range_m <= 0.0
        or args.min_range_m <= 0.0
        or args.min_range_m > args.range_m
        or args.range_m > args.max_range_m
        or args.size < 128
        or args.rate <= 0.0
    ):
        parser.error("BEV range, size or rate is invalid")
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
