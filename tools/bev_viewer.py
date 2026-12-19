#!/usr/bin/env python3
"""Large, zoomable RGB BEV viewer."""

import sys
import threading
import json

import numpy as np
import rclpy
from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QGraphicsEllipseItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
)
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


class RosBridge(QObject):
    local_image_ready = pyqtSignal(QImage)
    fused_image_ready = pyqtSignal(QImage)
    global_image_ready = pyqtSignal(QImage, float)
    global_meta_ready = pyqtSignal(object)
    hsgm_image_ready = pyqtSignal(QImage, float)
    hsgm_meta_ready = pyqtSignal(object)
    geometry_image_ready = pyqtSignal(QImage, float)
    geometry_meta_ready = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        rclpy.init(args=None)
        self.node = Node("bev_viewer")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(
            Image,
            "/vlm_pixel_shadow/bev_target_image",
            self.local_image_callback,
            qos,
        )
        self.node.create_subscription(
            Image,
            "/vlm_pixel_shadow/fused_local_bev",
            self.fused_image_callback,
            qos,
        )
        self.node.create_subscription(
            Image,
            "/bev_map/global_image",
            self.global_image_callback,
            qos,
        )
        self.node.create_subscription(
            String,
            "/bev_map/global_meta",
            self.global_meta_callback,
            10,
        )
        self.node.create_subscription(
            Image,
            "/bev_map/hsgm_image",
            self.hsgm_image_callback,
            qos,
        )
        self.node.create_subscription(
            String,
            "/bev_map/hsgm_meta",
            self.hsgm_meta_callback,
            10,
        )
        self.node.create_subscription(
            Image,
            "/bev_map/hsgm_geometry_image",
            self.geometry_image_callback,
            qos,
        )
        self.node.create_subscription(
            String,
            "/bev_map/hsgm_geometry_meta",
            self.geometry_meta_callback,
            10,
        )
        self.global_goal_pub = self.node.create_publisher(
            PoseStamped,
            "/bev_map/clicked_goal",
            10,
        )
        self.thread = threading.Thread(
            target=rclpy.spin,
            args=(self.node,),
            daemon=True,
        )
        self.thread.start()

    def _to_qimage(self, message):
        if message.encoding not in ("bgr8", "rgb8"):
            return None
        row = np.frombuffer(message.data, dtype=np.uint8).reshape(
            message.height,
            message.step,
        )
        image = row[:, : message.width * 3].reshape(
            message.height,
            message.width,
            3,
        )
        if message.encoding == "bgr8":
            image = image[:, :, ::-1]
        image = np.ascontiguousarray(image)
        qimage = QImage(
            image.data,
            message.width,
            message.height,
            3 * message.width,
            QImage.Format_RGB888,
        ).copy()
        return qimage

    def local_image_callback(self, message):
        image = self._to_qimage(message)
        if image is not None:
            self.local_image_ready.emit(image)

    def fused_image_callback(self, message):
        image = self._to_qimage(message)
        if image is not None:
            self.fused_image_ready.emit(image)

    def global_image_callback(self, message):
        image = self._to_qimage(message)
        if image is not None:
            stamp = (
                float(message.header.stamp.sec)
                + float(message.header.stamp.nanosec) * 1e-9
            )
            self.global_image_ready.emit(image, stamp)

    def global_meta_callback(self, message):
        try:
            meta = json.loads(message.data)
        except (TypeError, ValueError):
            return
        self.global_meta_ready.emit(meta)

    def hsgm_image_callback(self, message):
        image = self._to_qimage(message)
        if image is not None:
            stamp = (
                float(message.header.stamp.sec)
                + float(message.header.stamp.nanosec) * 1e-9
            )
            self.hsgm_image_ready.emit(image, stamp)

    def hsgm_meta_callback(self, message):
        try:
            meta = json.loads(message.data)
        except (TypeError, ValueError):
            return
        self.hsgm_meta_ready.emit(meta)

    def geometry_image_callback(self, message):
        image = self._to_qimage(message)
        if image is not None:
            stamp = (
                float(message.header.stamp.sec)
                + float(message.header.stamp.nanosec) * 1e-9
            )
            self.geometry_image_ready.emit(image, stamp)

    def geometry_meta_callback(self, message):
        try:
            meta = json.loads(message.data)
        except (TypeError, ValueError):
            return
        self.geometry_meta_ready.emit(meta)

    def publish_global_goal(self, world_x, world_y):
        message = PoseStamped()
        message.header.frame_id = "world"
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.pose.position.x = float(world_x)
        message.pose.position.y = float(world_y)
        message.pose.position.z = 0.0
        message.pose.orientation.w = 1.0
        self.global_goal_pub.publish(message)


class BevView(QGraphicsView):
    clicked_global_goal = pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QColor(20, 20, 20))
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.local_image = None
        self.fused_image = None
        self.global_image = None
        self.global_meta = None
        self.global_image_stamp = None
        self.global_meta_by_stamp = {}
        self.hsgm_image = None
        self.hsgm_meta = None
        self.hsgm_image_stamp = None
        self.hsgm_meta_by_stamp = {}
        self.geometry_image = None
        self.geometry_meta = None
        self.geometry_image_stamp = None
        self.geometry_meta_by_stamp = {}
        self.press_position = None
        self.goal_marker = None
        self.view_mode = "fused_local"
        self.modes = (
            "fused_local",
            "hsgm",
            "global_geometry",
            "global",
            "local",
        )
        self.first_frame = True
        self.update_title()

    def update_title(self):
        mode = {
            "fused_local": "Fused Local BEV",
            "global_geometry": "Geometric Global BEV",
            "hsgm": "HSGM Global BEV",
            "global": "Global BEV",
            "local": "Local BEV",
        }[self.view_mode]
        if self.view_mode == "fused_local":
            shortcut = "M: HSGM"
        elif self.view_mode == "hsgm":
            shortcut = "M: Fused Local"
        else:
            shortcut = "M: Fused/HSGM"
        self.setWindowTitle(
            "%s - %s / 1-5 modes / wheel zoom" % (mode, shortcut)
        )

    def set_fused_image(self, qimage):
        self.fused_image = qimage
        if self.view_mode == "fused_local":
            self.display_current()

    def set_local_image(self, qimage):
        self.local_image = qimage
        if self.view_mode == "local":
            self.display_current()

    def set_global_image(self, qimage, stamp):
        self.global_image = qimage
        self.global_image_stamp = stamp
        self.global_meta = self.global_meta_by_stamp.get(stamp)
        if self.view_mode == "global":
            self.display_current()

    def set_global_meta(self, meta):
        stamp = float(meta.get("stamp", 0.0))
        self.global_meta_by_stamp[stamp] = meta
        if self.global_image_stamp == stamp:
            self.global_meta = meta
        if len(self.global_meta_by_stamp) > 30:
            for key in sorted(self.global_meta_by_stamp)[:-20]:
                self.global_meta_by_stamp.pop(key, None)

    def set_hsgm_image(self, qimage, stamp):
        self.hsgm_image = qimage
        self.hsgm_image_stamp = stamp
        self.hsgm_meta = self.hsgm_meta_by_stamp.get(stamp)
        if self.view_mode == "hsgm":
            self.display_current()

    def set_hsgm_meta(self, meta):
        stamp = float(meta.get("stamp", 0.0))
        self.hsgm_meta_by_stamp[stamp] = meta
        if self.hsgm_image_stamp == stamp:
            self.hsgm_meta = meta
        if len(self.hsgm_meta_by_stamp) > 30:
            for key in sorted(self.hsgm_meta_by_stamp)[:-20]:
                self.hsgm_meta_by_stamp.pop(key, None)

    def set_geometry_image(self, qimage, stamp):
        self.geometry_image = qimage
        self.geometry_image_stamp = stamp
        self.geometry_meta = self.geometry_meta_by_stamp.get(stamp)
        if self.view_mode == "global_geometry":
            self.display_current()

    def set_geometry_meta(self, meta):
        stamp = float(meta.get("stamp", 0.0))
        self.geometry_meta_by_stamp[stamp] = meta
        if self.geometry_image_stamp == stamp:
            self.geometry_meta = meta
        if len(self.geometry_meta_by_stamp) > 30:
            for key in sorted(self.geometry_meta_by_stamp)[:-20]:
                self.geometry_meta_by_stamp.pop(key, None)

    def display_current(self):
        images = {
            "fused_local": self.fused_image,
            "global_geometry": self.geometry_image,
            "hsgm": self.hsgm_image,
            "global": self.global_image,
            "local": self.local_image,
        }
        image = images.get(self.view_mode)
        if image is None:
            self.pixmap_item.setPixmap(QPixmap())
            return
        self.pixmap_item.setPixmap(QPixmap.fromImage(image))
        if self.first_frame:
            self.fitInView(
                self.pixmap_item,
                Qt.KeepAspectRatio,
            )
            self.first_frame = False

    def wheelEvent(self, event):
        factor = 1.18 if event.angleDelta().y() > 0 else 1.0 / 1.18
        current = self.transform().m11()
        if 0.15 < current * factor < 20.0:
            self.scale(factor, factor)

    def mousePressEvent(self, event):
        self.press_position = event.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if (
            self.view_mode in ("global_geometry", "hsgm", "global")
            and self.press_position is not None
            and (event.pos() - self.press_position).manhattanLength() <= 4
        ):
            self.select_global_goal(event.pos())

    def select_global_goal(self, view_position):
        using_hsgm = self.view_mode in ("global_geometry", "hsgm")
        if self.view_mode == "global_geometry":
            meta = self.geometry_meta
            image = self.geometry_image
        elif self.view_mode == "hsgm":
            meta = self.hsgm_meta
            image = self.hsgm_image
        else:
            meta = self.global_meta
            image = self.global_image
        if meta is None or self.pixmap_item.pixmap().isNull():
            return
        scene_point = self.mapToScene(view_position)
        if not self.pixmap_item.sceneBoundingRect().contains(scene_point):
            return
        size = int(meta.get("size", 0))
        view_range = float(meta.get("view_range_m", 0.0))
        if size <= 0 or view_range <= 0.0:
            return
        center_x = float(meta.get("center_x", 0.0))
        center_y = float(meta.get("center_y", 0.0))
        if using_hsgm:
            map_left, map_top, map_size, _ = meta.get(
                "map_rect",
                [0, 0, size, size],
            )
            local_x = float(scene_point.x()) - float(map_left)
            local_y = float(scene_point.y()) - float(map_top)
            if not (
                0.0 <= local_x < float(map_size)
                and 0.0 <= local_y < float(map_size)
            ):
                return
            if image is not None:
                color = image.pixelColor(
                    int(scene_point.x()),
                    int(scene_point.y()),
                )
                # HSGM walkable fill is RGB(202, 198, 194).
                if (
                    abs(color.red() - 202) > 62
                    or abs(color.green() - 198) > 62
                    or abs(color.blue() - 194) > 62
                ):
                    return
            norm_x = local_x / max(1.0, float(map_size) - 1.0)
            norm_y = local_y / max(1.0, float(map_size) - 1.0)
            world_x = center_x + (norm_x - 0.5) * view_range
            world_y = center_y + (0.5 - norm_y) * view_range
        else:
            if image is not None:
                color = image.pixelColor(
                    int(scene_point.x()),
                    int(scene_point.y()),
                )
                if color.red() + color.green() + color.blue() < 90:
                    return
            center_px = size // 2
            pixels_per_m = size / view_range
            world_x = (
                center_x
                + (scene_point.x() - center_px) / pixels_per_m
            )
            world_y = (
                center_y
                - (scene_point.y() - center_px) / pixels_per_m
            )
        if self.goal_marker is not None:
            self.scene.removeItem(self.goal_marker)
        pen = QPen(QColor(40, 255, 80))
        pen.setWidth(3)
        self.goal_marker = QGraphicsEllipseItem(-8, -8, 16, 16)
        self.goal_marker.setPen(pen)
        self.goal_marker.setPos(scene_point)
        self.scene.addItem(self.goal_marker)
        self.clicked_global_goal.emit(world_x, world_y)
        target_name = {
            "global_geometry": "Geometric Global BEV",
            "hsgm": "HSGM Global BEV",
            "global": "Global BEV",
        }.get(self.view_mode, "Global")
        self.setWindowTitle(
            "%s Target [%.2f, %.2f]  M toggle"
            % (
                target_name,
                world_x,
                world_y,
            )
        )

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_M:
            if self.view_mode == "fused_local":
                self.view_mode = "hsgm"
            else:
                self.view_mode = "fused_local"
            self.first_frame = True
            self.update_title()
            self.display_current()
            if self.goal_marker is not None:
                self.goal_marker.setVisible(
                    self.view_mode
                    not in ("fused_local", "local")
                )
            return
        digit = event.key() - Qt.Key_1
        if 0 <= digit < len(self.modes):
            self.view_mode = self.modes[digit]
            self.first_frame = True
            self.update_title()
            self.display_current()
            if self.goal_marker is not None:
                self.goal_marker.setVisible(
                    self.view_mode
                    not in ("fused_local", "local")
                )
            return
        if event.key() == Qt.Key_F:
            self.fitInView(
                self.pixmap_item,
                Qt.KeepAspectRatio,
            )
            return
        super().keyPressEvent(event)


def main():
    app = QApplication(sys.argv)
    view = BevView()
    bridge = RosBridge()
    bridge.local_image_ready.connect(view.set_local_image)
    bridge.fused_image_ready.connect(view.set_fused_image)
    bridge.global_image_ready.connect(view.set_global_image)
    bridge.global_meta_ready.connect(view.set_global_meta)
    bridge.hsgm_image_ready.connect(view.set_hsgm_image)
    bridge.hsgm_meta_ready.connect(view.set_hsgm_meta)
    bridge.geometry_image_ready.connect(view.set_geometry_image)
    bridge.geometry_meta_ready.connect(view.set_geometry_meta)
    view.clicked_global_goal.connect(bridge.publish_global_goal)
    view.setGeometry(1280, 0, 1280, 1400)
    view.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
