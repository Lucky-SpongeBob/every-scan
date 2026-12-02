#!/usr/bin/env python3
"""Large, zoomable RGB BEV viewer."""

import sys
import threading

import numpy as np
import rclpy
from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
)
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class RosBridge(QObject):
    image_ready = pyqtSignal(QImage)

    def __init__(self):
        super().__init__()
        rclpy.init(args=None)
        self.node = Node("bev_viewer")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(
            Image,
            "/vlm_pixel_shadow/bev_target_image",
            self.image_callback,
            qos,
        )
        self.thread = threading.Thread(
            target=rclpy.spin,
            args=(self.node,),
            daemon=True,
        )
        self.thread.start()

    def image_callback(self, message):
        if message.encoding not in ("bgr8", "rgb8"):
            return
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
        self.image_ready.emit(qimage)


class BevView(QGraphicsView):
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
        self.first_frame = True
        self.setWindowTitle(
            "BEV RGB Map - mouse wheel zoom / left drag"
        )

    def update_image(self, qimage):
        self.pixmap_item.setPixmap(QPixmap.fromImage(qimage))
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

    def keyPressEvent(self, event):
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
    bridge.image_ready.connect(view.update_image)
    view.setGeometry(1280, 0, 1280, 1400)
    view.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
