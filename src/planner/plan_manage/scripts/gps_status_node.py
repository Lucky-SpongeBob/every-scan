#!/usr/bin/env python3
"""Normalize Go2 GNSS input into NavSatFix and a UI status topic."""

import json
import math
import os
import re
import threading
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import NavSatFix, NavSatStatus
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _normalized(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _find_value(value, names):
    if isinstance(value, dict):
        for key, item in value.items():
            if _normalized(key) in names:
                return item
        for item in value.values():
            found = _find_value(item, names)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for item in value:
            found = _find_value(item, names)
            if found is not None:
                return found
    return None


def _coordinate(value, hemisphere):
    number = _number(value)
    if number is None:
        return None
    degrees = math.floor(number / 100.0)
    minutes = number - degrees * 100.0
    result = degrees + minutes / 60.0
    if str(hemisphere).upper() in ("S", "W"):
        result = -result
    return result


def parse_nmea_sentence(sentence):
    line = sentence.strip()
    if not line.startswith("$"):
        return None
    body, separator, checksum = line.partition("*")
    if separator:
        computed = 0
        for char in body[1:]:
            computed ^= ord(char)
        try:
            expected = int(checksum[:2], 16)
        except ValueError:
            return None
        if computed != expected:
            return None
    fields = body.split(",")
    sentence_type = fields[0][1:].upper()
    if sentence_type.endswith("GGA") and len(fields) >= 10:
        quality = int(_number(fields[6]) or 0)
        latitude = _coordinate(fields[2], fields[3])
        longitude = _coordinate(fields[4], fields[5])
        return {
            "valid": quality > 0 and latitude is not None and longitude is not None,
            "lat": latitude,
            "lon": longitude,
            "alt": _number(fields[9]),
            "quality": quality,
            "satellites": int(_number(fields[7]) or 0),
            "has_input": True,
            "source": "nmea_gga",
        }
    if sentence_type.endswith("RMC") and len(fields) >= 7:
        active = fields[2].upper() == "A"
        latitude = _coordinate(fields[3], fields[4])
        longitude = _coordinate(fields[5], fields[6])
        return {
            "valid": active and latitude is not None and longitude is not None,
            "lat": latitude,
            "lon": longitude,
            "alt": None,
            "quality": 1 if active else 0,
            "satellites": 0,
            "has_input": True,
            "source": "nmea_rmc",
        }
    if sentence_type.endswith("GLL") and len(fields) >= 7:
        active = fields[6].upper() == "A"
        latitude = _coordinate(fields[1], fields[2])
        longitude = _coordinate(fields[3], fields[4])
        return {
            "valid": active and latitude is not None and longitude is not None,
            "lat": latitude,
            "lon": longitude,
            "alt": None,
            "quality": 1 if active else 0,
            "satellites": 0,
            "has_input": True,
            "source": "nmea_gll",
        }
    return None


def _parse_json(text):
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    latitude = _number(_find_value(
        value, {"lat", "latitude", "latdeg", "latitudedeg", "latitudedegrees"}
    ))
    longitude = _number(_find_value(
        value, {"lon", "lng", "long", "longitude", "londeg", "longitudedeg", "longitudedegrees"}
    ))
    if latitude is None or longitude is None:
        return None
    altitude = _number(_find_value(value, {"alt", "altitude", "elevation", "height"}))
    quality_value = _find_value(
        value, {"fix", "fixtype", "quality", "gpsquality", "status"}
    )
    quality = 1
    if isinstance(quality_value, bool):
        quality = 1 if quality_value else 0
    else:
        parsed_quality = _number(quality_value)
        if parsed_quality is not None:
            quality = int(parsed_quality)
    satellites = int(_number(_find_value(
        value, {"satellites", "numsatellites", "satellitecount", "sats"}
    )) or 0)
    valid = (
        quality > 0
        and -90.0 <= latitude <= 90.0
        and -180.0 <= longitude <= 180.0
        and not (abs(latitude) < 1e-9 and abs(longitude) < 1e-9)
    )
    return {
        "valid": valid,
        "lat": latitude,
        "lon": longitude,
        "alt": altitude,
        "quality": quality,
        "satellites": satellites,
        "has_input": True,
        "source": "json",
    }


def parse_gnss_string(text):
    if not isinstance(text, str) or not text.strip():
        return None
    parsed = _parse_json(text.strip())
    if parsed is not None:
        return parsed
    for line in text.replace("\r", "\n").splitlines():
        parsed = parse_nmea_sentence(line)
        if parsed is not None:
            return parsed
    latitude_match = re.search(
        r"(?i)(?:lat|latitude)\s*[:=]\s*(-?\d+(?:\.\d+)?)", text
    )
    longitude_match = re.search(
        r"(?i)(?:lon|lng|longitude)\s*[:=]\s*(-?\d+(?:\.\d+)?)", text
    )
    if latitude_match and longitude_match:
        latitude = float(latitude_match.group(1))
        longitude = float(longitude_match.group(1))
        return {
            "valid": (
                -90.0 <= latitude <= 90.0
                and -180.0 <= longitude <= 180.0
                and not (abs(latitude) < 1e-9 and abs(longitude) < 1e-9)
            ),
            "lat": latitude,
            "lon": longitude,
            "alt": None,
            "quality": 1,
            "satellites": 0,
            "has_input": True,
            "source": "text",
        }
    return None


def haversine_m(lat1, lon1, lat2, lon2):
    radius = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    value = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return radius * 2.0 * math.atan2(math.sqrt(value), math.sqrt(1.0 - value))


class GpsStatusNode(Node):
    def __init__(self):
        super().__init__("go2_gps_status")
        self.lock = threading.Lock()
        self.fix = None
        self.fix_received_at = 0.0
        self.have_input = False
        self.last_reason = "等待 Go2 GNSS 数据"
        self.origin = None
        self.sequence = 0
        self.anchor_lat = _number(os.environ.get("SCAN_ANCHOR_LAT"))
        self.anchor_lon = _number(os.environ.get("SCAN_ANCHOR_LON"))
        self.anchor_x = _number(os.environ.get("SCAN_ANCHOR_X"))
        self.anchor_y = _number(os.environ.get("SCAN_ANCHOR_Y"))
        self.anchor_yaw = math.radians(
            _number(os.environ.get("SCAN_ANCHOR_MAP_YAW_DEG")) or 0.0
        )
        self.anchor_source = os.environ.get(
            "SCAN_ANCHOR_SOURCE", "地图基准点"
        )
        self.anchor_accuracy = _number(
            os.environ.get("SCAN_ANCHOR_ACCURACY_M")
        )
        if self.anchor_accuracy is None:
            self.anchor_accuracy = 500.0
        self.anchor_configured = all(
            value is not None
            for value in (
                self.anchor_lat,
                self.anchor_lon,
                self.anchor_x,
                self.anchor_y,
            )
        )
        self.anchor_fix = None
        self.anchor_received_at = 0.0

        sensor_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        status_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.fix_pub = self.create_publisher(NavSatFix, "/go2/gps/fix", 10)
        self.status_pub = self.create_publisher(
            String, "/go2/gps/status", status_qos
        )
        self.start_marker_pub = self.create_publisher(
            MarkerArray, "/go2/start_position_marker", status_qos
        )
        self.create_subscription(String, "/gnss", self.on_gnss, sensor_qos)
        self.create_subscription(NavSatFix, "/gps/fix", self.on_navsat, sensor_qos)
        self.create_subscription(
            NavSatFix, "/gnss/fix", self.on_navsat, sensor_qos
        )
        self.create_subscription(
            Odometry, "/LIO/odom_vehicle", self.on_odom, sensor_qos
        )
        self.create_timer(0.2, self.publish_status)
        self.publish_start_marker()

    def publish_start_marker(self):
        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = "world"
        clear.header.stamp = stamp
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        height = 1.05
        color = (0.1, 0.85, 1.0, 0.95)
        base = Marker()
        base.header.frame_id = "world"
        base.header.stamp = stamp
        base.ns = "dog_start"
        base.id = 1
        base.type = Marker.CYLINDER
        base.action = Marker.ADD
        base.pose.position.z = 0.03
        base.pose.orientation.w = 1.0
        base.scale.x = base.scale.y = 0.36
        base.scale.z = 0.06
        base.color.r, base.color.g, base.color.b, base.color.a = color
        markers.markers.append(base)

        stem = Marker()
        stem.header.frame_id = "world"
        stem.header.stamp = stamp
        stem.ns = "dog_start"
        stem.id = 2
        stem.type = Marker.CYLINDER
        stem.action = Marker.ADD
        stem.pose.position.z = height / 2.0
        stem.pose.orientation.w = 1.0
        stem.scale.x = stem.scale.y = 0.055
        stem.scale.z = height
        stem.color.r, stem.color.g, stem.color.b, stem.color.a = color
        markers.markers.append(stem)

        head = Marker()
        head.header.frame_id = "world"
        head.header.stamp = stamp
        head.ns = "dog_start"
        head.id = 3
        head.type = Marker.SPHERE
        head.action = Marker.ADD
        head.pose.position.z = height
        head.pose.orientation.w = 1.0
        head.scale.x = head.scale.y = head.scale.z = 0.22
        head.color.r, head.color.g, head.color.b, head.color.a = color
        markers.markers.append(head)

        label = Marker()
        label.header.frame_id = "world"
        label.header.stamp = stamp
        label.ns = "dog_start"
        label.id = 4
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.z = height + 0.28
        label.pose.orientation.w = 1.0
        label.scale.z = 0.24
        label.color.r, label.color.g, label.color.b, label.color.a = color
        label.text = "DOG START"
        markers.markers.append(label)
        self.start_marker_pub.publish(markers)

    def on_navsat(self, message):
        if (
            not math.isfinite(message.latitude)
            or not math.isfinite(message.longitude)
            or message.status.status < NavSatStatus.STATUS_FIX
        ):
            with self.lock:
                self.have_input = True
                self.last_reason = "等待卫星定位"
            return
        fix = {
            "lat": float(message.latitude),
            "lon": float(message.longitude),
            "alt": (
                float(message.altitude)
                if math.isfinite(message.altitude)
                else None
            ),
            "quality": 1,
            "satellites": 0,
            "source": "navsatfix",
        }
        self._update_fix(fix)

    def on_gnss(self, message):
        parsed = parse_gnss_string(message.data)
        if parsed is None:
            with self.lock:
                self.have_input = True
                self.last_reason = "GNSS 数据格式未识别"
            return
        if not parsed.get("valid"):
            with self.lock:
                self.have_input = True
                self.last_reason = "等待卫星定位"
            return
        self._update_fix(parsed)

    def _update_fix(self, fix):
        now = time.monotonic()
        with self.lock:
            self.fix = fix
            self.fix_received_at = now
            self.have_input = True
            self.last_reason = ""
            if self.origin is None:
                self.origin = (fix["lat"], fix["lon"])
            self.sequence += 1
        message = NavSatFix()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "gps"
        message.status.status = (
            NavSatStatus.STATUS_GBAS_FIX
            if fix.get("quality", 1) >= 4
            else NavSatStatus.STATUS_FIX
        )
        message.status.service = NavSatStatus.SERVICE_GPS
        message.latitude = fix["lat"]
        message.longitude = fix["lon"]
        message.altitude = fix.get("alt") if fix.get("alt") is not None else float("nan")
        message.position_covariance = [4.0, 0.0, 0.0,
                                       0.0, 4.0, 0.0,
                                       0.0, 0.0, 9.0]
        message.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.fix_pub.publish(message)

    def on_odom(self, message):
        if not self.anchor_configured:
            return
        dx = float(message.pose.pose.position.x) - self.anchor_x
        dy = float(message.pose.pose.position.y) - self.anchor_y
        east = dx * math.cos(self.anchor_yaw) + dy * math.sin(self.anchor_yaw)
        north = -dx * math.sin(self.anchor_yaw) + dy * math.cos(self.anchor_yaw)
        radius = 6378137.0
        latitude = self.anchor_lat + math.degrees(north / radius)
        longitude = self.anchor_lon + math.degrees(
            east / (radius * math.cos(math.radians(self.anchor_lat)))
        )
        with self.lock:
            self.anchor_fix = {
                "lat": latitude,
                "lon": longitude,
                "distance": math.hypot(dx, dy),
                "source": "slam_anchor",
            }
            self.anchor_received_at = time.monotonic()

    def publish_status(self):
        now = time.monotonic()
        with self.lock:
            fix = dict(self.fix) if self.fix is not None else None
            age = now - self.fix_received_at if fix is not None else None
            anchor_fix = (
                dict(self.anchor_fix)
                if self.anchor_fix is not None
                else None
            )
            anchor_age = (
                now - self.anchor_received_at
                if anchor_fix is not None
                else None
            )
            have_input = self.have_input
            reason = self.last_reason
            origin = self.origin
            sequence = self.sequence
            anchor_source = self.anchor_source
        if fix is not None and age is not None and age <= 10.0:
            travel = 0.0
            if origin is not None:
                travel = haversine_m(
                    origin[0], origin[1], fix["lat"], fix["lon"]
                )
            quality = fix.get("quality", 0)
            accuracy = 2.0 if quality >= 4 else (10.0 if quality >= 1 else 50.0)
            data = {
                "ok": True,
                "state": "fix",
                "lat": fix["lat"],
                "lon": fix["lon"],
                "alt": fix.get("alt"),
                "quality": quality,
                "accuracy_m": accuracy,
                "satellites": fix.get("satellites", 0),
                "source": fix.get("source", "unknown"),
                "age_s": round(age, 2),
                "travel_m": round(travel, 2),
                "sequence": sequence,
            }
        elif anchor_fix is not None and anchor_age is not None and anchor_age <= 2.0:
            data = {
                "ok": True,
                "state": "indoor_anchor",
                "lat": anchor_fix["lat"],
                "lon": anchor_fix["lon"],
                "alt": None,
                "quality": 0,
                "satellites": 0,
                "source": anchor_fix["source"],
                "age_s": round(anchor_age, 2),
                "distance_from_anchor_m": round(
                    anchor_fix["distance"], 2
                ),
                "anchor_source": anchor_source,
                "accuracy_m": round(self.anchor_accuracy, 1),
                "sequence": sequence,
            }
        else:
            data = {
                "ok": False,
                "state": "waiting" if have_input else "no_data",
                "message": reason or ("卫星定位已超时" if fix is not None else "等待 Go2 GNSS 数据"),
                "age_s": round(age, 2) if age is not None else None,
                "sequence": sequence,
            }
        self.status_pub.publish(String(data=json.dumps(data, ensure_ascii=False)))


def main():
    rclpy.init()
    node = GpsStatusNode()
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
