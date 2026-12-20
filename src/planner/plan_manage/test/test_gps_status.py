import json
from pathlib import Path
import sys
import threading
import time


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from gps_status_node import GpsStatusNode  # noqa: E402


class _Publisher:
    def __init__(self):
        self.payloads = []

    def publish(self, message):
        self.payloads.append(json.loads(message.data))


def _status_node():
    node = GpsStatusNode.__new__(GpsStatusNode)
    node.lock = threading.Lock()
    node.fix = None
    node.fix_received_at = 0.0
    node.have_input = False
    node.last_reason = "等待 Go2 GNSS 数据"
    node.origin = None
    node.sequence = 0
    node.status_pub = _Publisher()
    return node


def test_missing_satellite_fix_never_emits_indoor_coordinates():
    node = _status_node()

    node.publish_status()

    payload = node.status_pub.payloads[-1]
    assert payload["ok"] is False
    assert payload["state"] == "no_data"
    assert "lat" not in payload
    assert "lon" not in payload
    assert payload.get("source") != "slam_anchor"


def test_real_satellite_fix_is_reported_without_anchor_metadata():
    node = _status_node()
    node.fix = {
        "lat": 39.9525,
        "lon": 116.3286,
        "alt": 45.0,
        "quality": 4,
        "satellites": 12,
        "source": "nmea_gga",
    }
    node.fix_received_at = time.monotonic()
    node.have_input = True
    node.last_reason = ""
    node.origin = (39.9525, 116.3286)
    node.sequence = 1

    node.publish_status()

    payload = node.status_pub.payloads[-1]
    assert payload["ok"] is True
    assert payload["state"] == "fix"
    assert payload["lat"] == 39.9525
    assert payload["lon"] == 116.3286
    assert payload["source"] == "nmea_gga"
    assert "distance_from_anchor_m" not in payload
    assert "anchor_source" not in payload
