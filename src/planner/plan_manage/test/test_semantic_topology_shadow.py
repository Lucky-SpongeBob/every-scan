import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from semantic_topology.shadow import (
    BoundedJsonlRecorder,
    SAFETY_OBSTACLE_BGR,
    SAFETY_UNKNOWN_BGR,
    SAFETY_WALKABLE_BGR,
    ShadowStabilityMetrics,
    build_shadow_record,
    decode_global_safety_image,
    semantic_object_signature,
    snapshot_from_safety_image,
)
from semantic_topology_observer import _map_correction_values


def safety_image():
    height, width = 200, 200
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:, :] = SAFETY_UNKNOWN_BGR
    image[20:180, 20:100] = SAFETY_WALKABLE_BGR
    image[90:110, 100:180] = SAFETY_WALKABLE_BGR
    image[20:180, 180:190] = SAFETY_OBSTACLE_BGR
    return image


def test_decodes_overlay_free_safety_colours_exactly():
    image = safety_image()
    walkable, blocked, unknown = decode_global_safety_image(image)
    assert walkable.shape == (200, 200)
    assert int(np.count_nonzero(walkable)) == 12800 + 1600
    assert int(np.count_nonzero(blocked)) == 1600
    assert int(np.count_nonzero(unknown)) == 40000 - 14400 - 1600
    assert not np.any(walkable & blocked)
    assert not np.any(walkable & unknown)


def test_map_correction_message_conversion_preserves_yaw_and_rejects_zero():
    half_yaw = math.pi / 4.0
    message = SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=1.25, y=-0.5),
            rotation=SimpleNamespace(
                x=0.0,
                y=0.0,
                z=math.sin(half_yaw),
                w=math.cos(half_yaw),
            ),
        )
    )
    dx, dy, yaw = _map_correction_values(message)
    assert dx == pytest.approx(1.25)
    assert dy == pytest.approx(-0.5)
    assert yaw == pytest.approx(math.pi / 2.0)

    zero = SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=0.0, y=0.0),
            rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=0.0),
        )
    )
    with pytest.raises(ValueError):
        _map_correction_values(zero)


def test_snapshot_preserves_map_coordinates_revision_and_reset_epoch():
    snapshot, source = snapshot_from_safety_image(
        safety_image(),
        {
            "center_x": 3.0,
            "center_y": -2.0,
            "view_range_m": 20.0,
            "revision": 17,
            "stamp": 456.25,
            "robot_x": 1.0,
            "robot_y": -1.0,
            "robot_yaw": 0.4,
            "mapping_correction": {"pose_reset_epoch": 6},
        },
        processing_size=100,
    )
    assert snapshot.width == 100
    assert snapshot.height == 100
    assert snapshot.resolution_m == 0.2
    assert snapshot.revision == 17
    assert snapshot.epoch == 6
    assert snapshot.stamp == 456.25
    assert snapshot.robot_xy == (1.0, -1.0)
    assert snapshot.robot_yaw == 0.4
    assert snapshot.bounds() == (-7.0, -12.0, 13.0, 8.0)
    assert source["source_size"] == 200
    assert source["processing_size"] == 100
    assert source["revision"] == 17
    assert source["map_epoch"] == 6


def test_shadow_record_declares_no_control_impact_and_is_strict_json():
    record = build_shadow_record(
        observed_at=12.0,
        update_duration_ms=84.0,
        source={"revision": 3},
        topology_payload={"nodes": []},
        summary={"rooms": []},
        exploration_plan={"status": "no_current_region"},
        exploration_verification={"valid": False},
        target_label="饮水机",
        diagnostics={"semantic_objects_received": 2},
    )
    assert record["mode"] == "shadow_observation"
    assert record["control_impact"] == "none"
    assert record["motion_commands_published"] is False
    assert record["target_plan"] is None
    serialized = json.dumps(
        record,
        ensure_ascii=False,
        allow_nan=False,
    )
    assert "target_plan" in serialized


def test_bounded_recorder_writes_latest_and_rotates(tmp_path):
    history = tmp_path / "topology.jsonl"
    latest = tmp_path / "latest.json"
    recorder = BoundedJsonlRecorder(
        str(history),
        latest_path=str(latest),
        max_bytes=1024,
    )
    for index in range(4):
        recorder.write(
            {
                "index": index,
                "payload": "x" * 350,
            }
        )
    assert history.exists()
    assert (tmp_path / "topology.jsonl.1").exists()
    assert json.loads(latest.read_text(encoding="utf-8"))["index"] == 3
    lines = history.read_text(encoding="utf-8").splitlines()
    assert lines
    assert all(isinstance(json.loads(line), dict) for line in lines)


def test_semantic_object_signature_is_bounded_and_order_independent():
    objects = [
        {"label": "chair", "confidence": 0.8, "world_x": 1.0, "world_y": 2.0},
        {"label": "饮水机", "confidence": 0.9, "world_x": 3.0, "world_y": 4.0},
    ]
    first = semantic_object_signature(objects)
    second = semantic_object_signature(list(reversed(objects)))
    assert first == second
    assert len(semantic_object_signature(objects * 20)) <= 16


def test_runtime_stability_tracks_retention_and_verified_fallback():
    metrics = ShadowStabilityMetrics()
    first = metrics.update(
        active_node_ids=["room-1", "portal-1"],
        active_edge_count=1,
        topology_route_available=True,
        topology_route_verified=True,
        fallback_requested=False,
        fallback_verified=False,
    )
    assert first["node_id_retention"] is None

    second = metrics.update(
        active_node_ids=["room-1", "portal-1", "corridor-1"],
        active_edge_count=2,
        topology_route_available=False,
        topology_route_verified=False,
        fallback_requested=True,
        fallback_verified=True,
    )

    assert second["observations"] == 2
    assert second["topology_route_verified_ratio"] == pytest.approx(0.5)
    assert second["fallback_verified_ratio"] == pytest.approx(1.0)
    assert second["node_id_retention"]["mean"] == pytest.approx(2.0 / 3.0)
    assert second["active_nodes"] == {"min": 2, "max": 3}
