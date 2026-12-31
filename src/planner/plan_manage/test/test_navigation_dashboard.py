import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TOOLS = Path(__file__).resolve().parents[4] / "tools"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

from navigation_dashboard_state import (
    DashboardState,
    IMAGE_KEYS,
    MAP_META_KEYS,
    build_bev_waypoint_route,
    decision_message,
    extract_map_projection,
    image_content_type,
    json_safe,
    normalized_map_to_world,
    normalize_severity,
    normalize_topology_summary,
    parse_json_object,
    quaternion_to_yaw,
    world_to_normalized_map,
)
from navigation_dashboard import (
    ActionError,
    ImageEncoder,
    NavigationDashboardNode,
    STATIC_ASSETS,
    request_is_same_origin,
)
from vlm_pixel_shadow import VlmPixelShadow


def test_json_helpers_reject_non_objects_and_bound_unsafe_values():
    assert parse_json_object('{"ok":true}') == {"ok": True}
    assert parse_json_object("[]") == {}
    assert parse_json_object("not-json") == {}

    circular = {}
    circular["self"] = circular
    safe = json_safe(
        {
            "number": float("nan"),
            "bytes": b"abc",
            "circular": circular,
        }
    )
    assert safe["number"] is None
    assert safe["bytes"] == "<bytes:3>"
    serialized = json.dumps(safe, allow_nan=False)
    assert "<max-depth>" in serialized


def test_dashboard_exposes_only_the_geometric_global_map():
    assert "geometric_map" in IMAGE_KEYS
    assert "topology_overlay" in IMAGE_KEYS
    assert "semantic_geometric_map" not in IMAGE_KEYS
    assert MAP_META_KEYS == ("geometric",)


def test_image_state_tracks_freshness_and_magic_mime_type():
    state = DashboardState(
        stale_after_s=2.0,
        map_stale_after_s=30.0,
    )
    jpeg = b"\xff\xd8\xff\xe0" + b"0" * 16
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 16

    assert image_content_type(jpeg) == "image/jpeg"
    assert image_content_type(png) == "image/png"
    assert image_content_type(b"unknown", "image/webp") == "image/webp"

    state.set_image(
        "front_raw",
        jpeg,
        content_type="image/jpeg",
        topic="/front/compressed",
        source_stamp=123.0,
        width=640,
        height=360,
        encoding="jpeg",
    )
    metadata = state.image_metadata(now=state.get_image("front_raw")["received_at"] + 1.0)
    assert metadata["front_raw"]["available"] is True
    assert metadata["front_raw"]["fresh"] is True
    assert metadata["front_raw"]["age_s"] == pytest.approx(1.0, abs=0.02)
    assert metadata["panorama_raw"]["available"] is False

    stale = state.image_metadata(now=state.get_image("front_raw")["received_at"] + 3.0)
    assert stale["front_raw"]["fresh"] is False

    state.set_image(
        "geometric_map",
        jpeg,
        content_type="image/jpeg",
        topic="/bev_map/hsgm_geometry_image",
    )
    static_map = state.image_metadata(
        now=state.get_image("geometric_map")["received_at"] + 10.0
    )
    assert static_map["geometric_map"]["fresh"] is True
    assert static_map["geometric_map"]["stale_after_s"] == 30.0


def test_dashboard_image_encoder_round_robins_pending_topics():
    encoder = ImageEncoder(
        state=SimpleNamespace(),
        logger=SimpleNamespace(warning=lambda *_args: None),
    )
    expected_order = (
        "front_overlay",
        "panorama_overlay",
        "geometric_map",
        "topology_overlay",
        "front_overlay",
        "panorama_overlay",
    )
    assert encoder.max_fps == pytest.approx(15.0)
    assert encoder._scan_order == expected_order
    encoder._frames = {
        key: {"version": 1}
        for key in set(expected_order)
    }
    encoder._encoded_versions = {}

    selected = []
    for _ in range(10):
        key, frame = encoder._select_pending_locked()
        assert frame["version"] >= 1
        encoder._encoded_versions[key] = frame["version"]
        encoder._frames[key]["version"] += 1
        selected.append(key)

    assert selected == list(expected_order) + list(expected_order[:4])


def test_dashboard_compacts_read_only_semantic_topology_summary():
    payload = {
        "mode": "shadow_observation",
        "control_impact": "none",
        "motion_commands_published": False,
        "source": {
            "revision": 814,
            "map_epoch": 1,
            "processing_size": 256,
            "processing_resolution_m": 0.0586,
        },
        "summary": {
            "current_region_id": "corridor-4",
            "rooms": [
                {
                    "id": "room-1",
                    "label": "office",
                    "state": "partial",
                    "objects": ["饮水机"],
                }
            ],
            "corridors": [
                {
                    "id": "corridor-4",
                    "label": "corridor",
                    "state": "partial",
                    "length_m": 3.1,
                }
            ],
            "portals": [
                {
                    "id": "portal-1",
                    "state": "open",
                    "width_m": 0.9,
                }
            ],
            "objects": [
                {
                    "id": "object-1",
                    "label": "饮水机",
                    "confidence": 0.92,
                    "room_id": "room-1",
                }
            ],
        },
        "exploration_plan": {
            "status": "exploration_proposal",
            "current_region_id": "corridor-4",
            "goal_region_id": "corridor-2",
            "route_node_ids": ["corridor-4", "junction-1", "corridor-2"],
            "route": [
                {
                    "node_id": "corridor-4",
                    "kind": "corridor",
                    "label": "corridor",
                },
                {
                    "node_id": "junction-1",
                    "kind": "junction",
                    "label": "junction",
                },
            ],
            "reason": "touches unknown space",
            "fallback": "safe_frontier",
        },
        "exploration_verification": {
            "valid": True,
            "reason": "current_bev_astar_verified",
            "total_length_m": 2.3,
            "segments": [{"valid": True}],
            "waypoints_world_xy": [[0.0, 0.0], [1.0, 0.0]],
        },
        "fallback_plan": {
            "status": "verified_frontier_available",
            "source": "geometric_global_bev_frontiers",
            "reason": "current_bev_astar_verified_fallback",
            "candidates": [
                {
                    "id": "F2",
                    "world_x": 1.2,
                    "world_y": 0.4,
                    "clearance_m": 0.5,
                    "path_length_m": 1.6,
                    "verified": True,
                }
            ],
            "selected": {
                "id": "F2",
                "world_x": 1.2,
                "world_y": 0.4,
                "path_length_m": 1.6,
                "verified": True,
            },
        },
    }
    normalized = normalize_topology_summary(payload, received_at=100.0)
    assert normalized["available"] is True
    assert normalized["control_impact"] == "none"
    assert normalized["motion_commands_published"] is False
    assert normalized["summary"]["counts"] == {
        "rooms": 1,
        "corridors": 1,
        "portals": 1,
        "objects": 1,
    }
    assert normalized["exploration_plan"]["route"][1]["kind"] == "junction"
    assert normalized["exploration_verification"]["valid"] is True
    assert normalized["fallback_plan"]["selected"]["id"] == "F2"
    assert normalized["fallback_plan"]["verified_count"] == 1

    state = DashboardState()
    state.ingest_topology_summary(payload, received_at=100.0)
    topology = state.topology_snapshot(now=103.0)
    assert topology["available"] is True
    assert topology["fresh"] is True
    assert topology["age_s"] == pytest.approx(3.0)
    assert topology["summary"]["current_region_id"] == "corridor-4"
    assert state.snapshot()["topology"]["available"] is True


def test_reasoning_is_normalized_with_raw_decision_and_reasoning():
    state = DashboardState()
    added = state.ingest_reasoning(
        {
            "unix_time": 100.0,
            "auto_cycle": 3,
            "attempt": 1,
            "reasoning": "前方道路被遮挡",
            "final_content": '{"route_source":"geometric"}',
            "decision": {
                "route_source": "geometric",
                "geometric_x": 0.55,
                "geometric_y": 0.51,
                "walkable": True,
            },
            "elapsed_ms": 521.0,
        }
    )
    assert added["kind"] == "reasoning"
    assert added["cycle"] == 3
    assert added["reasoning"] == "前方道路被遮挡"
    assert added["decision"]["route_source"] == "geometric"
    assert "geometric" in added["message"]

    duplicate = state.ingest_reasoning(
        {
            "unix_time": 100.0,
            "auto_cycle": 3,
            "attempt": 1,
            "reasoning": "前方道路被遮挡",
            "final_content": '{"route_source":"geometric"}',
            "decision": {
                "route_source": "geometric",
                "geometric_x": 0.55,
                "geometric_y": 0.51,
                "walkable": True,
            },
            "elapsed_ms": 521.0,
        }
    )
    assert duplicate is None


def test_result_classifies_request_error_and_updates_status_header():
    state = DashboardState()
    payload = {
        "ok": False,
        "error": "connection refused",
        "error_type": "vlm_request_error",
        "error_phase": "vlm_request",
        "unix_time": 222.0,
    }
    event = state.ingest_result(payload)
    assert event["severity"] == "error"
    assert event["accepted"] is False
    assert event["error_code"] == "vlm_request_error"
    assert state.navigation_snapshot()["latest_result"]["error"] == (
        "connection refused"
    )
    assert state.ingest_result(payload) is None


def test_auto_status_records_transitions_but_not_repeated_polls():
    state = DashboardState()
    active = {
        "auto_active": True,
        "auto_phase": "waiting_still",
        "auto_cycle": 0,
        "auto_action": "none",
        "auto_message": "等待停稳",
        "motion_state": "moving",
        "navigation_instruction": "找到饮水机",
    }
    first = state.ingest_auto_status(active)
    assert first["phase"] == "waiting_still"
    assert state.ingest_auto_status(dict(active)) is None

    selecting = dict(active)
    selecting.update(
        {
            "auto_phase": "selecting",
            "auto_cycle": 1,
            "auto_message": "第 1 轮：规划下一步",
            "motion_state": "stationary",
        }
    )
    second = state.ingest_auto_status(selecting)
    assert second["phase"] == "selecting"
    snapshot = state.navigation_snapshot()
    assert snapshot["health"] == "running"
    assert snapshot["instruction"] == "找到饮水机"
    assert snapshot["cycle"] == 1


def test_event_history_is_bounded_and_supports_incremental_reads():
    state = DashboardState(event_limit=20)
    for index in range(25):
        state.ingest_decision_event(
            {
                "event_id": "event-%d" % index,
                "timestamp": float(index),
                "phase": "decision_result",
                "message": "result %d" % index,
            }
        )

    snapshot = state.snapshot(after_seq=0, limit=50)
    assert len(snapshot["events"]) == 20
    assert snapshot["events"][0]["seq"] == 6
    assert snapshot["events"][-1]["seq"] == 25
    assert snapshot["next_seq"] == 25
    assert snapshot["event_sequence"] == 25

    incremental = state.snapshot(after_seq=23, limit=50)
    assert [item["seq"] for item in incremental["events"]] == [24, 25]
    assert incremental["next_seq"] == 25

    no_new = state.snapshot(after_seq=25, limit=50)
    assert no_new["events"] == []
    assert no_new["next_seq"] == 25


def test_decision_event_preserves_validation_reason_and_generation():
    state = DashboardState()
    event = state.ingest_decision_event(
        {
            "event_id": "x-1",
            "timestamp": 333.0,
            "phase": "selection_rejected",
            "accepted": False,
            "status": "requesting_correction",
            "error_code": "selection_validation_failed",
            "message": "目标落在障碍物上",
            "decision": {"action": "none", "walkable": True},
            "details": {"retry_reason": "目标落在障碍物上"},
        }
    )
    assert event["severity"] == "warning"
    assert event["accepted"] is False
    assert event["details"]["retry_reason"] == "目标落在障碍物上"
    assert state.ingest_decision_event(
        {"event_id": "x-1", "phase": "selection_rejected"}
    ) is None


def test_vlm_decision_event_helper_publishes_stable_schema():
    published = []
    node = object.__new__(VlmPixelShadow)
    node.decision_events_pub = SimpleNamespace(
        publish=lambda message: published.append(message.data)
    )
    node.navigation_instruction = "找到饮水机"
    node.auto_cycle = 7
    node.subtask_index = 0
    node.instruction_tasks = [{"task": "寻找目标"}]
    node.task_generation = 4
    node.selection_mode = "agent"

    payload = node.publish_decision_event(
        "selection_rejected",
        message="距离过近",
        accepted=False,
        status="requesting_correction",
        error_code="selection_validation_failed",
        decision={"walkable": True, "action": "none"},
        details={"distance_m": 0.4},
    )
    wire = json.loads(published[-1])
    assert wire == payload
    assert wire["schema_version"] == 1
    assert wire["cycle"] == 7
    assert wire["generation"] == 4
    assert wire["subtask"] == "寻找目标"
    assert wire["instruction"] == "找到饮水机"
    assert wire["accepted"] is False
    assert wire["severity"] == "warning"


def test_dashboard_assets_are_present_and_do_not_require_remote_assets():
    dashboard_dir = TOOLS / "dashboard"
    index = (dashboard_dir / "index.html").read_text(
        encoding="utf-8"
    )
    script = (dashboard_dir / "app.js").read_text(
        encoding="utf-8"
    )
    emblem = dashboard_dir / "assets" / "bjtu-emblem.png"
    assert "前置相机" in index
    assert "全景相机" in index
    assert "几何地图" in index
    assert "几何-语义地图" not in index
    assert "Workflow" in index
    assert "决策输入" in index
    assert "决策输出" in index
    assert '<img src="/assets/bjtu-emblem.png" alt="北京交通大学校徽">' in index
    assert emblem.is_file()
    assert emblem.stat().st_size > 0
    assert STATIC_ASSETS["/assets/bjtu-emblem.png"] == (
        "assets/bjtu-emblem.png",
        "image/png",
    )
    assert "http://" not in index
    assert "https://" not in script


def test_decision_messages_cover_common_actions():
    assert "转向" in decision_message({"action": "rotate", "rotate_deg": 30})
    assert "后退" in decision_message({"action": "backup"})
    assert "任务完成" in decision_message({"mission_complete": True})
    assert normalize_severity(None, payload={"ok": False}) == "warning"


def test_map_projection_round_trips_world_and_click_coordinates():
    projection = extract_map_projection(
        {
            "size": 768,
            "map_rect": [84, 40, 600, 600],
            "center_x": 5.0,
            "center_y": -2.0,
            "view_range_m": 20.0,
            "robot_x": 5.2,
            "robot_y": -1.7,
            "robot_yaw": 0.4,
        },
        received_at=10.0,
    )
    assert projection is not None
    assert projection["map_rect"] == [84, 40, 600, 600]

    world = normalized_map_to_world(projection, 0.75, 0.25)
    assert world == pytest.approx({"x": 10.0, "y": 3.0})
    normalized = world_to_normalized_map(projection, 10.0, 3.0)
    assert normalized == pytest.approx({"norm_x": 0.75, "norm_y": 0.25})

    assert normalized_map_to_world(projection, -0.01, 0.5) is None
    assert world_to_normalized_map(projection, 20.0, 0.0) is None
    assert extract_map_projection({"size": 768, "map_rect": [0, 0, 10]}) is None
    assert (
        extract_map_projection(
            {
                "size": 768,
                "map_rect": [0, 0, 768, 768],
                "center_x": 0.0,
                "center_y": 0.0,
                "view_range_m": 0.0,
            }
        )
        is None
    )


def test_dashboard_uses_current_map_metadata_for_world_conversion():
    state = DashboardState()
    assert state.world_from_normalized_map("geometric", 0.5, 0.5) is None
    assert state.ingest_map_meta(
        "geometric",
        {
            "size": 100,
            "map_rect": [10, 10, 80, 80],
            "center_x": 1.0,
            "center_y": 2.0,
            "view_range_m": 10.0,
        },
    )
    resolved = state.world_from_normalized_map("geometric", 0.5, 0.5)
    assert resolved["x"] == pytest.approx(1.0)
    assert resolved["y"] == pytest.approx(2.0)
    assert resolved["map"] == "geometric"
    assert state.world_from_normalized_map("geometric", 1.2, 0.5) is None


def test_bev_plan_status_is_bound_to_the_selected_target():
    state = DashboardState()
    assert (
        state.ingest_bev_plan_status(
            {"ok": True, "goal_x": 1.0, "goal_y": 2.0}
        )
        is None
    )
    assert state.interaction_snapshot()["bev"]["plan_status"] == {}

    target = state.select_bev_target("geometric", 3.0, -1.0)
    assert target["world_x"] == pytest.approx(3.0)
    assert state.mark_bev_planning() is True
    state.ingest_bev_plan_status({"ok": True, "goal_x": 2.0, "goal_y": -1.0})
    snapshot = state.interaction_snapshot()
    assert snapshot["bev"]["stage"] == "planning"
    assert snapshot["bev"]["plan_status"] == {}

    state.ingest_bev_plan_status(
        {
            "ok": True,
            "goal_x": 3.0,
            "goal_y": -1.0,
            "points": 12,
            "length_m": 4.2,
            "waypoints": 4,
        }
    )
    state.ingest_bev_path("path", [[0.0, 0.0], [1.5, 0.0], [3.0, -1.0]])
    state.ingest_bev_path("waypoints", [[1.5, 0.0], [3.0, -1.0]])
    snapshot = state.interaction_snapshot()
    assert snapshot["bev"]["stage"] == "planned"
    assert snapshot["bev"]["plan_status"]["length_m"] == pytest.approx(4.2)
    assert snapshot["bev"]["path_world_xy"][-1] == [3.0, -1.0]
    assert snapshot["bev"]["waypoints_world_xy"][-1] == [3.0, -1.0]

    state.clear_bev_target()
    state.ingest_bev_plan_status({"ok": True, "goal_x": 3.0, "goal_y": -1.0})
    snapshot = state.interaction_snapshot()
    assert snapshot["bev"]["stage"] == "idle"
    assert snapshot["bev"]["plan_status"] == {}


def test_bev_waypoint_route_uses_spacing_and_always_includes_goal():
    route = build_bev_waypoint_route(
        path_points=[[0.0, 0.0], [0.1, 0.0], [0.5, 0.0], [1.0, 0.0]],
        waypoint_points=[
            [0.1, 0.0],
            [0.5, 0.0],
            [0.52, 0.0],
            [1.0, 0.0],
        ],
        robot_xy=(0.0, 0.0),
        goal_xy=(1.2, 0.0),
    )
    assert route == [(0.5, 0.0), (1.2, 0.0)]
    assert build_bev_waypoint_route([], [], (0.0, 0.0), (1.0, 1.0)) == [
        (1.0, 1.0)
    ]


def test_bev_waypoint_route_preserves_corners_but_merges_straight_points():
    route = build_bev_waypoint_route(
        path_points=[],
        waypoint_points=[
            [0.5, 0.0],
            [1.0, 0.0],
            [1.0, 0.5],
            [1.0, 1.0],
            [1.0, 1.5],
            [1.0, 2.0],
        ],
        robot_xy=(0.0, 0.0),
        goal_xy=(1.0, 2.0),
    )
    assert route == [
        (0.5, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (1.0, 2.0),
    ]


def test_bev_navigation_advances_waypoints_then_completes():
    state = DashboardState()
    started_at = time.monotonic()
    started = state.start_bev_navigation(
        [[0.0, 0.0], [1.0, 0.0]],
        (1.0, 0.0),
        now=started_at,
    )
    assert started["first_waypoint"] == [0.0, 0.0]
    assert state.advance_bev_navigation(0.0, 0.0, now=started_at + 0.2) == {}
    advanced = state.advance_bev_navigation(0.0, 0.0, now=started_at + 1.0)
    assert advanced["next_xy"] == [1.0, 0.0]

    state.advance_bev_navigation(1.0, 0.0, now=started_at + 1.0)
    assert state.advance_bev_navigation(
        1.0, 0.0, now=started_at + 1.8
    ) == {
        "waypoints_completed": True
    }
    completed = state.advance_bev_navigation(1.0, 0.0, now=started_at + 2.3)
    assert completed["completed"] is True
    snapshot = state.interaction_snapshot()["bev"]
    assert snapshot["stage"] == "completed"
    assert snapshot["navigation"]["active"] is False


def test_bev_navigation_waits_until_robot_is_settled_before_next_waypoint():
    state = DashboardState()
    started_at = time.monotonic()
    state.start_bev_navigation(
        [[0.0, 0.0], [1.0, 0.0]],
        (1.0, 0.0),
        now=started_at,
    )

    assert state.advance_bev_navigation(
        0.0,
        0.0,
        now=started_at + 0.2,
        linear_speed=0.25,
        yaw_rate=0.0,
    ) == {}
    assert state.advance_bev_navigation(
        0.0,
        0.0,
        now=started_at + 1.4,
        linear_speed=0.0,
        yaw_rate=0.30,
    ) == {}
    assert state.advance_bev_navigation(
        0.0,
        0.0,
        now=started_at + 1.6,
        linear_speed=0.02,
        yaw_rate=0.01,
    ) == {}

    advanced = state.advance_bev_navigation(
        0.0,
        0.0,
        now=started_at + 2.4,
        linear_speed=0.02,
        yaw_rate=0.01,
    )
    assert advanced["next_xy"] == [1.0, 0.0]


def test_battery_odometry_and_approval_freshness_reach_interaction_snapshot():
    state = DashboardState()
    state.ingest_battery(73.2, received_at=100.0)
    state.ingest_odometry(
        x=1.0,
        y=2.0,
        yaw=0.5,
        linear_speed=0.2,
        yaw_rate=0.0,
        received_at=100.0,
    )
    state.update_latest_status(
        {
            "approval_required": True,
            "action": "rotate",
            "message": "等待批准旋转",
        }
    )

    fresh = state.interaction_snapshot(now=100.5)
    assert fresh["battery"]["available"] is True
    assert fresh["battery"]["percent"] == pytest.approx(73.2)
    assert fresh["odometry"]["fresh"] is True
    assert fresh["odometry"]["motion_state"] == "moving"
    assert fresh["controls"]["can_approve"] is True
    assert fresh["controls"]["approve_action"] == "rotate"

    stale = state.interaction_snapshot(now=105.1)
    assert stale["battery"]["available"] is False
    assert stale["odometry"]["fresh"] is False
    assert stale["odometry"]["motion_state"] == "unknown"


def test_dashboard_page_focuses_on_autonomy_flow_and_observability():
    dashboard_dir = TOOLS / "dashboard"
    index = (dashboard_dir / "index.html").read_text(encoding="utf-8")
    script = (dashboard_dir / "app.js").read_text(encoding="utf-8")
    style = (dashboard_dir / "style.css").read_text(encoding="utf-8")

    required_elements = {
        "navigation-form",
        "instruction-input",
        "start-navigation",
        "end-task",
        "mission-steps",
        "decision-empty",
        "decision-content",
        "decision-input-instruction",
        "decision-input-context",
        "decision-input-sources",
        "decision-judgment",
        "decision-choice-type",
        "decision-choice-point",
        "decision-reason",
        "decision-output",
        "front-image",
        "panorama-image",
        "geometric-image",
        "geometric-overlay",
        "topology-image",
        "topology-placeholder",
        "topology-metrics",
        "topology-counts",
        "topology-route",
        "battery-pill",
        "battery-fill",
        "battery-value",
    }
    for element_id in required_elements:
        assert f'id="{element_id}"' in index

    assert index.count("<svg ") == 1
    assert "<title>具身导航系统</title>" in index
    assert "SCAN · 自主导航" not in index
    assert "北京交通大学" in index
    assert '<meta name="theme-color" content="#005bac">' in index
    assert "任务状态" in index
    assert index.count("data-step=") == 7
    assert "自主导航 Workflow" in index
    assert "决策输入" in index
    assert "决策输出" in index
    assert "实时观测" in index
    assert "mission_start" in script
    assert "task_cancel" in script
    assert "/api/action" in script
    assert "const POLL_MS = 150" in script
    assert "activeImageLayer" in script
    assert "frame-buffer" in script
    assert "renderBattery(snapshot)" in script
    assert "interaction.battery" in script
    assert '.visual-grid [data-tile="panorama"]' in style
    assert '.visual-grid [data-tile="front"]' in style
    assert '.visual-grid [data-tile="geometric"]' in style
    assert '.visual-grid [data-tile="topology"]' in style
    assert "--bjtu-blue: #005bac;" in style
    assert "--bjtu-gold: #eea200;" in style
    assert ".battery-pill" in style
    assert ".workflow-label" in style
    for removed_element in (
        "instruction-value",
        "message-value",
        "cycle-value",
        "mission-phase-pill",
        "mission-stage-title",
        "mission-stage-detail",
        "mission-next",
        "motion-pill",
        "pose-value",
        "subtask-list",
        "timeline",
        "task-status-value",
        "phase-value",
        "semantic-image",
        "semantic-overlay",
        "decision-reasoning",
        "decision-facts",
    ):
        assert f'id="{removed_element}"' not in index
    assert 'data-tile="semantic"' not in index
    assert "semantic-image" not in script
    assert "semantic-overlay" not in script
    for removed_control in (
        "vlm-approve",
        "backup-button",
        "rotate-left",
        "rotate-right",
        "bev-plan",
        "bev-execute",
        "bev-clear",
        "split-waypoints",
        "direct-goal-send",
        "map-tool-group",
    ):
        assert f'id="{removed_control}"' not in index
    for removed_action in (
        "vlm_approve",
        "rotate_left_30",
        "rotate_right_30",
        "bev_select",
        "bev_plan",
        "bev_execute",
        "bev_clear",
        "set_goal_2d",
        "publish_point",
    ):
        assert removed_action not in script
    assert "data-tool=" not in index
    assert "interactive-map" not in index
    assert "overlay-path" in style
    assert "overlay-robot-body" in style
    assert ".viewport img.active-frame" in style
    assert "https://" not in script


def test_dashboard_keeps_last_vlm_decision_and_summarizes_selection():
    script = (
        TOOLS / "dashboard" / "app.js"
    ).read_text(encoding="utf-8")
    script = script.rsplit(
        'document.addEventListener("DOMContentLoaded"',
        1,
    )[0]
    probe = r"""
const events = [
  {
    seq: 1,
    kind: "decision",
    phase: "decision_result",
    cycle: 1,
    decision: {
      action: "none",
      route_source: "frontier",
      candidate_id: "F6",
      geometric_x: 0.671,
      geometric_y: 0.424,
      target_xyz: [6.122, 3.219, -0.363],
      reason: "未见目标，选 F6 探索未知区域",
    },
  },
  {
    seq: 2,
    kind: "result",
    phase: "query_result",
    decision: { task_cancelled: true },
    message: "用户结束当前任务",
  },
];
const chosen = currentOutputEvent(events);
const frontier = chosen.decision;
console.log(JSON.stringify({
  seq: chosen.seq,
  judgment: decisionJudgment(chosen, frontier),
  type: decisionChoiceType(frontier),
  point: decisionChoicePoint(frontier),
  reason: decisionReason(chosen, frontier),
  geometricType: decisionChoiceType({ route_source: "geometric" }),
  candidateType: decisionChoiceType({ route_source: "panorama" }),
}));
"""
    completed = subprocess.run(
        ["node", "-e", script + probe],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout.strip())
    assert result["seq"] == 1
    assert result["judgment"] == (
        "当前区域未发现目标，继续探索未知区域"
    )
    assert result["type"] == "前沿点"
    assert result["point"].startswith("F6 · 几何图")
    assert "世界 [6.12, 3.22] m" in result["point"]
    assert result["reason"] == "未见目标，选 F6 探索未知区域"
    assert result["geometricType"] == "几何点"
    assert result["candidateType"] == "候选点"


def test_dashboard_command_boundary_rejects_unlisted_or_incomplete_actions():
    node = object.__new__(NavigationDashboardNode)
    with pytest.raises(ActionError) as unknown:
        node.execute_command({"action": "cmd_vel"})
    assert unknown.value.code == "unsupported_action"

    for removed_action in ("publish_point", "set_goal_2d"):
        with pytest.raises(ActionError) as removed_tool:
            node.execute_command({"action": removed_action})
        assert removed_tool.value.code == "unsupported_action"

    with pytest.raises(ActionError) as empty_instruction:
        node.execute_command({"action": "mission_start", "instruction": "  "})
    assert empty_instruction.value.code == "empty_instruction"

    node.state = DashboardState()
    with pytest.raises(ActionError) as not_ready:
        node.execute_command({"action": "bev_execute"})
    assert not_ready.value.code == "bev_plan_not_ready"

    with pytest.raises(ActionError) as bad_map:
        node.execute_command(
            {
                "action": "bev_select",
                "map": "front_camera",
                "norm_x": 0.5,
                "norm_y": 0.5,
            }
        )
    assert bad_map.value.code == "invalid_map"


def test_dashboard_mutations_reject_cross_origin_browser_requests():
    assert request_is_same_origin({}) is True
    assert request_is_same_origin(
        {
            "Host": "127.0.0.1:8080",
            "Origin": "http://127.0.0.1:8080",
        }
    ) is True
    assert request_is_same_origin(
        {
            "Host": "localhost:8080",
            "Origin": "http://localhost:8080",
        }
    ) is True
    assert request_is_same_origin(
        {
            "Host": "127.0.0.1:8080",
            "Origin": "https://example.invalid",
        }
    ) is False
    assert request_is_same_origin(
        {
            "Host": "127.0.0.1:8080",
            "Origin": "null",
        }
    ) is False


def test_quaternion_to_yaw_handles_planar_rotation_and_invalid_input():
    assert quaternion_to_yaw(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.0)
    assert quaternion_to_yaw(
        0.0,
        0.0,
        0.7071067811865476,
        0.7071067811865476,
    ) == pytest.approx(1.5707963, abs=1e-5)
    assert quaternion_to_yaw(0.0, 0.0, float("nan"), 1.0) is None
