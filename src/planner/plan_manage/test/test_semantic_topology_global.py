from pathlib import Path
import sys

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from semantic_topology.global_bev import (
    GlobalBEVConfig,
    SessionGlobalBEV,
    centered_bev_window,
    viewport_observation_state,
)
from semantic_topology.fallback import build_verified_frontier_fallback
from semantic_topology.extractor import TopologyConfig
from semantic_topology.memory import (
    MemoryConfig,
    SemanticTopologyMemory,
)
from semantic_topology.planner import TopologyPlanner
from semantic_topology.schema import BEVSnapshot, NodeKind


def observation(
    center_x,
    revision,
    *,
    walkable_slice=None,
    blocked_slice=None,
    epoch=0,
):
    size = 60
    walkable = np.zeros((size, size), dtype=bool)
    blocked = np.zeros((size, size), dtype=bool)
    if walkable_slice is not None:
        walkable[walkable_slice] = True
    if blocked_slice is not None:
        blocked[blocked_slice] = True
    unknown = ~(walkable | blocked)
    return BEVSnapshot.from_centered_masks(
        walkable,
        blocked,
        unknown,
        resolution_m=0.1,
        center_x=center_x,
        center_y=0.0,
        revision=revision,
        epoch=epoch,
        stamp=10.0 + revision,
        robot_xy=(center_x, 0.0),
        robot_yaw=0.0,
    )


def state_at(snapshot, world_x, world_y):
    pixel = snapshot.world_to_pixel(world_x, world_y)
    assert pixel is not None
    x, y = pixel
    if snapshot.walkable[y, x]:
        return "walkable"
    if snapshot.blocked[y, x]:
        return "blocked"
    return "unknown"


def test_session_bev_retains_geometry_outside_the_current_viewport():
    memory = SessionGlobalBEV(
        GlobalBEVConfig(
            resolution_m=0.08,
            confirmation_updates=2,
            max_dimension=300,
        )
    )
    left = observation(
        -10.0,
        revision=1,
        walkable_slice=(slice(25, 35), slice(20, 40)),
    )
    right = observation(
        10.0,
        revision=3,
        walkable_slice=(slice(25, 35), slice(20, 40)),
    )

    memory.update(left)
    memory.update(
        observation(
            -10.0,
            revision=2,
            walkable_slice=(slice(25, 35), slice(20, 40)),
        )
    )
    memory.update(right)
    merged = memory.update(
        observation(
            10.0,
            revision=4,
            walkable_slice=(slice(25, 35), slice(20, 40)),
        )
    )

    assert state_at(merged, -10.0, 0.0) == "walkable"
    assert state_at(merged, 10.0, 0.0) == "walkable"
    assert merged.width * merged.resolution_m > 20.0

    # Moving back to the first viewport cannot erase the second area.
    returned = memory.update(
        observation(
            -10.0,
            revision=5,
            walkable_slice=(slice(25, 35), slice(20, 40)),
        )
    )
    assert state_at(returned, 10.0, 0.0) == "walkable"
    diagnostics = memory.diagnostics()
    assert diagnostics["merged_revisions"] == 5
    assert diagnostics["mode"] == "session_global_bev"
    assert diagnostics["memory_bytes"] > 0


def test_unknown_does_not_erase_history_and_changes_need_confirmation():
    memory = SessionGlobalBEV(
        GlobalBEVConfig(
            resolution_m=0.08,
            confirmation_updates=2,
            max_dimension=300,
        )
    )
    free = observation(
        -10.0,
        revision=1,
        walkable_slice=(slice(20, 40), slice(20, 40)),
    )
    memory.update(free)
    memory.update(
        observation(
            -10.0,
            revision=2,
            walkable_slice=(slice(20, 40), slice(20, 40)),
        )
    )

    unknown_only = observation(
        -10.0,
        revision=3,
    )
    preserved = memory.update(unknown_only)
    assert state_at(preserved, -10.0, 0.0) == "walkable"

    blocked = observation(
        -10.0,
        revision=4,
        blocked_slice=(slice(20, 40), slice(20, 40)),
    )
    first_blocked = memory.update(blocked)
    assert state_at(first_blocked, -10.0, 0.0) == "walkable"
    second_blocked = memory.update(
        observation(
            -10.0,
            revision=5,
            blocked_slice=(slice(20, 40), slice(20, 40)),
        )
    )
    assert state_at(second_blocked, -10.0, 0.0) == "walkable"
    third_blocked = memory.update(
        observation(
            -10.0,
            revision=6,
            blocked_slice=(slice(20, 40), slice(20, 40)),
        )
    )
    assert state_at(third_blocked, -10.0, 0.0) == "blocked"

    memory.update(
        observation(
            -10.0,
            revision=7,
            walkable_slice=(slice(20, 40), slice(20, 40)),
        )
    )
    memory.update(
        observation(
            -10.0,
            revision=8,
            walkable_slice=(slice(20, 40), slice(20, 40)),
        )
    )
    recovered = memory.update(
        observation(
            -10.0,
            revision=9,
            walkable_slice=(slice(20, 40), slice(20, 40)),
        )
    )
    assert state_at(recovered, -10.0, 0.0) == "walkable"
    diagnostics = memory.diagnostics()
    assert diagnostics["blocked_reversals"] > 0
    assert diagnostics["walkable_reversals"] > 0


def test_map_correction_moves_canvas_and_robot_pose_together():
    memory = SessionGlobalBEV(
        GlobalBEVConfig(
            resolution_m=0.1,
            confirmation_updates=2,
            reversal_confirmations=3,
            max_dimension=300,
        )
    )
    walkable = np.zeros((80, 80), dtype=bool)
    walkable[36:44, 56:64] = True
    blocked = np.zeros_like(walkable)
    unknown = ~walkable
    for revision in (1, 2):
        snapshot = BEVSnapshot.from_centered_masks(
            walkable,
            blocked,
            unknown,
            resolution_m=0.1,
            center_x=0.0,
            center_y=0.0,
            revision=revision,
            stamp=float(revision),
            robot_xy=(2.0, 0.0),
            robot_yaw=0.0,
        )
        corrected = memory.update(snapshot)
    assert state_at(corrected, 2.0, 0.0) == "walkable"

    memory.apply_map_correction(
        dx=1.5,
        dy=-0.5,
        dyaw_rad=np.pi / 2.0,
    )
    moved = memory.snapshot()

    assert moved.robot_xy == pytest.approx((1.5, 1.5))
    assert moved.robot_yaw == pytest.approx(np.pi / 2.0)
    assert state_at(moved, 1.5, 1.5) == "walkable"
    diagnostics = memory.diagnostics()
    assert diagnostics["map_corrections"] == 1
    assert diagnostics["last_correction"]["canvas_initialized"] is True
    assert diagnostics["last_correction"]["transformed_cells"] > 0


def test_epoch_change_starts_a_clean_session_canvas():
    memory = SessionGlobalBEV()
    memory.update(
        observation(
            0.0,
            revision=1,
            walkable_slice=(slice(20, 40), slice(20, 40)),
        )
    )
    memory.update(
        observation(
            0.0,
            revision=2,
            walkable_slice=(slice(20, 40), slice(20, 40)),
        )
    )
    reset = memory.update(
        observation(
            8.0,
            revision=3,
            walkable_slice=(slice(20, 40), slice(20, 40)),
            epoch=2,
        )
    )

    assert reset.epoch == 2
    assert state_at(reset, 8.0, 0.0) == "unknown"
    assert reset.world_to_pixel(0.0, 0.0) is None
    assert memory.diagnostics()["resets"] == 1


def test_centered_window_can_be_used_for_local_frontier_planning():
    memory = SessionGlobalBEV(
        GlobalBEVConfig(
            resolution_m=0.08,
            max_dimension=300,
        )
    )
    for revision in (1, 2):
        global_map = memory.update(
            observation(
                4.0,
                revision=revision,
                walkable_slice=(slice(25, 35), slice(10, 50)),
            )
        )
    window = centered_bev_window(
        global_map,
        (4.0, 0.0),
        view_range_m=10.0,
        size=100,
    )

    assert window.width == 100
    assert window.resolution_m == 0.1
    assert state_at(window, 4.0, 0.0) == "walkable"
    assert window.robot_xy == (4.0, 0.0)


def test_verified_frontier_fallback_is_actually_checked_by_bev_astar():
    size = 160
    walkable = np.zeros((size, size), dtype=bool)
    walkable[72:88, 30:130] = True
    unknown = ~walkable
    snapshot = BEVSnapshot.from_centered_masks(
        walkable,
        np.zeros_like(walkable),
        unknown,
        resolution_m=0.1,
        center_x=0.0,
        center_y=0.0,
        revision=9,
        stamp=19.0,
        robot_xy=(0.0, 0.0),
        robot_yaw=0.0,
    )

    fallback = build_verified_frontier_fallback(snapshot)

    assert fallback["status"] == "verified_frontier_available"
    assert fallback["control_impact"] == "none"
    assert fallback["verified_count"] >= 1
    assert fallback["selected"]["verified"] is True
    assert fallback["selected"]["id"].startswith("F")
    assert fallback["selected"]["path_length_m"] > 0.0


def test_viewport_observation_distinguishes_visible_unknown_and_out_of_view():
    size = 100
    walkable = np.zeros((size, size), dtype=bool)
    walkable[45:55, 45:55] = True
    blocked = np.zeros((size, size), dtype=bool)
    blocked[20:30, 20:30] = True
    snapshot = BEVSnapshot.from_centered_masks(
        walkable,
        blocked,
        ~(walkable | blocked),
        resolution_m=0.1,
        center_x=0.0,
        center_y=0.0,
    )

    assert viewport_observation_state(snapshot, (0.0, 0.0)) == (
        "in_view_walkable"
    )
    assert viewport_observation_state(snapshot, (-4.0, 0.0)) == (
        "in_view_unknown"
    )
    assert viewport_observation_state(snapshot, (10.0, 0.0)) == (
        "out_of_view"
    )
    assert viewport_observation_state(snapshot, ("bad", 0.0)) == (
        "invalid_world_point"
    )


def test_global_canvas_preserves_a_multi_room_route_across_moving_views():
    height, width = 100, 160
    walkable = np.zeros((height, width), dtype=bool)
    walkable[26:75, 10:59] = True
    walkable[44:56, 58:103] = True
    walkable[26:75, 102:151] = True
    full = BEVSnapshot.from_centered_masks(
        walkable,
        ~walkable,
        np.zeros_like(walkable),
        resolution_m=0.1,
        center_x=8.0,
        center_y=5.0,
        robot_xy=(3.0, 5.0),
    )
    global_bev = SessionGlobalBEV(
        GlobalBEVConfig(
            resolution_m=0.08,
            confirmation_updates=2,
            max_dimension=320,
        )
    )
    memory = SemanticTopologyMemory(
        topology_config=TopologyConfig(
            restrict_to_robot_component=False,
        ),
        memory_config=MemoryConfig(
            stale_after_misses=12,
            expire_after_misses=200,
        ),
    )

    revision = 0
    for center_x in (3.0, 8.0, 13.0):
        for _ in range(3):
            revision += 1
            viewport = centered_bev_window(
                full,
                (center_x, 5.0),
                view_range_m=8.0,
                size=80,
            )
            viewport = BEVSnapshot(
                walkable=viewport.walkable,
                blocked=viewport.blocked,
                unknown=viewport.unknown,
                resolution_m=viewport.resolution_m,
                origin_x=viewport.origin_x,
                origin_y=viewport.origin_y,
                revision=revision,
                epoch=0,
                stamp=1.0 + revision,
                robot_xy=(center_x, 5.0),
                robot_yaw=0.0,
            )
            global_snapshot = global_bev.update(viewport)
            robot_pixel = global_snapshot.world_to_pixel(center_x, 5.0)
            if robot_pixel is None:
                continue
            if not bool(
                global_snapshot.walkable[
                    robot_pixel[1],
                    robot_pixel[0],
                ]
            ):
                continue
            topology = memory.update(global_snapshot)

    active_rooms = topology.active_nodes((NodeKind.ROOM,))
    plan = TopologyPlanner(memory).plan_unknown_target(
        "unspecified_target"
    )
    assert len(active_rooms) == 2
    assert len(topology.active_edges()) >= 4
    assert plan.status == "exploration_proposal"
    assert plan.route_node_ids[0] == memory.current_region_id
    assert any(step["kind"] == "room" for step in plan.route)
    assert any(step["kind"] == "corridor" for step in plan.route)
    assert any(step["kind"] == "portal" for step in plan.route)
