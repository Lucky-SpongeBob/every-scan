import json
from pathlib import Path
import sys

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from semantic_topology.extractor import (
    TopologyConfig,
    extract_topology,
)
from semantic_topology.global_bev import (
    GlobalBEVConfig,
    SessionGlobalBEV,
    centered_bev_window,
)
from semantic_topology.adapters import snapshot_from_observation
from semantic_topology.memory import (
    MapCorrection,
    MemoryConfig,
    SemanticTopologyMemory,
)
from semantic_topology.planner import TopologyPlanner
from semantic_topology.renderer import (
    _draw_labels_without_overlap,
    render_topology_overlay,
    summarize_topology,
)
from semantic_topology.schema import (
    BEVSnapshot,
    EdgeKind,
    EdgeStatus,
    NodeKind,
    NodeStatus,
    TopologyNode,
)
from semantic_topology.verification import (
    VerificationConfig,
    verify_next_topology_leg,
    verify_topology_plan,
)


RESOLUTION_M = 0.1
TOPOLOGY_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "topology_live_map_20261231.npz"
)


def live_map_snapshot(revision=None, stamp=None):
    data = np.load(TOPOLOGY_FIXTURE)
    fixture_revision = int(data["revision"])
    fixture_stamp = float(data["stamp"])
    return BEVSnapshot(
        walkable=data["walkable"],
        blocked=data["blocked"],
        unknown=data["unknown"],
        resolution_m=float(data["resolution_m"]),
        origin_x=float(data["origin_x"]),
        origin_y=float(data["origin_y"]),
        revision=(
            fixture_revision if revision is None else int(revision)
        ),
        epoch=int(data["epoch"]),
        stamp=fixture_stamp if stamp is None else float(stamp),
        robot_xy=tuple(float(value) for value in data["robot_xy"]),
        robot_yaw=float(data["robot_yaw"]),
    )


def room_corridor_masks():
    """Two 4.8 m rooms joined by a 1.2 m corridor."""
    height, width = 100, 160
    walkable = np.zeros((height, width), dtype=bool)
    walkable[26:75, 10:59] = True
    walkable[44:56, 58:103] = True
    walkable[26:75, 102:151] = True
    unknown = np.zeros_like(walkable)
    blocked = ~walkable & ~unknown
    return walkable, blocked, unknown


def room_corridor_snapshot(
    revision,
    *,
    walkable=None,
    blocked=None,
    unknown=None,
):
    defaults = room_corridor_masks()
    walkable = defaults[0] if walkable is None else walkable
    blocked = defaults[1] if blocked is None else blocked
    unknown = defaults[2] if unknown is None else unknown
    return BEVSnapshot.from_centered_masks(
        walkable,
        blocked,
        unknown,
        resolution_m=RESOLUTION_M,
        center_x=8.0,
        center_y=5.0,
        revision=revision,
        stamp=100.0 + revision,
        robot_xy=(1.5, 5.0),
        robot_yaw=0.0,
    )


def water_and_chair_detections():
    return [
        {
            "label": "饮水机",
            "aliases": ["water dispenser"],
            "confidence": 0.92,
            "world_xyz": [12.0, 5.0, 0.0],
            "observation_x": 11.6,
            "observation_y": 5.0,
            "source": "panorama_vlm",
            "confirmed": True,
        },
        {
            "label": "chair",
            "confidence": 0.82,
            "world_xyz": [11.0, 5.0, 0.0],
            "source": "front_yolo",
        },
    ]


def stabilized_memory(cooccurrence_priors=None):
    memory = SemanticTopologyMemory(
        cooccurrence_priors=cooccurrence_priors,
    )
    for revision in (1, 2):
        memory.update(
            room_corridor_snapshot(revision),
            water_and_chair_detections(),
        )
    return memory


def test_snapshot_coordinate_round_trip_and_centered_origin():
    snapshot = BEVSnapshot.from_centered_masks(
        np.ones((10, 20), dtype=bool),
        np.zeros((10, 20), dtype=bool),
        np.zeros((10, 20), dtype=bool),
        resolution_m=0.5,
        center_x=1.0,
        center_y=-2.0,
    )
    assert snapshot.origin_x == pytest.approx(-4.0)
    assert snapshot.origin_y == pytest.approx(-4.5)
    pixel = (10, 4)
    world = snapshot.pixel_to_world(*pixel)
    assert world == pytest.approx((1.25, -1.75))
    assert snapshot.world_to_pixel(*world) == pixel
    center_pixel = snapshot.world_to_pixel(1.0, -2.0)
    center_world = snapshot.pixel_to_world(*center_pixel)
    assert abs(center_world[0] - 1.0) <= 0.25
    assert abs(center_world[1] + 2.0) <= 0.25


def test_existing_vlm_observation_adapter_uses_map_revision_and_reset_epoch():
    walkable, blocked, unknown = room_corridor_masks()
    walkable = np.pad(walkable, ((30, 30), (0, 0)))
    blocked = np.pad(blocked, ((30, 30), (0, 0)), constant_values=True)
    unknown = np.pad(unknown, ((30, 30), (0, 0)))
    observation = {
        "geometric_masks": {
            "walkable": walkable.astype(np.uint8) * 255,
            "obstacle": blocked.astype(np.uint8) * 255,
            "unknown": unknown.astype(np.uint8) * 255,
        },
        "geometric_meta": {
            "center_x": 8.0,
            "center_y": 5.0,
            "view_range_m": 16.0,
            "revision": 42,
            "stamp": 123.5,
            "robot_x": 1.5,
            "robot_y": 5.0,
            "robot_yaw": 0.2,
            "mapping_correction": {"pose_reset_epoch": 4},
        },
    }
    snapshot = snapshot_from_observation(observation)
    assert snapshot.width == 160
    assert snapshot.height == 160
    assert snapshot.resolution_m == pytest.approx(0.1)
    assert snapshot.revision == 42
    assert snapshot.epoch == 4
    assert snapshot.stamp == pytest.approx(123.5)
    assert snapshot.robot_xy == pytest.approx((1.5, 5.0))
    assert snapshot.robot_yaw == pytest.approx(0.2)


def test_extracts_room_portal_corridor_room_without_false_junction():
    observation = extract_topology(room_corridor_snapshot(1))
    kinds = [node.kind for node in observation.nodes]

    assert kinds.count(NodeKind.ROOM) == 2
    assert kinds.count(NodeKind.PORTAL) == 2
    assert kinds.count(NodeKind.CORRIDOR) == 1
    assert kinds.count(NodeKind.JUNCTION) == 0

    # The graph must preserve the semantic order
    # room -> portal -> corridor -> portal -> room instead of joining rooms
    # directly across doorways.
    edges = {
        frozenset((edge.source_id, edge.target_id)): edge.kind
        for edge in observation.edges
    }
    rooms = [
        node.id
        for node in observation.nodes
        if node.kind == NodeKind.ROOM
    ]
    portals = [
        node.id
        for node in observation.nodes
        if node.kind == NodeKind.PORTAL
    ]
    corridors = [
        node.id
        for node in observation.nodes
        if node.kind == NodeKind.CORRIDOR
    ]
    assert any(
        edge_kind == EdgeKind.CONNECTS
        for pair, edge_kind in edges.items()
        if rooms[0] in pair and any(portal in pair for portal in portals)
    )
    assert any(
        corridors[0] in pair
        and any(portal in pair for portal in portals)
        for pair in edges
    )
    assert not any(
        pair == frozenset(rooms)
        for pair in edges
    )


def test_short_corridor_is_contracted_without_creating_room_shortcut():
    observation = extract_topology(
        room_corridor_snapshot(1),
        config=TopologyConfig(
            corridor_contract_length_m=10.0,
        ),
    )
    corridors = [
        node for node in observation.nodes
        if node.kind == NodeKind.CORRIDOR
    ]
    portals = [
        node for node in observation.nodes
        if node.kind == NodeKind.PORTAL
    ]

    assert corridors == []
    assert len(portals) == 2
    assert any(
        edge.kind == EdgeKind.CONNECTS
        and {edge.source_id, edge.target_id}
        == {portals[0].id, portals[1].id}
        for edge in observation.edges
    )
    simplification = observation.diagnostics["graph_simplification"]
    assert simplification["contracted_corridors"] >= 1


def test_portal_with_only_one_attached_region_is_discarded():
    observation = extract_topology(
        room_corridor_snapshot(1),
        config=TopologyConfig(
            portal_min_attached_neighbors=3,
        ),
    )
    assert not any(
        node.kind == NodeKind.PORTAL
        for node in observation.nodes
    )
    assert observation.diagnostics["graph_simplification"][
        "discarded_unattached_portals"
    ] >= 1


def test_live_map_replay_removes_short_corridors_and_invalid_critical_nodes():
    snapshot = live_map_snapshot()
    observation = extract_topology(
        snapshot,
        config=TopologyConfig(
            restrict_to_robot_component=False,
        ),
    )
    corridors = [
        node for node in observation.nodes
        if node.kind == NodeKind.CORRIDOR
    ]
    junctions = [
        node for node in observation.nodes
        if node.kind == NodeKind.JUNCTION
    ]
    portals = [
        node for node in observation.nodes
        if node.kind == NodeKind.PORTAL
    ]
    simplification = observation.diagnostics["graph_simplification"]

    assert simplification["contracted_corridors"] >= 1
    assert simplification["discarded_low_degree_junctions"] >= 1
    assert len(corridors) <= 10
    assert len(junctions) <= 1
    assert all(
        float(node.geometry["length_m"]) >= 0.8
        for node in corridors
    )
    for portal in portals:
        attached = {
            edge.source_id
            if edge.target_id == portal.id
            else edge.target_id
            for edge in observation.edges
            if portal.id in (edge.source_id, edge.target_id)
        }
        assert len(attached) >= 2
    for junction in junctions:
        branches = {
            edge.source_id
            if edge.target_id == junction.id
            else edge.target_id
            for edge in observation.edges
            if junction.id in (edge.source_id, edge.target_id)
        }
        assert len(branches) >= 3


def test_live_map_replay_is_stationary_and_keeps_a_reachable_route():
    memory = SemanticTopologyMemory(
        topology_config=TopologyConfig(
            restrict_to_robot_component=False,
        ),
        memory_config=MemoryConfig(
            stale_after_misses=12,
            expire_after_misses=200,
        ),
    )
    planner = TopologyPlanner(memory)
    active_ids = None
    route_samples = 0
    for revision in range(1, 31):
        topology = memory.update(
            live_map_snapshot(
                revision=1000 + revision,
                stamp=1000.0 + revision,
            )
        )
        if revision < 2:
            continue
        current_active_ids = frozenset(
            node.id for node in topology.active_nodes()
        )
        if active_ids is None:
            active_ids = current_active_ids
        assert current_active_ids == active_ids
        plan = planner.plan_unknown_target("饮水机")
        assert plan.status == "exploration_proposal"
        assert plan.route_node_ids
        route_samples += 1

    assert active_ids
    assert len(active_ids) <= 17
    assert route_samples == 29


def test_live_map_slow_motion_replay_keeps_stable_simplified_graph():
    source = live_map_snapshot()
    global_bev = SessionGlobalBEV(
        GlobalBEVConfig(
            resolution_m=0.08,
            confirmation_updates=2,
            reversal_confirmations=3,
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
    robot_x, robot_y = source.robot_xy
    revision = 2000
    late_active_sets = []
    for cycle in range(3):
        for center_x in (
            robot_x - 0.4,
            robot_x,
            robot_x + 0.4,
            robot_x + 0.8,
        ):
            for _ in range(2):
                revision += 1
                viewport = centered_bev_window(
                    source,
                    (center_x, robot_y),
                    view_range_m=8.0,
                    size=100,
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
                    stamp=float(revision),
                    robot_xy=(center_x, robot_y),
                    robot_yaw=0.0,
                )
                global_snapshot = global_bev.update(viewport)
                pixel = global_snapshot.world_to_pixel(
                    center_x,
                    robot_y,
                )
                if (
                    pixel is None
                    or not global_snapshot.walkable[pixel[1], pixel[0]]
                ):
                    continue
                topology = memory.update(global_snapshot)
                if cycle == 2:
                    late_active_sets.append(
                        frozenset(
                            node.id
                            for node in topology.active_nodes()
                        )
                    )
                for node in topology.nodes.values():
                    if node.kind == NodeKind.CORRIDOR:
                        assert float(node.geometry["length_m"]) >= 0.8

    assert late_active_sets
    assert len(set(late_active_sets)) == 1


def test_t_junction_is_junction_not_a_room_or_fake_door():
    height, width = 140, 160
    walkable = np.zeros((height, width), dtype=bool)
    walkable[64:77, 10:151] = True
    walkable[20:65, 70:83] = True
    blocked = ~walkable
    unknown = np.zeros_like(walkable)
    snapshot = BEVSnapshot.from_centered_masks(
        walkable,
        blocked,
        unknown,
        resolution_m=0.1,
        center_x=8.0,
        center_y=7.0,
        revision=1,
        robot_xy=(2.0, 7.0),
    )

    observation = extract_topology(snapshot)
    kinds = [node.kind for node in observation.nodes]
    assert kinds.count(NodeKind.ROOM) == 0
    assert kinds.count(NodeKind.JUNCTION) == 1
    assert kinds.count(NodeKind.CORRIDOR) == 3
    assert kinds.count(NodeKind.PORTAL) == 0
    junction = next(
        node for node in observation.nodes if node.kind == NodeKind.JUNCTION
    )
    assert junction.geometry["branch_count"] >= 3


def test_memory_confirms_nodes_and_keeps_stable_ids_across_revisions():
    memory = SemanticTopologyMemory()
    first = memory.update(
        room_corridor_snapshot(1),
        water_and_chair_detections(),
    )
    first_ids = {
        node.kind: node.id
        for node in first.nodes.values()
        if node.kind in (NodeKind.ROOM, NodeKind.PORTAL, NodeKind.CORRIDOR)
    }
    first_rooms = first.active_nodes((NodeKind.ROOM,))
    assert len(first_rooms) == 1  # robot presence confirms only its room
    assert not first.active_edges(
        (EdgeKind.CONNECTS, EdgeKind.CANDIDATE_TRANSITION)
    )

    second = memory.update(
        room_corridor_snapshot(2),
        water_and_chair_detections(),
    )
    second_ids = {
        node.kind: node.id
        for node in second.nodes.values()
        if node.kind in (NodeKind.ROOM, NodeKind.PORTAL, NodeKind.CORRIDOR)
    }
    assert second_ids == first_ids
    assert len(second.active_nodes((NodeKind.ROOM,))) == 2
    assert len(second.active_nodes((NodeKind.PORTAL,))) == 2
    assert second.active_nodes((NodeKind.CORRIDOR,))
    assert all(
        node.status == NodeStatus.ACTIVE
        for node in second.nodes.values()
        if node.kind != NodeKind.OBJECT
    )


def test_known_target_routes_to_room_not_object_center():
    memory = stabilized_memory()
    planner = TopologyPlanner(memory)
    plan = planner.plan_known_target("饮水机")

    assert plan.status == "known_target_route"
    assert plan.route_node_ids[0].startswith("room-")
    assert plan.route_node_ids[-1].startswith("room-")
    assert plan.route_node_ids[0] != plan.route_node_ids[-1]
    route_kinds = [step["kind"] for step in plan.route]
    assert "portal" in route_kinds
    assert "corridor" in route_kinds
    assert plan.target_node_id.startswith("object-")
    assert plan.goal_region_id.startswith("room-")
    assert plan.observation_xy == pytest.approx((11.6, 5.0))
    # The remembered object position is deliberately not the motion target.
    assert memory.topology.nodes[plan.goal_region_id].anchor_xy != (
        12.0,
        5.0,
    )

    verification = verify_topology_plan(
        room_corridor_snapshot(2),
        memory.topology,
        plan,
    )
    assert verification.valid is True
    assert verification.reason == "current_bev_astar_verified"
    assert verification.total_length_m > 9.0
    assert len(verification.segments) >= 2


def test_next_leg_uses_only_current_view_and_stops_at_short_prefix():
    memory = stabilized_memory()
    plan = TopologyPlanner(memory).plan_known_target("饮水机")
    assert plan.route_node_ids == [
        memory.current_region_id,
        "portal-1",
        "corridor-1",
        "portal-2",
        "room-2",
    ]

    verified = verify_next_topology_leg(
        room_corridor_snapshot(3),
        memory.topology,
        plan,
        config=VerificationConfig(
            next_leg_max_distance_m=4.5,
        ),
    )
    assert verified.valid is True
    assert verified.reason == "next_current_bev_leg_verified"
    assert verified.segments
    assert verified.segments[-1]["target_id"] == "portal-1"
    assert verified.total_length_m < 6.0


def test_next_leg_rejects_old_route_when_current_viewport_blocked_it():
    memory = stabilized_memory()
    plan = TopologyPlanner(memory).plan_known_target("饮水机")
    assert verify_topology_plan(
        room_corridor_snapshot(2),
        memory.topology,
        plan,
    ).valid is True

    defaults = room_corridor_masks()
    blocked_walkable = np.zeros_like(defaults[0], dtype=bool)
    blocked_walkable[26:75, 10:54] = True
    blocked = ~blocked_walkable
    unknown = np.zeros_like(blocked)
    live = room_corridor_snapshot(
        3,
        walkable=blocked_walkable,
        blocked=blocked,
        unknown=unknown,
    )
    next_leg = verify_next_topology_leg(
        live,
        memory.topology,
        plan,
        config=VerificationConfig(
            next_leg_max_distance_m=20.0,
        ),
    )
    assert next_leg.valid is False
    assert next_leg.reason == (
        "next_topology_anchor_blocked_in_current_bev"
    )


def test_target_already_in_current_room_does_not_request_motion():
    observation = extract_topology(room_corridor_snapshot(1))
    room = next(
        node
        for node in observation.nodes
        if node.kind == NodeKind.ROOM
        and node.anchor_xy[0] < 8.0
    )
    target = memory_room_center_world(room, room_corridor_snapshot(1))
    memory = SemanticTopologyMemory()
    for revision in (1, 2):
        memory.update(
            room_corridor_snapshot(revision),
            [
                {
                    "label": "饮水机",
                    "confidence": 0.95,
                    "observed_xyz": target,
                    "world_xyz": target,
                    "observation_x": target[0] - 0.4,
                    "observation_y": target[1],
                    "confirmed": True,
                }
            ],
        )
    plan = TopologyPlanner(memory).plan_known_target("饮水机")
    assert plan.status == "already_in_target_room"
    assert plan.route_node_ids == [memory.current_region_id]
    assert plan.cost == pytest.approx(0.0)


def memory_room_center_world(observed_room, snapshot):
    polygon = observed_room.geometry["polygon_world"]
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, 0.0)


def test_unknown_target_uses_cooccurrence_and_exposes_alternatives():
    memory = stabilized_memory(
        cooccurrence_priors={"投影仪": {"chair": 1.0}},
    )
    plan = TopologyPlanner(memory).plan_unknown_target("投影仪")

    assert plan.status == "exploration_proposal"
    assert plan.goal_region_id.startswith("room-")
    assert plan.goal_region_id != memory.current_region_id
    assert plan.details["semantic_affinity"] == pytest.approx(1.0)
    assert plan.fallback == "safe_frontier"
    assert "portal" in [step["kind"] for step in plan.route]


def test_unknown_target_prefers_a_room_touching_unknown_space():
    memory = SemanticTopologyMemory()
    for revision in (1, 2):
        walkable, _, _ = room_corridor_masks()
        unknown = np.zeros_like(walkable)
        unknown[24:78, 151:158] = True
        blocked = ~walkable & ~unknown
        memory.update(
            room_corridor_snapshot(
                revision,
                walkable=walkable,
                blocked=blocked,
                unknown=unknown,
            )
        )

    unknown_room = next(
        node
        for node in memory.topology.active_nodes((NodeKind.ROOM,))
        if node.anchor_xy[0] > 8.0
    )
    assert unknown_room.geometry["unknown_nearby_ratio"] > 0.10
    plan = TopologyPlanner(memory).plan_unknown_target("未知目标")
    assert plan.status == "exploration_proposal"
    assert plan.goal_region_id == unknown_room.id
    assert plan.details["information_gain"] > 0.10


def test_disconnected_room_does_not_hide_reachable_corridor_candidates():
    memory = SemanticTopologyMemory()
    for revision in (1, 2):
        memory.update(room_corridor_snapshot(revision))
    memory.topology.nodes["room-999"] = TopologyNode(
        id="room-999",
        kind=NodeKind.ROOM,
        status=NodeStatus.ACTIVE,
        anchor_xy=(100.0, 100.0),
        observation_count=2,
        geometry={"unknown_nearby_ratio": 1.0},
    )

    plan = TopologyPlanner(memory).plan_unknown_target("未知目标")

    assert plan.status == "exploration_proposal"
    assert plan.goal_region_id != "room-999"
    assert plan.route_node_ids
    assert any(
        step["kind"] == "corridor"
        for step in plan.route
    )


def test_transient_duplicate_and_low_confidence_detections_are_filtered():
    memory = SemanticTopologyMemory()
    detections = [
        {
            "label": "饮水机",
            "confidence": 0.90,
            "world_xyz": [12.0, 5.0, 0.0],
            "confirmed": True,
        },
        {
            "label": "饮水机",
            "confidence": 0.85,
            "world_xyz": [12.1, 5.05, 0.0],
            "confirmed": True,
        },
        {
            "label": "chair",
            "confidence": 0.20,
            "world_xyz": [11.0, 5.0, 0.0],
        },
    ]
    memory.update(room_corridor_snapshot(1), detections)
    objects = [
        node
        for node in memory.topology.nodes.values()
        if node.kind == NodeKind.OBJECT
    ]
    assert len(objects) == 1
    assert objects[0].label == "饮水机"
    assert objects[0].status == NodeStatus.ACTIVE
    assert objects[0].evidence["merged_detections"] == 2


def test_unobserved_object_expires_without_mutating_during_iteration():
    memory = SemanticTopologyMemory()
    memory.update(
        room_corridor_snapshot(1),
        [
            {
                "label": "饮水机",
                "confidence": 0.90,
                "world_xyz": [12.0, 5.0, 0.0],
                "confirmed": True,
            }
        ],
    )
    assert any(
        node.kind == NodeKind.OBJECT
        for node in memory.topology.nodes.values()
    )

    for revision in range(2, 36):
        memory.update(room_corridor_snapshot(revision), [])

    assert not any(
        node.kind == NodeKind.OBJECT
        for node in memory.topology.nodes.values()
    )


def test_unobserved_route_is_revoked_immediately_and_recovers_next_revision():
    memory = stabilized_memory()
    planner = TopologyPlanner(memory)
    assert planner.plan_known_target("饮水机").status == "known_target_route"

    defaults = room_corridor_masks()
    blocked_walkable = np.zeros_like(defaults[0], dtype=bool)
    blocked_walkable[26:75, 10:59] = True  # corridor and far room disappear
    blocked = ~blocked_walkable
    unknown = np.zeros_like(blocked)
    memory.update(
        room_corridor_snapshot(
            3,
            walkable=blocked_walkable,
            blocked=blocked,
            unknown=unknown,
        ),
        # Keep object evidence temporarily: the memory graph still remembers
        # it, but the missing geometric transition must block execution.
        water_and_chair_detections(),
    )
    assert all(
        edge.requires_revalidation
        for edge in memory.topology.edges.values()
        if edge.kind in (EdgeKind.CONNECTS, EdgeKind.CANDIDATE_TRANSITION)
    )
    assert planner.plan_known_target("饮水机").status == "target_room_unreachable"

    recovered = memory.update(
        room_corridor_snapshot(4),
        water_and_chair_detections(),
    )
    assert recovered.active_edges(
        (EdgeKind.CONNECTS, EdgeKind.CANDIDATE_TRANSITION)
    )
    assert planner.plan_known_target("饮水机").status == "known_target_route"


def test_symbolic_plan_is_rejected_by_a_changed_current_bev():
    memory = stabilized_memory()
    plan = TopologyPlanner(memory).plan_known_target("饮水机")
    assert plan.route_node_ids

    defaults = room_corridor_masks()
    blocked_walkable = np.zeros_like(defaults[0], dtype=bool)
    blocked_walkable[26:75, 10:59] = True
    blocked = ~blocked_walkable
    unknown = np.zeros_like(blocked)
    changed_snapshot = room_corridor_snapshot(
        3,
        walkable=blocked_walkable,
        blocked=blocked,
        unknown=unknown,
    )
    verification = verify_topology_plan(
        changed_snapshot,
        memory.topology,
        plan,
    )
    assert verification.valid is False
    assert verification.rejected_node_id is not None
    assert verification.segments


def test_portal_blocking_revokes_incident_edges():
    memory = stabilized_memory()
    portal = memory.topology.active_nodes((NodeKind.PORTAL,))[0]
    memory.mark_portal_state(portal.id, "blocked")
    assert memory.topology.nodes[portal.id].status == NodeStatus.BLOCKED
    assert all(
        edge.status == EdgeStatus.BLOCKED
        for edge in memory.topology.edges.values()
        if portal.id in (edge.source_id, edge.target_id)
    )
    assert TopologyPlanner(memory).plan_known_target("饮水机").status == (
        "target_room_unreachable"
    )


def test_map_correction_transforms_nodes_but_revokes_navigation_edges():
    memory = stabilized_memory()
    room = memory.topology.active_nodes((NodeKind.ROOM,))[0]
    before = room.anchor_xy
    object_id = next(
        node.id
        for node in memory.topology.active_nodes((NodeKind.OBJECT,))
        if node.label == "饮水机"
    )
    object_before = memory.topology.nodes[object_id].anchor_xy

    memory.record_map_correction(
        MapCorrection(
            dx=1.25,
            dy=-0.5,
            dyaw_rad=0.0,
            epoch=3,
        )
    )
    assert room.anchor_xy == pytest.approx((before[0] + 1.25, before[1] - 0.5))
    assert memory.topology.nodes[object_id].anchor_xy == pytest.approx(
        (object_before[0] + 1.25, object_before[1] - 0.5)
    )
    assert memory.topology.map_epoch == 3
    assert all(
        edge.status == EdgeStatus.STALE and edge.requires_revalidation
        for edge in memory.topology.edges.values()
        if edge.kind != EdgeKind.CONTAINS
    )
    assert memory.topology.active_edges(
        (EdgeKind.CONNECTS, EdgeKind.CANDIDATE_TRANSITION)
    ) == []


def test_renderer_summary_and_strict_json_are_available():
    memory = stabilized_memory()
    image = render_topology_overlay(
        room_corridor_snapshot(2),
        memory.topology,
    )
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.shape[1] >= 768
    assert float(image.std()) > 5.0

    summary = summarize_topology(memory.topology)
    assert len(summary["rooms"]) == 2
    assert summary["portals"]
    assert summary["corridors"]
    assert any(item["label"] == "饮水机" for item in summary["objects"])
    assert summary["current_region_id"] == memory.current_region_id

    payload = json.loads(memory.topology.to_json())
    assert payload["schema_version"] == 1
    assert len(payload["nodes"]) == len(memory.topology.nodes)
    assert len(payload["edges"]) == len(memory.topology.edges)


def test_renderer_label_placement_avoids_overlapping_badges():
    canvas = np.full((320, 480, 3), 255, dtype=np.uint8)
    labels = [
        {
            "pixel": (240, 160),
            "text": "C%d" % index,
            "color": (20, 150, 210),
            "priority": 10 - index,
        }
        for index in range(1, 7)
    ]
    rectangles = _draw_labels_without_overlap(
        canvas,
        labels,
        [(240, 160, 8)],
    )

    assert 1 <= len(rectangles) <= len(labels)
    for index, left in enumerate(rectangles):
        assert left[0] >= 2 and left[1] >= 2
        assert left[2] <= canvas.shape[1] - 2
        assert left[3] <= canvas.shape[0] - 2
        for right in rectangles[index + 1:]:
            assert (
                left[2] <= right[0]
                or right[2] <= left[0]
                or left[3] <= right[1]
                or right[3] <= left[1]
            )


def test_renderer_marks_verified_frontier_fallback_as_read_only_points():
    memory = stabilized_memory()
    snapshot = room_corridor_snapshot(2)
    plain = render_topology_overlay(snapshot, memory.topology)
    fallback = {
        "status": "verified_frontier_available",
        "selected": {"id": "F2"},
        "candidates": [
            {
                "id": "F1",
                "world_x": 4.0,
                "world_y": 5.0,
            },
            {
                "id": "F2",
                "world_x": 12.0,
                "world_y": 5.0,
            },
        ],
    }

    annotated = render_topology_overlay(
        snapshot,
        memory.topology,
        fallback_plan=fallback,
    )

    assert annotated.shape == plain.shape
    assert int(np.count_nonzero(np.any(annotated != plain, axis=2))) > 10


def test_config_rejects_impossible_portal_and_room_thresholds():
    with pytest.raises(ValueError):
        extract_topology(
            room_corridor_snapshot(1),
            config=TopologyConfig(
                portal_min_width_m=2.0,
                portal_max_width_m=1.0,
            ),
        )
    with pytest.raises(ValueError):
        extract_topology(
            room_corridor_snapshot(1),
            config=TopologyConfig(
                room_min_clearance_m=0.4,
                room_min_peak_clearance_m=0.3,
            ),
        )
