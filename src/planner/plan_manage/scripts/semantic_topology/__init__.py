"""ROS-independent semantic topology memory for navigation.

The package deliberately owns no ROS publishers, subscribers, or motion
commands.  It turns a geometric BEV snapshot into a stable, inspectable
room/corridor/portal/object graph that later agent integration can query.
"""

from .schema import (
    BEVSnapshot,
    EdgeKind,
    EdgeStatus,
    ExplorationState,
    NodeKind,
    NodeStatus,
    SemanticTopology,
    TopologyEdge,
    TopologyNode,
)
from .extractor import (
    TopologyConfig,
    TopologyExtractionError,
    TopologyObservation,
    extract_topology,
)
from .memory import (
    MapCorrection,
    MemoryConfig,
    SemanticTopologyMemory,
)
from .planner import (
    ExplorationConfig,
    TopologyPlan,
    TopologyPlanner,
)
from .adapters import snapshot_from_observation

__all__ = [
    "BEVSnapshot",
    "EdgeKind",
    "EdgeStatus",
    "ExplorationState",
    "NodeKind",
    "NodeStatus",
    "SemanticTopology",
    "TopologyEdge",
    "TopologyNode",
    "TopologyConfig",
    "TopologyExtractionError",
    "TopologyObservation",
    "extract_topology",
    "MapCorrection",
    "MemoryConfig",
    "SemanticTopologyMemory",
    "ExplorationConfig",
    "TopologyPlan",
    "TopologyPlanner",
    "snapshot_from_observation",
]
