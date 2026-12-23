import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from vlm_pixel_shadow import VlmPixelShadow  # noqa: E402


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def test_cancel_all_tasks_clears_state_and_stops_all_motion_paths():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 7
    node.busy = True
    node.selection_requested = True
    node.locked_result = {"target_xyz": [1.0, 2.0, 0.0]}
    node.pending_rotation = {"rotate_deg": 30.0}
    node.pending_backup = {"backup_distance_m": 0.3}
    node.goal_published = True
    node.rotation_active = True
    node.rotation_target_yaw = 0.5
    node.backup_active = True
    node.auto_active = True
    node.auto_phase = "selecting"
    node.auto_stop_requested = False
    node.auto_action_started_at = 123.0
    node.auto_action = "goal"
    node.auto_message = "running"
    node.navigation_instruction = "找到饮水机"
    node.mission_completed = False
    node.mission_start_pose = (0.0, 0.0, 0.0)
    node.instruction_tasks = [{"task": "first"}]
    node.instruction_tasks_instruction = "找到饮水机"
    node.instruction_decomposition_required = True
    node.instruction_decomposition_reason = "multiple"
    node.instruction_decomposition_instruction = "找到饮水机"
    node.decomposition_busy = True
    node.subtask_index = 0
    node.subtask_start_pose = (0.0, 0.0, 0.0)
    node.subtask_verification_busy = True
    node.last_subtask_result = "pending"
    node.last_subtask_front_clearance = 1.0
    node.auto_last_publish = 1.0

    calls = []
    node.clear_selection_state = lambda: calls.append("selection")
    node.clear_detected_target = lambda: calls.append("target")
    node.clear_object_search_map_display = lambda: calls.append("search")
    node.publish_rotation_command = lambda value: calls.append(("rotation", value))
    node.publish_backup_command = lambda value: calls.append(("backup", value))
    node.publish_execution_pause = lambda value: calls.append(("pause", value))
    node.publish_auto_status = lambda force=False: calls.append(("auto_status", force))
    node.publish_instruction_tasks = lambda payload: calls.append(
        ("instruction_tasks", payload)
    )
    node.status_pub = RecordingPublisher()
    node.get_logger = lambda: SimpleNamespace(info=lambda *_: None)

    node.cancel_all_tasks()

    assert node.task_generation == 8
    assert node.busy is False
    assert node.selection_requested is False
    assert node.locked_result is None
    assert node.pending_rotation is None
    assert node.pending_backup is None
    assert node.goal_published is False
    assert node.rotation_active is False
    assert node.backup_active is False
    assert node.auto_active is False
    assert node.auto_phase == "idle"
    assert node.navigation_instruction == ""
    assert node.instruction_tasks == []
    assert node.decomposition_busy is False
    assert node.subtask_verification_busy is False
    assert "selection" in calls
    assert "target" in calls
    assert "search" in calls
    assert calls.count(("rotation", 0.0)) >= 3
    assert calls.count(("backup", 0.0)) >= 3
    assert calls.count(("pause", False)) >= 1
    assert ("auto_status", True) in calls

    payload = json.loads(node.status_pub.messages[-1].data)
    assert payload["task_cancelled"] is True
    assert payload["goal_publishing"] is False
    assert payload["approval_required"] is False


def test_stale_vlm_query_result_cannot_publish_after_cancellation():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.lock = threading.Lock()
    node.task_generation = 2
    node.busy = False
    query_calls = []

    def fake_query(image, header, camera_info, task_generation=None):
        query_calls.append((image, header, camera_info, task_generation))
        return {
            "ok": True,
            "walkable": True,
            "target_xyz": [1.0, 2.0, 0.0],
        }

    node.query = fake_query
    node.query_worker("image", "header", "camera", generation=1)

    assert query_calls == [("image", "header", "camera", 1)]
    assert node.busy is False
    assert node.task_generation == 2
