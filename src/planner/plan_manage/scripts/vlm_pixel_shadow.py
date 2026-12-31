#!/usr/bin/env python3
"""Ask a VLM for one floor pixel and visualize its metric ground projection."""

import argparse
from array import array
from collections import deque
import json
import math
import os
import re
import threading
import time
from urllib.request import urlopen

# The perception virtualenv ships OpenBLAS NumPy.  Cap its native thread pool
# before OpenCV or NumPy is imported so it cannot claim a full CPU socket.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2

# Set this before importing project modules that also use OpenCV.  The
# navigation/VLM worker has an explicit one-core perception budget.
cv2.setNumThreads(1)

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Float32, Header, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from bev_astar import plan_bev_path
from hsgm_bev import (
    build_geometric_frontier_candidates,
    build_hsgm_candidates,
    extract_global_bev_masks,
    global_bev_reachable_mask,
    render_hsgm_base,
    render_hsgm_bev,
    validate_hsgm_free_point,
    world_to_hsgm_pixel,
)
from local_bev_fusion import (
    AstraCandidateStabilizer,
    build_fused_local_bev,
    rasterize_panorama_road_points_to_local_mask,
    render_fused_local_bev,
    world_xyz_to_robot_local,
)
from panorama_candidates import (
    align_panorama_ground_point_with_candidates,
    align_panorama_to_body_forward,
    annotate_panorama_candidates,
    estimate_panorama_bbox_lidar_range,
    load_panorama_calibration,
    panorama_bbox_to_local_ground,
    panorama_bbox_to_local_at_range,
    panorama_ground_evidence,
    panorama_point_to_local_ground,
    panorama_road_mask_to_local_points,
    project_panorama_candidates,
    rasterize_panorama_road_points_to_geometric_mask,
    transform_panorama_calibration,
)
from panorama_road_segmentation import (
    LatestPanoramaRoadSegmenter,
    ROAD_OVERLAY_BGR,
    SegformerRoadSegmenter,
    apply_road_mask_overlay,
    default_panorama_road_model_path,
    restrict_road_mask_to_min_ground_range,
)
from vlm_common import load_dotenv, query_json as _query_vlm_json


PANORAMA_ROAD_PAINT_LABEL_MARKER = "PANORAMA ROAD PAINT"
EXPLORATION_PREFERRED_MIN_RANGE_M = 1.5


class ObservationUnavailableError(RuntimeError):
    """A current sensor observation is missing or stale before VLM query."""


PANORAMA_ROAD_PAINT_PROMPT_RULE = (
    "\n全景叠加层解释（必须遵守）：全景图中的半透明绿色涂色和绿色轮廓"
    "表示全景相机当前画面中视觉识别到的可见路面区域，包括地面、道路、"
    "人行道和小径；也就是说，绿色覆盖的是全景相机当前确实看到并判断为"
    "路面外观的区域。绿色区域还会按相机标定和机器人位姿映射到几何图，"
    "用于说明全景中可见路面在几何地图上的对应位置。它不是真实物体、"
    "墙面、障碍物、颜色变化或新增地形，也不等同于雷达确认的安全通行"
    "区域。"
    "识别方向、通道、物体、遮挡、距离和选点时，应把绿色层视为透明的"
    "辅助标注并观察其下的原始场景，不要让绿色覆盖改变对材质、边界、"
    "障碍和物体类别的判断；绿色可以作为全景中可见路面的视觉证据，但"
    "不能否决真实障碍，也不能替代安全验证。青色编号候选、目标框和"
    "方向线仍是有效信息。最终路线判断仍以当前雷达、几何全局 BEV "
    "和后端 SCAN 安全约束为准；累计语义标签不作为本轮自主决策输入。"
)


def _has_panorama_road_paint_marker(image_jpeg):
    if isinstance(image_jpeg, (bytes, bytearray)):
        return False
    images = (
        [image_jpeg]
        if isinstance(image_jpeg, dict)
        else list(image_jpeg or [])
    )
    return any(
        isinstance(item, dict)
        and PANORAMA_ROAD_PAINT_LABEL_MARKER
        in str(item.get("label", ""))
        for item in images
    )


def prompt_with_panorama_road_paint_rule(prompt, image_jpeg):
    """Keep the road-paint interpretation invariant across VLM workflows."""
    text = str(prompt or "")
    if not _has_panorama_road_paint_marker(image_jpeg):
        return text
    if "全景叠加层解释（必须遵守）" in text:
        return text
    return text.rstrip() + PANORAMA_ROAD_PAINT_PROMPT_RULE


def query_json(
    args,
    prompt,
    image_jpeg,
    max_tokens=384,
    diagnostics=None,
    **kwargs
):
    """Send every VLM request with the panorama overlay interpretation rule."""
    return _query_vlm_json(
        args,
        prompt_with_panorama_road_paint_rule(prompt, image_jpeg),
        image_jpeg,
        max_tokens=max_tokens,
        diagnostics=diagnostics,
        **kwargs
    )


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def format_locked_target_description(result):
    """Format the locked target without assuming optional map fields exist."""
    if not isinstance(result, dict):
        return "target_source=unknown target_xyz=unavailable"

    def finite_vector(value, count):
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            return None
        try:
            parsed = tuple(
                float(item) for item in value[:count]
            )
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(math.isfinite(item) for item in parsed):
            return None
        return parsed

    parts = []
    source = str(result.get("target_source") or "").strip()
    if source:
        parts.append("target_source=%s" % source)

    target_xyz = finite_vector(
        result.get("target_xyz"),
        3,
    )
    if target_xyz is not None:
        parts.append(
            "target_xyz=[%s]"
            % ", ".join("%.3f" % value for value in target_xyz)
        )

    panorama_pixel = finite_vector(
        result.get("panorama_pixel"),
        2,
    )
    if panorama_pixel is not None:
        parts.append(
            "panorama_pixel=(%.0f,%.0f)" % panorama_pixel
        )

    front_pixel = finite_vector(result.get("pixel"), 2)
    if front_pixel is not None:
        parts.append("front_pixel=(%.0f,%.0f)" % front_pixel)

    if not target_xyz:
        parts.append("target_xyz=unavailable")
    return " ".join(parts)


def stabilize_candidate_robot_pose(
    anchor,
    current,
    *,
    stationary,
    pending_motion=False,
    translation_deadband_m=0.10,
    yaw_deadband_deg=3.0,
):
    """Freeze localization noise until motion is consecutively confirmed."""
    try:
        current_pose = tuple(float(value) for value in current[:3])
        translation_limit = max(
            0.0,
            float(translation_deadband_m),
        )
        yaw_limit = math.radians(
            max(0.0, float(yaw_deadband_deg))
        )
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(value) for value in current_pose):
        return None
    if pending_motion and anchor is not None and len(anchor) >= 3:
        try:
            pending_anchor = tuple(
                float(value) for value in anchor[:3]
            )
        except (TypeError, ValueError):
            pending_anchor = ()
        if (
            len(pending_anchor) == 3
            and all(
                math.isfinite(value)
                for value in pending_anchor
            )
        ):
            return pending_anchor
    if (
        not stationary
        or anchor is None
        or len(anchor) < 3
    ):
        return current_pose
    try:
        anchor_pose = tuple(float(value) for value in anchor[:3])
    except (TypeError, ValueError):
        return current_pose
    if not all(math.isfinite(value) for value in anchor_pose):
        return current_pose
    translation_delta = math.hypot(
        current_pose[0] - anchor_pose[0],
        current_pose[1] - anchor_pose[1],
    )
    yaw_delta = abs(
        wrap_angle(current_pose[2] - anchor_pose[2])
    )
    if (
        translation_delta <= translation_limit
        and yaw_delta <= yaw_limit
    ):
        return anchor_pose
    return current_pose


def filter_world_candidates_by_panorama_road_mask(
    candidates,
    road_mask,
    geometric_meta,
    *,
    required=False,
):
    """Keep global candidates whose centers lie on the green road paint."""
    summary = {
        "enabled": bool(road_mask is not None or required),
        "available": bool(
            isinstance(road_mask, np.ndarray)
            and road_mask.ndim == 2
            and road_mask.size
            and isinstance(geometric_meta, dict)
        ),
        "checked_count": 0,
        "kept_count": 0,
        "rejected_count": 0,
        "reason": "",
    }
    checked = [
        dict(item)
        for item in (candidates or [])
        if isinstance(item, dict)
    ]
    summary["checked_count"] = len(checked)
    if not summary["enabled"]:
        summary["kept_count"] = len(checked)
        summary["reason"] = "road_mask_unavailable"
        return checked, summary
    if not summary["available"]:
        summary["rejected_count"] = len(checked)
        summary["reason"] = (
            "required_road_mask_unavailable"
            if required
            else "road_mask_or_meta_invalid"
        )
        return [], summary
    mask = np.asarray(road_mask, dtype=bool)
    height, width = mask.shape[:2]
    try:
        center_x = float(geometric_meta["center_x"])
        center_y = float(geometric_meta["center_y"])
        view_range = float(geometric_meta["view_range_m"])
    except (KeyError, TypeError, ValueError):
        summary["available"] = False
        summary["rejected_count"] = len(checked)
        summary["reason"] = "geometric_meta_invalid"
        return [], summary
    if not (
        math.isfinite(center_x)
        and math.isfinite(center_y)
        and math.isfinite(view_range)
        and view_range > 0.0
    ):
        summary["available"] = False
        summary["rejected_count"] = len(checked)
        summary["reason"] = "geometric_meta_invalid"
        return [], summary
    kept = []
    for item in checked:
        try:
            world_x = float(item["world_x"])
            world_y = float(item["world_y"])
        except (KeyError, TypeError, ValueError):
            continue
        norm_x = 0.5 + (world_x - center_x) / view_range
        norm_y = 0.5 - (world_y - center_y) / view_range
        if not (
            0.0 <= norm_x <= 1.0
            and 0.0 <= norm_y <= 1.0
        ):
            continue
        col = int(round(norm_x * float(width - 1)))
        row = int(round(norm_y * float(height - 1)))
        if bool(mask[row, col]):
            kept.append(item)
    summary["kept_count"] = len(kept)
    summary["rejected_count"] = len(checked) - len(kept)
    summary["reason"] = (
        "" if kept or not checked else "all_candidates_off_road"
    )
    return kept, summary


def decision_requests_rotation(decision):
    """Return whether a VLM decision would end in an in-place rotation."""
    if not isinstance(decision, dict):
        return False
    action = str(decision.get("action", "none")).strip().lower()
    if action in {
        "stop",
        "complete",
        "arrived",
        "mission_complete",
        "backup",
        "reverse",
        "back",
    }:
        return False
    mission_complete = decision.get("mission_complete", False)
    if isinstance(mission_complete, str):
        mission_complete = mission_complete.strip().lower() in (
            "1",
            "true",
            "yes",
        )
    if bool(mission_complete):
        return False
    if action in {
        "rotate",
        "turn",
        "look_around",
        "look-around",
    }:
        return True
    walkable = decision.get("walkable", False)
    if isinstance(walkable, str):
        walkable = walkable.strip().lower() in (
            "1",
            "true",
            "yes",
        )
    return not bool(walkable)


def format_agent_rotation_policy_prompt(policy):
    """Describe the consecutive-rotation budget to the navigation Agent."""
    count = int(policy.get("consecutive_rotations", 0))
    max_count = max(1, int(policy.get("max_consecutive_rotations", 1)))
    degrees = float(policy.get("consecutive_rotation_deg", 0.0))
    max_degrees = max(
        1.0,
        float(policy.get("max_consecutive_rotation_deg", 120.0)),
    )
    exhausted = bool(policy.get("rotation_exhausted", False))
    text = (
        "\n当前位置的探索动作约束：全景相机已经提供完整 360 度视野，"
        "原地旋转只能调整机械狗朝向，不能扩大当前全景覆盖范围，也不会"
        "让此前不可见的区域自动出现。当前位置已连续自动旋转 %d/%d 次，"
        "累计 %+.0f°，程序上限为 %.0f°。"
        % (count, max_count, degrees, max_degrees)
    )
    if exhausted:
        return text + (
            "旋转额度已经用完，本轮禁止返回 action=rotate、turn、"
            "look_around 或任何未转向的 walkable=false 理由。即使全景中"
            "暂时没有目标，也必须从当前几何全局 BEV 的未访问可通行路面"
            "选择一个能离开当前位置的探索点，或从 P# 选择安全候选；"
            "只有后方需要腾出空间时才允许 backup。不要继续原地寻找，"
            "必须通过移动进入新的区域后再重新观察。\n"
        )
    return text + (
        "如果全景没有目标但几何地图仍有未探索的可通行区域，应直接选择"
        "探索点移动，不要用旋转代替移动。旋转仅用于对准下一段道路。\n"
    )


def format_agent_geometric_selection_rules():
    """Return the fixed geometric-map selection rules for the Agent."""
    rule = (
        "自主导航固定使用几何地图选点。未完成目标且需要移动时，优先从 "
        "IMAGE 3 PANORAMA 的半透明绿色道路层选择一个清晰、位于道路"
        "内部且能推进目标的自由点，返回 route_source=\"panorama_road\"、"
        "panorama_x 和 panorama_y。panorama_x/y 以整张等距柱状全景为"
        "坐标范围：左上(0,0)、右下(1,1)，x 向右增大、y 向下增大；选点"
        "必须落在绿色道路区域内部，不要只选道路边缘。程序会用相机"
        "标定把该像素射线与地面相交，精确换算到机器人坐标和固定世界"
        "坐标，再映射到几何全局 BEV 并执行连通性与障碍净空检查；全局"
        " A* 优先提供引导路径，累计图暂时不完整时交给 SCAN 最终规划。"
        "若当前已探索区域内未发现目标，应优先考虑几何图中的橙色菱形 "
        "F#。F# 是从几何全局 BEV 的可通行区与未知区边界生成的前沿"
        "探索点，程序已经检查其机器人连通性、道路净空和分支间隔；"
        "选择时返回 route_source=\"frontier\"、candidate_id=\"F#\"，"
        "程序会复用全局 A* 和 SCAN 路径执行。若没有合适 F#，也可以"
        "直接在 "
        "IMAGE 2 GEOMETRIC GLOBAL BEV 的浅灰色机器人连通道路内部选点，"
        "返回 route_source=\"geometric\" 以及方形地图边框内的 "
        "geometric_x、geometric_y。青色圆 P# 只是当前局部融合 BEV "
        "候选的跨图核对标记，不得把 "
        "route_source=\"panorama\" 作为常规离散候选目标。只有全景绿色"
        "路面、F# 和几何自由点都没有可安全移动的选择时，才返回 "
        "rotate 或 backup。"
    )
    candidate_json = (
        '{"walkable":true,"route_source":"panorama_road",'
        '"panorama_x":0.52,"panorama_y":0.64,"action":"none",'
        '"backup_required":false,"mission_complete":false,'
        '"confidence":0.8,"reason":"20字内中文原因"}'
    )
    output_note = (
        "固定使用几何地图选点：优先返回 route_source=panorama_road 及"
        "绿色路面内的 panorama_x/panorama_y。当前已探索区域没有目标时，"
        "探索新未知区域可返回 route_source=frontier 和 candidate_id=\"F#\"。"
        "也可直接返回 "
        "route_source=geometric 和方形图框内的 geometric_x/geometric_y。"
        "青色 P# 仅用于核对，不要作为常规离散候选目标；橙色 F# 才是"
        "允许选择的前沿点。不要返回世界坐标。"
    )
    return rule, candidate_json, output_note


def build_agent_candidate_fallback_prompt(
    prompt,
    validation_error,
    panorama_ids,
):
    """Override geometric selection for one validated candidate recovery."""
    return (
        prompt
        + "\n\n【安全候选恢复，临时覆盖本轮常规几何选点】"
        "模型连续两次未能给出通过安全校验的选点，最后错误为：%s。"
        "本轮临时改为从已验证候选中恢复，不再输出 "
        "route_source=geometric。"
        "当前可用的已验证全景候选 P#=%s。"
        "请结合当前全景和几何地图，从这些真实存在的 P# 候选里选择"
        "一个最有利于继续完成任务的方向，返回 "
        'route_source="panorama" 及 candidate_id。'
        "候选已经通过当前帧连通性、障碍净空和历史重复过滤；"
        "全局 A* 只用于优先规划路线，不应因累计图暂时缺路拒绝这些候选。"
        "不要自创编号或输出坐标。本轮只是临时恢复，下一轮会恢复固定的"
        "几何地图选点。只有确实没有可执行候选时才返回 rotate 或 backup。"
        "\n严格只输出 JSON，例如："
        '{"walkable":true,"route_source":"panorama",'
        '"candidate_id":1,"action":"none",'
        '"mission_complete":false,"confidence":0.7,'
        '"reason":"几何选点无效，改用已验证候选继续探索"}。'
        % (
            str(validation_error or "unknown")[:160],
            ",".join(map(str, panorama_ids)) or "无",
        )
    )


def select_exploration_route_decision(
    frontier_candidates,
    panorama_candidates,
    robot_pose=None,
    geometric_candidates=None,
):
    """Choose a safe unvisited route when rotation cannot continue."""
    robot_pose = robot_pose if robot_pose is not None else (0.0, 0.0, 0.0)
    try:
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (robot_x, robot_y, robot_yaw)
    ):
        return None
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    choices = []
    for source, preference, candidates in (
        ("frontier", 0.10, frontier_candidates),
        ("geometric", 0.08, geometric_candidates),
        ("panorama", 0.06, panorama_candidates),
    ):
        for item in candidates or []:
            if not isinstance(item, dict):
                continue
            if item.get("recent_visited_goal_repeat"):
                continue
            if source == "geometric":
                try:
                    geometric_x = float(item["bev_x"])
                    geometric_y = float(item["bev_y"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (
                    math.isfinite(geometric_x)
                    and math.isfinite(geometric_y)
                    and 0.0 <= geometric_x <= 1.0
                    and 0.0 <= geometric_y <= 1.0
                ):
                    continue
            else:
                try:
                    int(item["id"])
                except (KeyError, TypeError, ValueError):
                    continue
            try:
                if (
                    item.get("world_x") is not None
                    and item.get("world_y") is not None
                ):
                    dx = float(item["world_x"]) - robot_x
                    dy = float(item["world_y"]) - robot_y
                    forward = dx * cos_yaw + dy * sin_yaw
                    left = -dx * sin_yaw + dy * cos_yaw
                else:
                    forward = float(item["forward_m"])
                    left = float(item["left_m"])
            except (KeyError, TypeError, ValueError):
                continue
            radius = math.hypot(forward, left)
            if not math.isfinite(radius) or radius < 0.45:
                continue
            try:
                clearance = max(
                    0.0,
                    min(1.0, float(item.get("clearance_m", 0.0))),
                )
            except (TypeError, ValueError):
                clearance = 0.0
            heading_score = forward / radius
            range_score = min(1.0, radius / 4.0)
            score = (
                0.52 * heading_score
                + 0.23 * clearance
                + 0.15 * range_score
                + preference
            )
            choices.append((score, source, item, radius))
    if not choices:
        return None
    _, source, candidate, radius = max(
        choices,
        key=lambda item: (
            item[0],
            item[3],
            int(item[2].get("id", 0) or 0),
        ),
    )
    decision = {
        "walkable": True,
        "route_source": source,
        "action": "none",
        "backup_required": False,
        "mission_complete": False,
        "confidence": 0.65,
        "reason": "旋转已达到上限，改为安全前进探索",
        "rotation_limit_fallback": True,
        "fallback_range_m": round(radius, 3),
    }
    if source == "geometric":
        decision.update(
            {
                "geometric_x": round(float(candidate["bev_x"]), 6),
                "geometric_y": round(float(candidate["bev_y"]), 6),
            }
        )
    else:
        decision["candidate_id"] = int(candidate["id"])
    return decision


def build_agent_exploration_candidates(
    geometric_masks,
    geometric_meta,
    semantic_objects=None,
    spatial_memory=None,
    *,
    min_range_m=0.75,
    max_range_m=5.5,
    repeat_radius_m=1.0,
):
    """Generate safe non-history route points on the geometric global map.

    The normal VLM action loop can choose these points directly.  They are
    also a fail-closed fallback when the model tries another in-place turn
    after its rotation budget is exhausted.  Recent approved goals are
    supplied as temporary exclusion objects so the sampler prefers leaving
    the current explored area instead of oscillating between old targets.
    """
    if (
        not isinstance(geometric_masks, dict)
        or not isinstance(geometric_meta, dict)
    ):
        return []
    avoidance = [
        dict(item)
        for item in (semantic_objects or [])
        if isinstance(item, dict)
    ]
    for item in list(spatial_memory or [])[-16:]:
        if not isinstance(item, dict):
            continue
        try:
            world_x = float(item["world_x"])
            world_y = float(item["world_y"])
            world_z = float(item.get("world_z", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(
            math.isfinite(value)
            for value in (world_x, world_y, world_z)
        ):
            continue
        avoidance.append(
            {
                "label": "visited_goal_history",
                "world_xyz": [world_x, world_y, world_z],
            }
        )
    try:
        return build_hsgm_candidates(
            geometric_masks,
            geometric_meta,
            avoidance,
            min_range_m=max(0.75, float(min_range_m)),
            max_range_m=float(max_range_m),
            max_candidates=12,
            semantic_clearance_m=max(
                0.75,
                float(repeat_radius_m) + 0.10,
            ),
            candidate_spacing_m=0.85,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return []


def odometry_motion_active(
    distance_m,
    yaw_change_rad,
    span_s,
    currently_moving=False,
    *,
    start_linear_speed_mps=0.08,
    stop_linear_speed_mps=0.05,
    start_yaw_rate_radps=0.12,
    stop_yaw_rate_radps=0.08,
):
    """Classify real motion while ignoring stationary odometry jitter."""
    span = float(span_s)
    if not math.isfinite(span) or span <= 1e-6:
        return False
    linear_speed = abs(float(distance_m)) / span
    yaw_rate = abs(float(yaw_change_rad)) / span
    if not (math.isfinite(linear_speed) and math.isfinite(yaw_rate)):
        return False
    if currently_moving:
        return (
            linear_speed > float(stop_linear_speed_mps)
            or yaw_rate > float(stop_yaw_rate_radps)
        )
    return (
        linear_speed > float(start_linear_speed_mps)
        or yaw_rate > float(start_yaw_rate_radps)
    )


def odometry_sample_time_s(message, fallback_s):
    """Use the odometry sample stamp instead of callback execution time."""
    try:
        sample_time = stamp_ns(message.header.stamp) * 1e-9
    except (AttributeError, TypeError, ValueError):
        return float(fallback_s)
    if not math.isfinite(sample_time) or sample_time <= 0.0:
        return float(fallback_s)
    return sample_time


def yaw_from_quaternion(quaternion):
    return math.atan2(
        2.0
        * (
            quaternion.w * quaternion.z
            + quaternion.x * quaternion.y
        ),
        1.0
        - 2.0
        * (
            quaternion.y * quaternion.y
            + quaternion.z * quaternion.z
        ),
    )


def image_message_to_bgr(message):
    if message.encoding not in ("bgr8", "rgb8"):
        raise ValueError("unsupported image encoding %s" % message.encoding)
    row = np.frombuffer(message.data, dtype=np.uint8).reshape(
        message.height, message.step
    )
    image = row[:, : message.width * 3].reshape(
        message.height, message.width, 3
    )
    if message.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image.copy()


def pointcloud_xyz(message):
    """Read an XYZ PointCloud2 directly as a NumPy array."""
    fields = {
        field.name: (field.offset, field.datatype)
        for field in message.fields
    }
    if not all(
        name in fields and fields[name][1] == 7
        for name in ("x", "y", "z")
    ):
        return None
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [
                fields["x"][0],
                fields["y"][0],
                fields["z"][0],
            ],
            "itemsize": int(message.point_step),
        }
    )
    count = int(message.width) * int(message.height)
    if count <= 0:
        return np.empty((0, 3), dtype=np.float64)
    try:
        cloud = np.frombuffer(
            message.data,
            dtype=dtype,
            count=count,
        )
    except (TypeError, ValueError):
        return None
    points = np.column_stack(
        (cloud["x"], cloud["y"], cloud["z"])
    ).astype(np.float64, copy=False)
    return points[np.isfinite(points).all(axis=1)]


def bgr_to_image_message(image, header):
    message = Image()
    message.header = header
    message.height = int(image.shape[0])
    message.width = int(image.shape[1])
    message.encoding = "bgr8"
    message.is_bigendian = 0
    message.step = message.width * 3
    message.data = array(
        "B",
        np.ascontiguousarray(image).tobytes(),
    )
    return message


def resize_display_image(image, max_width):
    if max_width <= 0 or image.shape[1] <= max_width:
        return image
    scale = max_width / float(image.shape[1])
    return cv2.resize(
        image,
        (
            max_width,
            max(1, int(round(image.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )


def parse_object_detections(payload):
    detections = []
    objects = payload.get("objects", [])
    if not isinstance(objects, list):
        return detections
    for item in objects:
        if not isinstance(item, dict):
            continue
        label = str(item.get("class", "")).strip()
        box = item.get("bbox")
        if not label or not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x, y, width, height = (int(round(float(value))) for value in box)
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        detections.append(
            {
                "label": label,
                "confidence": max(0.0, min(1.0, confidence)),
                "bbox": (x, y, width, height),
            }
        )
    return detections


def draw_object_detections(image, detections):
    height, width = image.shape[:2]
    for detection in detections:
        x, y, box_width, box_height = detection["bbox"]
        x1 = max(0, min(width - 1, x))
        y1 = max(0, min(height - 1, y))
        x2 = max(0, min(width - 1, x + box_width))
        y2 = max(0, min(height - 1, y + box_height))
        if x2 <= x1 or y2 <= y1:
            continue
        label = detection["label"]
        color_index = sum(
            (index + 1) * ord(character)
            for index, character in enumerate(label)
        ) % 6
        color = (
            (0, 210, 0),
            (0, 165, 255),
            (255, 100, 80),
            (80, 100, 255),
            (255, 210, 0),
            (220, 80, 220),
        )[color_index]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        text = "%s %.2f" % (label, detection["confidence"])
        scale = 0.62
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        label_height = text_height + baseline + 8
        label_top = y1 - label_height if y1 >= label_height else y1
        label_bottom = min(height - 1, label_top + label_height)
        label_left = max(0, min(x1, width - text_width - 10))
        label_right = min(width - 1, label_left + text_width + 8)
        cv2.rectangle(
            image,
            (label_left, label_top),
            (label_right, label_bottom),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            image,
            text,
            (label_left + 4, min(height - 4, label_top + text_height + 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return image


def world_target_to_bev(target, robot_origin, robot_yaw, range_m):
    dx = float(target[0]) - float(robot_origin[0])
    dy = float(target[1]) - float(robot_origin[1])
    cos_yaw = math.cos(float(robot_yaw))
    sin_yaw = math.sin(float(robot_yaw))
    forward = dx * cos_yaw + dy * sin_yaw
    left = -dx * sin_yaw + dy * cos_yaw
    bev_x = 0.5 - left / float(range_m)
    bev_y = 0.5 - forward / float(range_m)
    return bev_x, bev_y, forward, left




class ObjectDetectionPoller:
    def __init__(self, url, interval=0.2, stale_after=0.8):
        self.url = url
        self.interval = interval
        self.stale_after = stale_after
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.detections = []
        self.updated_at = 0.0
        self.thread = threading.Thread(
            target=self._run, name="object-detection-poller", daemon=True
        )
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            try:
                with urlopen(self.url, timeout=0.8) as response:
                    payload = json.load(response)
                detections = parse_object_detections(payload)
                with self.lock:
                    self.detections = detections
                    self.updated_at = time.monotonic()
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def snapshot(self):
        with self.lock:
            if time.monotonic() - self.updated_at > self.stale_after:
                return []
            return list(self.detections)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)


def quaternion_matrix(quaternion):
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    scale = 2.0 / norm
    xx, yy, zz = x * x * scale, y * y * scale, z * z * scale
    xy, xz, yz = x * y * scale, x * z * scale, y * z * scale
    wx, wy, wz = w * x * scale, w * y * scale, w * z * scale
    return np.array(
        [
            [1.0 - yy - zz, xy - wz, xz + wy],
            [xy + wz, 1.0 - xx - zz, yz - wx],
            [xz - wy, yz + wx, 1.0 - xx - yy],
        ],
        dtype=np.float64,
    )


def apply_transform_to_xyz(points, transform):
    values = np.asarray(points, dtype=np.float64)
    rotation = quaternion_matrix(transform.rotation)
    translation = np.array(
        [
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
        ],
        dtype=np.float64,
    )
    return values @ rotation.T + translation


def annotate_query_image(image):
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for index in range(1, 10):
        x = int(width * index / 10.0)
        y = int(height * index / 10.0)
        cv2.line(annotated, (x, 0), (x, height), (205, 205, 205), 1)
        cv2.line(annotated, (0, y), (width, y), (205, 205, 205), 1)
    for index in range(10):
        x = int((width - 1) * index / 10.0)
        y = int((height - 1) * index / 10.0)
        cv2.putText(
            annotated,
            "%.1f" % (index / 10.0),
            (max(2, min(width - 42, x + 4)), 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 230, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "%.1f" % (index / 10.0),
            (4, min(height - 4, y + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 230, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def stamp_ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


def format_stamp(stamp):
    milliseconds = int(stamp.nanosec) // 1000000
    return time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(int(stamp.sec))
    ) + ".%03d" % milliseconds


def annotate_temporal_image(image, label, stamp, age_s):
    annotated = annotate_query_image(image)
    text = "%s  %s  age=%.2fs" % (
        label,
        format_stamp(stamp),
        age_s,
    )
    cv2.rectangle(
        annotated,
        (0, 0),
        (min(annotated.shape[1] - 1, 760), 34),
        (18, 18, 18),
        -1,
    )
    cv2.putText(
        annotated,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (40, 230, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


_CJK_FONT_CANDIDATES = (
    (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        2,
    ),
    (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        2,
    ),
    # DroidSansFallbackFull contains CJK glyphs but lacks a complete Latin
    # alphabet and digits.  Keep it only as the final fallback; using it
    # first turns "TRACK" and "95%" into tofu boxes beside the Chinese label.
    (
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        0,
    ),
)


def _load_cjk_label_font(font_size):
    """Load a font whose base face covers Chinese, Latin and digits."""
    from PIL import ImageFont

    for path, face_index in _CJK_FONT_CANDIDATES:
        if not os.path.isfile(path):
            continue
        try:
            return ImageFont.truetype(
                path,
                int(font_size),
                index=int(face_index),
            )
        except (OSError, TypeError, ValueError):
            continue
    raise OSError("no mixed-script label font")


def _draw_unicode_label(image, text, origin, color_bgr, font_size=18):
    """Draw a compact label with non-ASCII class names when Pillow is present."""
    height, width = image.shape[:2]
    x = max(2, min(width - 8, int(round(origin[0]))))
    y = max(2, min(height - 8, int(round(origin[1]))))
    try:
        from PIL import Image as PillowImage
        from PIL import ImageDraw

        font = _load_cjk_label_font(font_size)
        text_width, text_height = font.getsize(str(text))
        panel_width = min(width - x, int(text_width) + 14)
        panel_height = min(height - y, int(text_height) + 10)
        panel_rgb = PillowImage.new(
            "RGB",
            (panel_width, panel_height),
            (18, 18, 20),
        )
        draw = ImageDraw.Draw(panel_rgb)
        rgb = tuple(int(value) for value in reversed(color_bgr))
        draw.text((7, 4), str(text), font=font, fill=rgb)
        panel = np.asarray(panel_rgb)[:, :, ::-1]
        image[y:y + panel_height, x:x + panel_width] = panel
        cv2.rectangle(
            image,
            (x, y),
            (x + panel_width - 1, y + panel_height - 1),
            color_bgr,
            1,
            cv2.LINE_AA,
        )
        return image
    except Exception:
        fallback = str(text).encode(
            "ascii",
            errors="replace",
        ).decode("ascii")
        fallback = fallback.replace("?", "").strip() or "TARGET"
        cv2.putText(
            image,
            fallback[:38],
            (x + 4, min(height - 4, y + int(font_size))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.42, float(font_size) / 34.0),
            color_bgr,
            2,
            cv2.LINE_AA,
        )
        return image


def annotate_panorama_for_vlm(
    image,
    stamp,
    age_s,
    candidates=None,
    selected_candidate=None,
    candidate_label_prefix="",
    target_boxes=None,
    road_mask=None,
    road_overlay_opacity=0.38,
):
    annotated = (
        apply_road_mask_overlay(
            image,
            road_mask,
            color_bgr=ROAD_OVERLAY_BGR,
            opacity=road_overlay_opacity,
        )
        if road_mask is not None
        else image.copy()
    )
    height, width = annotated.shape[:2]
    overlay = annotated.copy()
    for fraction in (0.25, 0.5, 0.75):
        x = int(round(fraction * (width - 1)))
        cv2.line(
            overlay,
            (x, 0),
            (x, height - 1),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    annotated = cv2.addWeighted(annotated, 0.86, overlay, 0.14, 0.0)
    bar_height = max(32, min(52, height // 12))
    cv2.rectangle(
        annotated,
        (0, 0),
        (width - 1, bar_height),
        (18, 18, 20),
        -1,
    )
    banner = (
        "360 PANORAMA %s age=%.2fs | CENTER=FORWARD | "
        "25%%=LEFT | 75%%=RIGHT | EDGES=REAR"
        % (format_stamp(stamp), age_s)
    )
    cv2.putText(
        annotated,
        banner[:118],
        (10, max(20, bar_height - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.42, min(0.62, width / 2500.0)),
        (40, 230, 255),
        2,
        cv2.LINE_AA,
    )
    label_y = min(height - 12, bar_height + 24)
    for fraction, text in (
        (0.01, "REAR"),
        (0.25, "LEFT 90"),
        (0.50, "FRONT"),
        (0.75, "RIGHT 90"),
        (0.91, "REAR"),
    ):
        x = int(round(fraction * (width - 1)))
        cv2.putText(
            annotated,
            text,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (250, 250, 250),
            2,
            cv2.LINE_AA,
        )
    for target in target_boxes or []:
        if not isinstance(target, dict):
            continue
        bbox = target.get(
            "bbox_norm",
            target.get("bbox"),
        )
        try:
            left, top, right, bottom = (
                float(value) for value in bbox
            )
        except (TypeError, ValueError):
            continue
        if not all(
            math.isfinite(value)
            for value in (left, top, right, bottom)
        ):
            continue
        if right <= left or bottom <= top:
            continue
        x1 = int(round(min(1.0, max(0.0, left)) * (width - 1)))
        y1 = int(round(min(1.0, max(0.0, top)) * (height - 1)))
        x2 = int(round(min(1.0, max(0.0, right)) * (width - 1)))
        y2 = int(round(min(1.0, max(0.0, bottom)) * (height - 1)))
        if x2 <= x1 or y2 <= y1:
            continue
        color = (
            (40, 225, 80)
            if target.get("tracked", False)
            else (35, 190, 255)
        )
        thickness = 3 if width >= 900 else 2
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (15, 15, 18),
            thickness + 3,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
            cv2.LINE_AA,
        )
        center_x = (x1 + x2) // 2
        cv2.drawMarker(
            annotated,
            (center_x, y2),
            color,
            cv2.MARKER_CROSS,
            max(12, min(24, width // 60)),
            thickness,
            cv2.LINE_AA,
        )
        label = str(
            target.get(
                "label",
                target.get("class", "target"),
            )
        )[:32]
        confidence = max(
            0.0,
            min(1.0, float(target.get("confidence", 0.0))),
        )
        prefix = "TRACK" if target.get("tracked", False) else "TARGET"
        text = "%s: %s %.0f%%" % (
            prefix,
            label,
            confidence * 100.0,
        )
        label_y = (
            y1 - 8
            if y1 > bar_height + 30
            else min(height - 30, y2 + 8)
        )
        _draw_unicode_label(
            annotated,
            text,
            (
                max(8, min(width - 260, x1)),
                max(bar_height + 4, label_y),
            ),
            color,
            font_size=max(16, min(22, width // 58)),
        )
    if candidates or selected_candidate:
        annotated = annotate_panorama_candidates(
            annotated,
            candidates,
            selected_candidate=selected_candidate,
        )
    return annotated


def annotate_hsgm_candidate_prefixes(
    image,
    candidates,
    prefix="P",
    marker_style="circle",
):
    """Draw distinguishable P#/F# IDs in the VLM geometry image."""
    if image is None:
        return image
    annotated = image.copy()
    for candidate in candidates or []:
        try:
            u = int(candidate["canvas_u"])
            v = int(candidate["canvas_v"])
            candidate_id = int(candidate["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if marker_style == "diamond":
            radius = 10
            marker = np.array(
                [
                    [u, v - radius],
                    [u + radius, v],
                    [u, v + radius],
                    [u - radius, v],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(
                annotated,
                marker,
                (0, 135, 255),
                cv2.LINE_AA,
            )
            cv2.polylines(
                annotated,
                [marker],
                True,
                (18, 20, 24),
                2,
                cv2.LINE_AA,
            )
        else:
            radius = 9
            cv2.circle(
                annotated,
                (u, v),
                radius,
                (18, 20, 24),
                2,
                cv2.LINE_AA,
            )
            cv2.circle(
                annotated,
                (u, v),
                radius - 1,
                (255, 225, 30),
                -1,
                cv2.LINE_AA,
            )
        text = "%s%d" % (prefix, candidate_id)
        scale = 0.22 if len(text) > 2 else 0.27
        size = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            1,
        )[0]
        cv2.putText(
            annotated,
            text,
            (
                u - size[0] // 2,
                v + size[1] // 2,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (18, 20, 24),
            1,
            cv2.LINE_AA,
        )
    return annotated


def parse_agent_candidate_choice(decision):
    """Return a normalized (route_source, candidate_id) Agent choice."""
    if not isinstance(decision, dict):
        return "", None
    raw_source = decision.get(
        "route_source",
        decision.get(
            "map_source",
            decision.get("candidate_source", ""),
        ),
    )
    source = str(raw_source or "").strip().lower()
    source = re.sub(r"[^a-z]+", "_", source).strip("_")
    if source in {
        "frontier",
        "frontier_point",
        "frontier_candidate",
        "geometric_frontier",
        "exploration_frontier",
    }:
        source = "frontier"
    elif source in {
        "panorama",
        "panoramic",
        "pano",
        "pano_candidates",
        "panorama_candidates",
        "fused",
        "fused_local_bev",
        "local",
        "local_bev",
    }:
        source = "panorama"
    elif source in {
        "panorama_road",
        "panorama_road_point",
        "panorama_free",
        "panorama_free_point",
        "pano_road",
        "pano_road_point",
        "green_road",
        "green_road_point",
        "road_point",
    }:
        source = "panorama_road"
    elif source in {
        "geometric",
        "geometry",
        "geometric_bev",
        "geometric_global",
        "geometric_global_bev",
        "global_geometric",
        "global_geometric_bev",
        "map_click",
        "free_point",
    }:
        source = "geometric"
    else:
        source = ""

    raw_id = decision.get("candidate_id")
    candidate_id = None
    if isinstance(raw_id, (int, float)):
        if math.isfinite(float(raw_id)):
            candidate_id = int(raw_id)
    elif raw_id is not None:
        compact = (
            str(raw_id)
            .strip()
            .upper()
            .replace("#", "")
            .replace(" ", "")
        )
        match = re.fullmatch(
            r"(?:(P|PANO|PANORAMA|FUSED|F|FRONTIER)[:/_-]?)?(\d+)",
            compact,
        )
        if match:
            prefix, digits = match.groups()
            prefix_source = ""
            if prefix in {"F", "FRONTIER"}:
                prefix_source = "frontier"
            elif prefix in {"P", "PANO", "PANORAMA", "FUSED"}:
                prefix_source = "panorama"
            if source and prefix_source and source != prefix_source:
                return "", int(digits)
            if prefix_source and not source:
                source = prefix_source
            candidate_id = int(digits)
        else:
            try:
                candidate_id = int(compact)
            except ValueError:
                candidate_id = None
    if source in ("geometric", "panorama_road"):
        candidate_id = None
    return source, candidate_id


def parse_agent_geometric_point(decision):
    """Parse a point normalized inside the Geometric Global BEV map."""
    if not isinstance(decision, dict):
        return None, "invalid_geometric_decision"
    raw_point = decision.get("geometric_point")
    raw_x = None
    raw_y = None
    if isinstance(raw_point, dict):
        raw_x = raw_point.get("x")
        raw_y = raw_point.get("y")
    if raw_x is None:
        for key in (
            "geometric_x",
            "geometry_x",
            "map_x",
            "bev_x",
        ):
            if key in decision:
                raw_x = decision[key]
                break
    if raw_y is None:
        for key in (
            "geometric_y",
            "geometry_y",
            "map_y",
            "bev_y",
        ):
            if key in decision:
                raw_y = decision[key]
                break
    if raw_x is None or raw_y is None:
        return None, "missing_geometric_x_or_y"
    try:
        norm_x = float(raw_x)
        norm_y = float(raw_y)
    except (TypeError, ValueError):
        return None, "invalid_geometric_coordinates"
    if not (
        math.isfinite(norm_x)
        and math.isfinite(norm_y)
        and 0.0 <= norm_x <= 1.0
        and 0.0 <= norm_y <= 1.0
    ):
        return None, "geometric_coordinates_out_of_map"
    return (norm_x, norm_y), ""


def parse_agent_panorama_road_point(decision):
    """Parse one point normalized over the complete equirectangular image."""
    if not isinstance(decision, dict):
        return None, "invalid_panorama_road_decision"
    raw_point = decision.get(
        "panorama_road_point",
        decision.get("panorama_point"),
    )
    raw_x = None
    raw_y = None
    if isinstance(raw_point, (list, tuple)) and len(raw_point) >= 2:
        raw_x, raw_y = raw_point[0], raw_point[1]
    elif isinstance(raw_point, dict):
        raw_x = raw_point.get("x", raw_point.get("u"))
        raw_y = raw_point.get("y", raw_point.get("v"))
    if raw_x is None:
        for key in (
            "panorama_x",
            "pano_x",
            "panorama_u",
            "pano_u",
        ):
            if key in decision:
                raw_x = decision[key]
                break
    if raw_y is None:
        for key in (
            "panorama_y",
            "pano_y",
            "panorama_v",
            "pano_v",
        ):
            if key in decision:
                raw_y = decision[key]
                break
    if raw_x is None or raw_y is None:
        return None, "missing_panorama_x_or_y"
    try:
        norm_x = float(raw_x)
        norm_y = float(raw_y)
    except (TypeError, ValueError):
        return None, "invalid_panorama_coordinates"
    if not (
        math.isfinite(norm_x)
        and math.isfinite(norm_y)
        and 0.0 <= norm_x <= 1.0
        and 0.0 <= norm_y <= 1.0
    ):
        return None, "panorama_coordinates_out_of_image"
    return (norm_x, norm_y), ""


def snap_panorama_point_to_mask(
    mask,
    u_norm,
    v_norm,
    *,
    max_snap_norm=0.018,
):
    """Snap a VLM-selected panorama pixel to nearby painted road pixels.

    The search radius is deliberately small and expressed in normalized image
    units.  It absorbs model coordinate quantization without allowing a point
    to jump to a different road or over an obstacle.
    """
    if mask is None:
        return None, {
            "available": False,
            "reason": "panorama_road_mask_unavailable",
        }
    array = np.asarray(mask)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 2:
        return None, {
            "available": False,
            "reason": "panorama_road_mask_invalid",
        }
    try:
        u_value = float(u_norm)
        v_value = float(v_norm)
        snap = float(max_snap_norm)
    except (TypeError, ValueError):
        return None, {
            "available": False,
            "reason": "panorama_point_invalid",
        }
    if (
        not math.isfinite(u_value)
        or not math.isfinite(v_value)
        or not math.isfinite(snap)
        or not 0.0 <= u_value <= 1.0
        or not 0.0 <= v_value <= 1.0
        or snap < 0.0
    ):
        return None, {
            "available": False,
            "reason": "panorama_point_invalid",
        }
    height, width = array.shape[:2]
    u = int(round(u_value * float(width - 1)))
    v = int(round(v_value * float(height - 1)))
    if bool(array[v, u]):
        return [u_value, v_value], {
            "available": True,
            "snapped": False,
            "snap_distance_px": 0.0,
            "snap_radius_px": 0,
        }
    radius = max(
        1,
        int(round(snap * float(min(width, height)))),
    )
    y0 = max(0, v - radius)
    y1 = min(height, v + radius + 1)
    x0 = max(0, u - radius)
    x1 = min(width, u + radius + 1)
    local = array[y0:y1, x0:x1].astype(np.bool_, copy=False)
    candidates = np.argwhere(local)
    if candidates.size == 0:
        return None, {
            "available": True,
            "snapped": False,
            "reason": "selected_point_not_on_panorama_road",
            "snap_radius_px": radius,
        }
    candidate_x = candidates[:, 1] + x0
    candidate_y = candidates[:, 0] + y0
    distance_sq = (
        (candidate_x - u) ** 2
        + (candidate_y - v) ** 2
    )
    best = int(np.argmin(distance_sq))
    snapped_x = int(candidate_x[best])
    snapped_y = int(candidate_y[best])
    distance_px = math.sqrt(float(distance_sq[best]))
    return [
        snapped_x / float(width - 1),
        snapped_y / float(height - 1),
    ], {
        "available": True,
        "snapped": True,
        "snap_distance_px": round(distance_px, 3),
        "snap_radius_px": radius,
        "snapped_panorama_x": round(
            snapped_x / float(width - 1),
            6,
        ),
        "snapped_panorama_y": round(
            snapped_y / float(height - 1),
            6,
        ),
    }


def geometric_decision_indicates_exploration(decision):
    """Return whether a VLM point is explicitly for finding an absent target."""
    if not isinstance(decision, dict):
        return False
    route_source = str(
        decision.get(
            "route_source",
            decision.get("map_source", ""),
        )
        or ""
    ).strip().lower()
    if "frontier" in route_source:
        return True
    visible = decision.get(
        "target_visible_in_panorama",
        decision.get("target_visible"),
    )
    if isinstance(visible, bool):
        if visible is False:
            return True
    elif isinstance(visible, str):
        normalized_visible = visible.strip().lower()
        if normalized_visible in ("false", "no", "0", "不可见", "未看到"):
            return True
    kind = str(
        decision.get(
            "selection_kind",
            decision.get("decision_kind", ""),
        )
        or ""
    ).strip().lower()
    if kind in (
        "exploration",
        "explore",
        "search",
        "explore_search",
    ):
        return True
    reason = str(decision.get("reason", "") or "")
    return any(
        marker in reason
        for marker in (
            "当前全景未发现",
            "当前全景未找到",
            "全景中没有找到",
            "全景中未看到",
            "目标不可见",
            "看不见目标",
        )
    )


def plan_agent_candidate_global_route(
    candidate,
    geometric_masks,
    geometric_meta,
    robot_radius_m=0.12,
    allow_fallback=False,
):
    """Attach a global BEV route when the historical map connects the point.

    Candidate points have already passed their current-frame local geometry
    checks.  The cumulative Geometric Global BEV can temporarily omit a
    connection that the local map and cameras confirm, so its A* result is a
    route preference rather than a second hard safety veto.
    """
    if (
        not isinstance(candidate, dict)
        or not isinstance(geometric_masks, dict)
        or not isinstance(geometric_meta, dict)
    ):
        return None, "geometric_global_planner_unavailable"
    try:
        road_mask = (
            np.asarray(
                geometric_masks["walkable"],
                dtype=np.float32,
            )
            > 0
        )
        obstacle_mask = (
            np.asarray(
                geometric_masks["obstacle"],
                dtype=np.float32,
            )
            > 0
        )
        unknown_mask = (
            np.asarray(
                geometric_masks.get(
                    "unknown",
                    np.zeros_like(road_mask),
                ),
                dtype=np.float32,
            )
            > 0
        )
        resolution = float(
            geometric_meta["view_range_m"]
        ) / float(road_mask.shape[0])
        origin = (
            float(geometric_meta["center_x"])
            - float(geometric_meta["view_range_m"]) / 2.0,
            float(geometric_meta["center_y"])
            - float(geometric_meta["view_range_m"]) / 2.0,
        )
        points, waypoints, message = plan_bev_path(
            np.flipud(road_mask).astype(np.float32),
            np.flipud(obstacle_mask).astype(np.float32),
            0.5,
            0.5,
            resolution,
            origin,
            (
                float(geometric_meta["robot_x"]),
                float(geometric_meta["robot_y"]),
            ),
            (
                float(candidate["world_x"]),
                float(candidate["world_y"]),
            ),
            robot_radius_m=float(robot_radius_m),
            unknown=np.flipud(unknown_mask).astype(np.float32),
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        ZeroDivisionError,
    ) as exc:
        return None, "BEV 全局 A* 参数无效: %s" % exc
    if points is None or waypoints is None:
        error = "BEV A* 未找到可行路径: %s" % message
        if not allow_fallback:
            return None, error
        try:
            world_x = float(candidate["world_x"])
            world_y = float(candidate["world_y"])
        except (KeyError, TypeError, ValueError):
            return None, error
        if not (
            math.isfinite(world_x)
            and math.isfinite(world_y)
        ):
            return None, error
        try:
            robot_x = float(geometric_meta["robot_x"])
            robot_y = float(geometric_meta["robot_y"])
            direct_length_m = math.hypot(
                world_x - robot_x,
                world_y - robot_y,
            )
        except (KeyError, TypeError, ValueError):
            direct_length_m = 0.0
        planned = dict(candidate)
        planned["global_plan_waypoints"] = [
            [
                round(world_x, 4),
                round(world_y, 4),
            ]
        ]
        planned["global_plan_points"] = 2
        planned["global_plan_waypoint_count"] = 1
        planned["global_plan_length_m"] = round(
            max(0.0, direct_length_m),
            3,
        )
        planned["global_plan_source"] = (
            "scan_local_planner_fallback"
        )
        planned["global_plan_message"] = (
            "全局历史 BEV 暂未连通目标，改由 SCAN 局部规划：%s"
            % message
        )
        planned["global_route_fallback"] = True
        planned["global_route_failure"] = error
        return planned, ""
    planned = dict(candidate)
    planned["global_plan_waypoints"] = [
        [
            round(float(point[0]), 4),
            round(float(point[1]), 4),
        ]
        for point in waypoints
    ]
    planned["global_plan_points"] = len(points)
    planned["global_plan_waypoint_count"] = len(waypoints)
    length_m = 0.0
    for index in range(1, len(points)):
        length_m += math.hypot(
            float(points[index][0])
            - float(points[index - 1][0]),
            float(points[index][1])
            - float(points[index - 1][1]),
        )
    planned["global_plan_length_m"] = round(length_m, 3)
    planned["global_plan_message"] = str(message)
    planned["global_plan_source"] = "bev_geometric_astar"
    planned["global_route_fallback"] = False
    return planned, ""


def geometric_candidate_range_m(candidate, robot_pose=None):
    """Return a candidate's horizontal range from the robot when available."""
    if not isinstance(candidate, dict):
        return None
    if robot_pose is not None:
        try:
            distance = math.hypot(
                float(candidate["world_x"])
                - float(robot_pose[0]),
                float(candidate["world_y"])
                - float(robot_pose[1]),
            )
            if math.isfinite(distance):
                return distance
        except (KeyError, TypeError, ValueError, IndexError):
            pass
    for key in ("target_distance_m", "radius_m"):
        try:
            distance = float(candidate[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(distance):
            return distance
    try:
        distance = math.hypot(
            float(candidate["forward_m"]),
            float(candidate["left_m"]),
        )
    except (KeyError, TypeError, ValueError):
        return None
    return distance if math.isfinite(distance) else None


def candidate_global_plan_payload(candidate):
    """Convert A* fields stored on a candidate into the goal payload."""
    if not isinstance(candidate, dict):
        return None
    waypoints = candidate.get("global_plan_waypoints") or []
    if not waypoints:
        return None
    return {
        "source": str(
            candidate.get(
                "global_plan_source",
                "bev_geometric_astar",
            )
            or "bev_geometric_astar"
        ),
        "points": int(candidate.get("global_plan_points", 0)),
        "waypoints": int(
            candidate.get("global_plan_waypoint_count", 0)
        ),
        "length_m": float(
            candidate.get("global_plan_length_m", 0.0)
        ),
        "message": str(candidate.get("global_plan_message", "")),
        "waypoint_xy": list(waypoints),
        "fallback": bool(
            candidate.get("global_route_fallback", False)
        ),
    }


def validate_agent_selection_decision(
    decision,
    frontier_candidates,
    panorama_candidates,
    geometric_masks,
    geometric_meta,
    semantic_objects,
    *,
    min_geometric_range_m=0.35,
    max_geometric_range_m=5.5,
    geometric_clearance_m=0.28,
    geometric_semantic_clearance_m=0.5,
    geometric_snap_max_m=0.0,
    global_robot_radius_m=0.12,
    allow_global_route_fallback=True,
    allow_validated_candidate=False,
    panorama_road_resolver=None,
):
    """Validate one Agent route choice before action/coordinate handling."""
    route_source, candidate_id = parse_agent_candidate_choice(decision)
    result = {
        "route_source": route_source,
        "candidate_id": candidate_id,
        "candidate": None,
        "error": "",
    }
    validated_candidate = bool(
        allow_validated_candidate
        and route_source == "panorama"
    )
    if (
        not validated_candidate
        and route_source not in (
            "geometric",
            "panorama_road",
            "frontier",
        )
    ):
        result["error"] = (
            "自主导航固定使用几何地图选点，禁止使用 route_source=%s；"
            "必须选择全景绿色道路映射点、几何地图可通行点或 F# 前沿点"
            % (route_source or "空")
        )
        return result
    if route_source in ("frontier", "panorama"):
        candidates = (
            frontier_candidates
            if route_source == "frontier"
            else panorama_candidates
        )
        valid_ids = {
            int(item["id"])
            for item in candidates or []
            if item.get("id") is not None
        }
        if candidate_id is None:
            result["error"] = "没有返回 candidate_id"
        elif int(candidate_id) not in valid_ids:
            result["error"] = (
                "%s 候选 candidate_id=%s 不存在"
                % (route_source, candidate_id)
            )
        else:
            candidate = next(
                dict(item)
                for item in candidates
                if int(item["id"]) == int(candidate_id)
            )
            if geometric_masks is not None and geometric_meta is not None:
                candidate, plan_error = (
                    plan_agent_candidate_global_route(
                        candidate,
                        geometric_masks,
                        geometric_meta,
                        robot_radius_m=global_robot_radius_m,
                        allow_fallback=(
                            allow_global_route_fallback
                        ),
                    )
                )
                if plan_error:
                    result["error"] = (
                        "bev_global_astar_failed:%s" % plan_error
                    )
                    return result
            result["candidate"] = candidate
        return result
    if route_source == "panorama_road":
        if not callable(panorama_road_resolver):
            result["error"] = "panorama_road_resolver_unavailable"
            return result
        candidate, error = panorama_road_resolver(decision)
        result["candidate"] = candidate
        result["error"] = str(error or "")
        return result
    if route_source == "geometric":
        point, error = parse_agent_geometric_point(decision)
        if error:
            result["error"] = error
            return result
        candidate, error = validate_hsgm_free_point(
            geometric_masks,
            geometric_meta,
            point[0],
            point[1],
            semantic_objects=semantic_objects,
            min_range_m=min_geometric_range_m,
            max_range_m=max_geometric_range_m,
            clearance_m=geometric_clearance_m,
            semantic_clearance_m=geometric_semantic_clearance_m,
            snap_max_distance_m=geometric_snap_max_m,
        )
        if candidate is not None and not error:
            candidate, plan_error = plan_agent_candidate_global_route(
                candidate,
                geometric_masks,
                geometric_meta,
                robot_radius_m=global_robot_radius_m,
                allow_fallback=allow_global_route_fallback,
            )
            if plan_error:
                error = "bev_global_astar_failed:%s" % plan_error
        result["candidate"] = candidate
        result["error"] = error
        return result
    result["error"] = (
        "没有返回合法的 route_source；必须是 panorama_road、"
        "geometric、frontier 或 panorama"
    )
    return result


def parse_panorama_target_detection(
    decision,
    image_width=None,
    image_height=None,
):
    """Normalize the VLM's optional detected object and panorama box."""
    if not isinstance(decision, dict):
        return None
    raw = None
    for key in (
        "detected_target",
        "target_detection",
        "detected_object",
    ):
        if key in decision:
            raw = decision[key]
            break
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return None

    label = str(
        raw.get(
            "label",
            raw.get("class", raw.get("name", "")),
        )
        or ""
    ).strip()
    if not label:
        return None
    label = " ".join(label.split())[:48]
    try:
        confidence = float(
            raw.get("confidence", raw.get("score", 0.0))
        )
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence):
        return None
    confidence = max(0.0, min(1.0, confidence))

    bbox = raw.get(
        "bbox_norm",
        raw.get("bbox_xyxy", raw.get("bbox")),
    )
    if isinstance(bbox, dict):
        left = bbox.get("left", bbox.get("x1"))
        top = bbox.get("top", bbox.get("y1"))
        right = bbox.get("right", bbox.get("x2"))
        bottom = bbox.get("bottom", bbox.get("y2"))
        bbox = [left, top, right, bottom]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        left, top, right, bottom = (
            float(value) for value in bbox
        )
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (left, top, right, bottom)
    ):
        return None
    if (
        max(left, top, right, bottom) > 1.0
        and image_width is not None
        and image_height is not None
    ):
        try:
            width = int(image_width)
            height = int(image_height)
        except (TypeError, ValueError):
            return None
        if width < 2 or height < 2:
            return None
        left /= float(width)
        right /= float(width)
        top /= float(height)
        bottom /= float(height)
    if any(
        value < -0.01 or value > 1.01
        for value in (left, top, right, bottom)
    ):
        return None
    left = min(1.0, max(0.0, left))
    top = min(1.0, max(0.0, top))
    right = min(1.0, max(0.0, right))
    bottom = min(1.0, max(0.0, bottom))
    if right - left < 0.005 or bottom - top < 0.005:
        return None
    detection = {
        "label": label,
        "confidence": round(confidence, 4),
        "bbox_norm": [
            round(left, 6),
            round(top, 6),
            round(right, 6),
            round(bottom, 6),
        ],
    }
    raw_distance = raw.get(
        "estimated_distance_m",
        raw.get("distance_to_robot_m"),
    )
    try:
        raw_distance = float(raw_distance)
    except (TypeError, ValueError):
        raw_distance = None
    if (
        raw_distance is not None
        and math.isfinite(raw_distance)
        and 0.05 <= raw_distance <= 50.0
    ):
        detection["estimated_distance_m"] = round(
            raw_distance,
            3,
        )
    return detection


def autonomous_target_completion_status(
    detected_target,
    *,
    near_distance_m=4.0,
    min_confidence=0.60,
):
    """Decide whether a panorama target is already safely observable."""
    summary = {
        "complete": False,
        "reason": "target_unavailable",
        "label": "",
        "confidence": 0.0,
        "distance_m": None,
        "distance_source": "",
    }
    if not isinstance(detected_target, dict):
        return summary
    label = str(detected_target.get("label", "") or "").strip()
    if not label:
        return summary
    try:
        confidence = float(detected_target.get("confidence", 0.0))
    except (TypeError, ValueError):
        return summary
    if not math.isfinite(confidence):
        return summary
    confidence = max(0.0, min(1.0, confidence))
    summary.update(
        {
            "label": label,
            "confidence": round(confidence, 4),
            "reason": "confidence_below_threshold",
        }
    )
    if confidence < float(min_confidence):
        return summary

    distance_m = None
    distance_source = ""
    for key, source in (
        ("estimated_distance_m", "estimated_distance"),
        ("detection_range_m", "detection_range"),
    ):
        try:
            value = float(detected_target.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and 0.05 <= value <= 50.0:
            distance_m = value
            distance_source = str(
                detected_target.get("distance_source") or source
            )
            break
    if distance_m is None:
        summary["reason"] = "distance_unavailable"
        return summary

    maximum = float(near_distance_m)
    summary.update(
        {
            "distance_m": round(distance_m, 3),
            "distance_source": distance_source,
        }
    )
    if not math.isfinite(maximum) or maximum <= 0.0:
        summary["reason"] = "invalid_observation_distance"
        return summary
    if distance_m > maximum + 1e-9:
        summary["reason"] = "target_outside_observation_distance"
        return summary
    summary.update(
        {
            "complete": True,
            "reason": "target_already_in_safe_observation_range",
        }
    )
    return summary


def parse_panorama_target_response(
    decision,
    requested_name,
    image_width=None,
    image_height=None,
):
    """Validate the VLM's response to a one-shot object search.

    A positive answer is accepted only when it has a matching, usable
    panorama box.  A negative answer is rejected when it also fabricates a
    detection box.  This keeps the search result fail-closed instead of
    turning contradictory model output into a navigation target.
    """
    if not isinstance(decision, dict):
        return None
    requested = " ".join(str(requested_name or "").split())[:64]
    if not requested:
        return None

    exists_value = decision.get(
        "object_exists",
        decision.get("exists"),
    )
    if isinstance(exists_value, bool):
        object_exists = exists_value
    elif isinstance(exists_value, (int, float)) and math.isfinite(
        float(exists_value)
    ) and float(exists_value) in (0.0, 1.0):
        object_exists = bool(exists_value)
    elif isinstance(exists_value, str):
        normalized = exists_value.strip().lower()
        if normalized in ("true", "yes", "1", "存在"):
            object_exists = True
        elif normalized in ("false", "no", "0", "不存在"):
            object_exists = False
        else:
            return None
    else:
        return None

    try:
        confidence = float(decision.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence):
        return None
    confidence = max(0.0, min(1.0, confidence))
    reason = " ".join(
        str(decision.get("reason", "") or "").split()
    )[:180]

    detection = parse_panorama_target_detection(
        decision,
        image_width=image_width,
        image_height=image_height,
    )
    if not object_exists:
        if detection is not None:
            return None
        return {
            "object_exists": False,
            "answer": "不存在",
            "object_name": requested,
            "confidence": round(confidence, 4),
            "reason": reason or "当前全景中没有看到所查询的对象",
            "detected_target": None,
        }

    if detection is None:
        return None
    expected_label = "".join(requested.split()).casefold()
    detected_label = "".join(
        detection["label"].split()
    ).casefold()
    if detected_label != expected_label:
        return None

    estimated_distance_m = None
    raw_detection = decision.get("detected_target")
    for container in (decision, raw_detection):
        if not isinstance(container, dict):
            continue
        raw_distance = container.get(
            "estimated_distance_m",
            container.get("distance_to_robot_m"),
        )
        if raw_distance is None:
            continue
        try:
            value = float(raw_distance)
        except (TypeError, ValueError):
            continue
        if (
            math.isfinite(value)
            and 0.05 <= value <= 50.0
        ):
            estimated_distance_m = round(value, 3)
            break
    if estimated_distance_m is not None:
        detection["estimated_distance_m"] = estimated_distance_m

    # Prefer the conservative value when both the response and the nested
    # detection carry a confidence score.
    detection["confidence"] = round(
        min(confidence, float(detection["confidence"])),
        4,
    )
    return {
        "object_exists": True,
        "answer": "存在",
        "object_name": requested,
        "confidence": detection["confidence"],
        "reason": reason or "当前全景中可见所查询的对象",
        "detected_target": detection,
    }


AUTONOMOUS_SEARCH_PREFIXES = (
    "请帮我寻找",
    "请帮我找到",
    "请帮我找",
    "帮我寻找",
    "帮我找到",
    "帮我找",
    "带我去",
    "带我到",
    "寻找一下",
    "找一下",
    "寻找",
    "查找",
    "找到",
    "靠近",
    "前往",
    "走到",
    "找",
)


def compact_semantic_label(value):
    """Normalize a short target label for exact instruction matching."""
    text = str(value or "").casefold()
    return "".join(character for character in text if character.isalnum())


def extract_autonomous_search_object(instruction):
    """Extract a single target name from a Chinese navigation instruction.

    This is intentionally conservative: compound instructions return an
    empty value so decomposition and their normal subtask workflow remain in
    control.  Only clear single-object commands such as 找到饮水机 or
    靠近有编号的椅子 trigger the dedicated high-resolution confirmation.
    """
    text = " ".join(str(instruction or "").split()).strip(
        " \t\r\n，。；;：:！!？?"
    )
    if not text:
        return ""
    target = ""
    for prefix in AUTONOMOUS_SEARCH_PREFIXES:
        if text.startswith(prefix):
            target = text[len(prefix):].strip(
                " \t\r\n，。；;：:！!？?"
            )
            break
    if not target:
        return ""
    for suffix in (
        "那里",
        "这里",
        "旁边",
        "附近",
        "所在位置",
        "的位置",
        "并靠近",
        "并前往",
        "并观察",
        "后停下",
    ):
        if target.endswith(suffix):
            target = target[:-len(suffix)].strip(
                " \t\r\n，。；;：:！!？?"
            )
    for prefix in (
        "一个",
        "一台",
        "一把",
        "一张",
        "那个",
        "这个",
    ):
        if target.startswith(prefix) and len(target) > len(prefix):
            target = target[len(prefix):]
            break
    normalized = compact_semantic_label(target)
    if not normalized or len(normalized) > 40:
        return ""
    if any(
        separator in target
        for separator in (
            "然后",
            "并且",
            "接着",
            "再去",
            "之后",
            "并",
        )
    ):
        return ""
    return " ".join(target.split())


def semantic_target_matches_instruction(target_label, requested_object):
    """Return whether a VLM target label names the requested object."""
    detected = compact_semantic_label(target_label)
    requested = compact_semantic_label(requested_object)
    if not detected or not requested:
        return False
    return (
        detected == requested
        or detected in requested
        or requested in detected
    )


SEMANTIC_OBJECT_VISUAL_GUIDANCE = (
    (
        ("饮水机", "waterdispenser", "watercooler"),
        "“饮水机”是固定供水设备，必须能看到定义性的出水结构：出水口/"
        "水龙头、接水凹槽或托盘、取水按键、状态灯，或顶部桶装水瓶。"
        "普通柜门、木门、冰箱、显示器、广告牌、垃圾桶即使外轮廓相似也"
        "不能报成饮水机。若有多个矩形候选，必须逐一检查结构特征，不能"
        "因为某个候选更靠中间或更大就选择它。",
    ),
    (
        ("冰箱", "refrigerator", "fridge"),
        "“冰箱”是带密封门、门把手和厚实箱体的制冷电器，不是普通储物柜；"
        "只有看到明确的冰箱门体、密封边或冷链外观时才可确认。",
    ),
    (
        ("椅子", "chair", "stool"),
        "“椅子”至少应具有座面、靠背或明显支撑腿；桌子、柜子和箱体"
        "不能仅因也是家具就报成椅子。带编号要求时编号也必须清晰可读。",
    ),
    (
        ("桌子", "table", "desk"),
        "“桌子”应具有水平桌面和支撑桌腿/桌架；柜子、抽屉和竖直门体"
        "不能仅因有平面就报成桌子。",
    ),
    (
        ("柜子", "cabinet", "cupboard"),
        "“柜子”应有成组柜门或抽屉及储物箱体，不能把饮水机、冰箱或"
        "房间门报成柜子。",
    ),
    (
        ("门", "door"),
        "“门”应位于门框内，具有门板、门缝或把手等建筑出入口结构；"
        "家具柜门不能直接当成房间门。",
    ),
    (
        ("垃圾桶", "trashbin", "garbagebin", "bin"),
        "“垃圾桶”应有敞口/投入口、桶身或脚踏/桶盖结构，不能把纸箱、"
        "柜子和座椅报成垃圾桶。",
    ),
    (
        ("显示器", "显示器屏幕", "monitor", "screen"),
        "“显示器”应具有完整屏幕、边框和底座/支架；黑色面板或标牌"
        "不能仅因像屏幕就被确认。",
    ),
    (
        ("洗手池", "水槽", "sink", "basin"),
        "“洗手池/水槽”应具有池盆、台面和排水/龙头结构，不是饮水机"
        "或普通桌面。",
    ),
    (
        ("瓶子", "塑料瓶", "bottle"),
        "“瓶子”应具有瓶身、收窄瓶颈和瓶盖，并能看出材质/颜色；"
        "杯子和细长支架不能报成瓶子。",
    ),
    (
        ("杯子", "水杯", "cup", "mug"),
        "“杯子”应具有杯口、容器壁和杯底，把手不是必须条件；"
        "瓶子、圆筒和灯罩不能仅因外形相近被确认。",
    ),
    (
        ("纸箱", "箱子", "纸盒", "box", "carton"),
        "“纸箱/箱子”应有箱体、折边或封口胶带；柜体、椅子和"
        "墙面矩形图案不能报成纸箱。",
    ),
    (
        ("植物", "绿植", "盆栽", "plant"),
        "“植物/盆栽”必须能看到叶片、枝干或植物主体及花盆，"
        "不能把瓶子或装饰摆件报成植物。",
    ),
)


def semantic_object_guidance(object_name):
    """Return class-specific visual checks for common everyday objects."""
    requested = compact_semantic_label(object_name)
    if not requested:
        return ""
    for aliases, guidance in SEMANTIC_OBJECT_VISUAL_GUIDANCE:
        if any(
            compact_semantic_label(alias) in requested
            or requested in compact_semantic_label(alias)
            for alias in aliases
        ):
            return guidance
    return (
        "必须依据该类别独有的可见结构、功能部件和整体用途确认对象，"
        "不能只凭颜色、近似矩形、位置或轮廓猜测；画面中若存在多个"
        "相似候选，应逐一比较定义性特征后选择真正符合指令的一个。"
    )


RETURN_TO_ORIGIN_ACCEPT_RADIUS_M = 1.8
_RETURN_TO_ORIGIN_END_TOKENS = (
    "起点",
    "出发点",
    "出发位置",
    "出发点附近",
    "开始位置",
    "一开始",
    "最初",
    "原点",
    "原地",
    "startingpoint",
    "startpoint",
    "startingarea",
    "initialposition",
    "initiallocation",
    "origin",
    "wherewestarted",
    "whereitstarted",
)
_RETURN_TO_ORIGIN_ACTION_TOKENS = (
    "回到",
    "返回",
    "回去",
    "原路",
    "反方向",
    "反向",
    "回溯",
    "return",
    "backto",
    "goback",
    "reverse",
    "traceback",
)


def _compact_policy_text(value):
    return "".join(str(value or "").lower().split())


def return_to_origin_request(subtask, instruction=""):
    """Return whether the active task asks the robot to return to its start."""
    if isinstance(subtask, dict):
        subtask_text = " ".join(
            (
                str(subtask.get("task", "")),
                str(subtask.get("success", "")),
            )
        )
    else:
        subtask_text = str(subtask or "")
    compact_subtask = _compact_policy_text(subtask_text)
    compact_instruction = _compact_policy_text(instruction)
    # For a decomposed task, the current subtask must itself identify the
    # original start.  This prevents an earlier "go to X" stage from being
    # treated as complete merely because a later stage returns to X.
    origin_text = compact_subtask or compact_instruction
    has_origin = any(
        token in origin_text
        for token in _RETURN_TO_ORIGIN_END_TOKENS
    )
    has_return_action = any(
        token in compact_subtask + compact_instruction
        for token in _RETURN_TO_ORIGIN_ACTION_TOKENS
    )
    return bool(has_origin and has_return_action)


def return_to_origin_subtask_context(
    subtask,
    instruction,
    index,
    task_count,
):
    """Let the final stage of a multi-stage route use the full return intent."""
    if (
        isinstance(subtask, dict)
        and task_count > 0
        and index + 1 >= task_count
        and return_to_origin_request("", instruction)
    ):
        context = dict(subtask)
        context["task"] = " ".join(
            (
                str(instruction or ""),
                str(subtask.get("task", "")),
            )
        )
        return context
    return subtask


def _pose_xy(value):
    try:
        x_value = float(value[0])
        y_value = float(value[1])
    except (IndexError, TypeError, ValueError):
        return None
    if not math.isfinite(x_value) or not math.isfinite(y_value):
        return None
    return x_value, y_value


def return_to_origin_completion_status(
    current_pose,
    subtask=None,
    instruction="",
    *,
    previous_mission_start_pose=None,
    session_start_pose=None,
    accept_radius_m=RETURN_TO_ORIGIN_ACCEPT_RADIUS_M,
):
    """Compare the robot with the most relevant earlier journey start."""
    summary = {
        "applicable": False,
        "reference_source": "",
        "reference_xy": [],
        "distance_m": None,
        "accept_radius_m": round(
            max(0.2, float(accept_radius_m)),
            3,
        ),
        "within_tolerance": False,
        "reason": "not_a_return_to_origin_task",
    }
    if not return_to_origin_request(subtask, instruction):
        return summary
    summary["applicable"] = True
    current_xy = _pose_xy(current_pose)
    reference_xy = None
    for source, pose in (
        ("previous_mission_start", previous_mission_start_pose),
        ("session_start", session_start_pose),
    ):
        reference_xy = _pose_xy(pose)
        if reference_xy is not None:
            summary["reference_source"] = source
            break
    if current_xy is None:
        summary["reason"] = "current_pose_unavailable"
        return summary
    if reference_xy is None:
        summary["reason"] = "journey_start_pose_unavailable"
        return summary
    distance = math.hypot(
        current_xy[0] - reference_xy[0],
        current_xy[1] - reference_xy[1],
    )
    radius = max(0.2, float(accept_radius_m))
    summary.update(
        {
            "reference_xy": [
                round(reference_xy[0], 4),
                round(reference_xy[1], 4),
            ],
            "distance_m": round(distance, 4),
            "within_tolerance": distance <= radius,
            "reason": (
                "within_return_start_tolerance"
                if distance <= radius
                else "outside_return_start_tolerance"
            ),
        }
    )
    return summary


def parse_instruction_decomposition(decision):
    """Normalize whether an instruction benefits from task decomposition."""
    if not isinstance(decision, dict):
        return {
            "decompose": False,
            "subtasks": [],
            "reason": "分解结果格式无效，改按完整指令直接执行",
        }

    flag_value = None
    for key in (
        "decompose",
        "needs_decomposition",
        "should_decompose",
        "requires_decomposition",
    ):
        if key in decision:
            flag_value = decision[key]
            break
    decompose_requested = None
    if isinstance(flag_value, bool):
        decompose_requested = flag_value
    elif isinstance(flag_value, (int, float)) and math.isfinite(
        float(flag_value)
    ):
        decompose_requested = bool(flag_value)
    elif flag_value is not None:
        normalized = str(flag_value).strip().lower()
        if normalized in {
            "true",
            "yes",
            "1",
            "需要",
            "是",
        }:
            decompose_requested = True
        elif normalized in {
            "false",
            "no",
            "0",
            "不需要",
            "否",
        }:
            decompose_requested = False

    raw_tasks = decision.get(
        "subtasks",
        decision.get("tasks", []),
    )
    tasks = []
    if isinstance(raw_tasks, list):
        for item in raw_tasks[:8]:
            if isinstance(item, dict):
                task = str(
                    item.get(
                        "task",
                        item.get("description", ""),
                    )
                ).strip()
                success = str(
                    item.get(
                        "success",
                        item.get("completion", ""),
                    )
                ).strip()
            else:
                task = str(item).strip()
                success = ""
            if not task:
                continue
            tasks.append(
                {
                    "id": len(tasks) + 1,
                    "task": task[:160],
                    "success": success[:120],
                }
            )

    reason = str(
        decision.get(
            "reason",
            decision.get("decomposition_reason", ""),
        )
    ).strip()[:120]
    if decompose_requested is False:
        return {
            "decompose": False,
            "subtasks": [],
            "reason": reason or "单一目标，不需要拆分",
        }
    if decompose_requested is True and len(tasks) < 2:
        return {
            "decompose": False,
            "subtasks": [],
            "reason": (
                reason
                or "未形成两个以上明确阶段，改按完整指令直接执行"
            ),
        }
    if len(tasks) >= 2:
        return {
            "decompose": True,
            "subtasks": tasks,
            "reason": reason or "包含多个可独立完成和验证的阶段",
        }
    return {
        "decompose": False,
        "subtasks": [],
        "reason": reason or "单一目标，不需要拆分",
    }


def fused_candidates_to_world(candidates, robot_pose):
    """Project fused-local candidate IDs into the world-aligned global frame."""
    if robot_pose is None:
        return []
    try:
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
    except (TypeError, ValueError):
        return []
    if not all(
        math.isfinite(value)
        for value in (robot_x, robot_y, robot_yaw)
    ):
        return []
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    world_candidates = []
    for item in candidates or []:
        try:
            candidate_id = int(item["id"])
            forward_m = float(item["forward_m"])
            left_m = float(item["left_m"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(forward_m)
            and math.isfinite(left_m)
        ):
            continue
        dx = forward_m * cos_yaw - left_m * sin_yaw
        dy = forward_m * sin_yaw + left_m * cos_yaw
        world_candidates.append(
            {
                "id": candidate_id,
                "world_x": round(robot_x + dx, 4),
                "world_y": round(robot_y + dy, 4),
                "world_z": 0.0,
                "forward_m": round(forward_m, 3),
                "left_m": round(left_m, 3),
                "radius_m": round(
                    math.hypot(forward_m, left_m),
                    3,
                ),
                "bearing_deg": round(
                    math.degrees(
                        math.atan2(left_m, forward_m)
                    ),
                    2,
                ),
                "sampling_sector": item.get("sampling_sector"),
                "candidate_source": str(
                    item.get(
                        "candidate_source",
                        "astra_kmeans",
                    )
                ),
            }
        )
    return world_candidates




def choose_safe_observation_candidate(
    candidates,
    robot_pose,
    target_world,
    *,
    standoff_m=1.10,
    min_target_clearance_m=None,
):
    """Choose a validated route candidate for safely observing a target.

    The target footprint is never used directly as an A* goal.  Instead, the
    ideal observation position is one standoff radius in front of the target
    on the robot-facing side, and the closest already validated, connected
    route candidate is selected.  When the target is beyond the local
    candidate horizon this naturally chooses the safe waypoint making the
    most useful progress toward it.
    """
    items = [
        dict(item)
        for item in (candidates or [])
        if isinstance(item, dict)
    ]
    try:
        reported_standoff = round(float(standoff_m), 3)
    except (TypeError, ValueError):
        reported_standoff = None
    summary = {
        "available": False,
        "reason": "no_candidates",
        "standoff_m": reported_standoff,
        "candidate_count": len(items),
        "selected_candidate_id": None,
        "target_distance_m": None,
        "ideal_observation_xyz": None,
    }
    if not items:
        return None, summary
    try:
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
        target_x, target_y = (
            float(target_world[0]),
            float(target_world[1]),
        )
        target_z = (
            float(target_world[2])
            if len(target_world) > 2
            else 0.0
        )
        standoff = float(standoff_m)
    except (IndexError, TypeError, ValueError):
        summary["reason"] = "invalid_pose_or_target"
        return None, summary
    if not all(
        math.isfinite(value)
        for value in (
            robot_x,
            robot_y,
            robot_yaw,
            target_x,
            target_y,
            target_z,
            standoff,
        )
    ) or standoff <= 0.0:
        summary["reason"] = "invalid_pose_or_target"
        return None, summary

    target_range = math.hypot(
        target_x - robot_x,
        target_y - robot_y,
    )
    if target_range <= 1e-4:
        summary["reason"] = "target_at_robot"
        return None, summary
    approach_x = (target_x - robot_x) / target_range
    approach_y = (target_y - robot_y) / target_range
    ideal_observation = np.array(
        [
            target_x - approach_x * standoff,
            target_y - approach_y * standoff,
            target_z,
        ],
        dtype=np.float64,
    )
    minimum_target_clearance = (
        max(0.60, standoff * 0.55)
        if min_target_clearance_m is None
        else max(0.0, float(min_target_clearance_m))
    )
    summary.update(
        {
            "available": True,
            "reason": "no_safe_candidate",
            "target_distance_m": round(target_range, 3),
            "minimum_target_clearance_m": round(
                minimum_target_clearance,
                3,
            ),
            "ideal_observation_xyz": [
                round(float(value), 4)
                for value in ideal_observation
            ],
        }
    )

    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    evaluated = []
    for item in items:
        try:
            if (
                item.get("world_x") is not None
                and item.get("world_y") is not None
            ):
                world_x = float(item["world_x"])
                world_y = float(item["world_y"])
            else:
                forward = float(item["forward_m"])
                left = float(item["left_m"])
                world_x = (
                    robot_x
                    + forward * cos_yaw
                    - left * sin_yaw
                )
                world_y = (
                    robot_y
                    + forward * sin_yaw
                    + left * cos_yaw
                )
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(world_x) or not math.isfinite(world_y):
            continue
        dx = world_x - robot_x
        dy = world_y - robot_y
        robot_distance = math.hypot(dx, dy)
        if robot_distance <= 0.16:
            continue
        progress = dx * approach_x + dy * approach_y
        lateral = abs(dx * approach_y - dy * approach_x)
        target_distance = math.hypot(
            world_x - target_x,
            world_y - target_y,
        )
        ideal_distance = math.hypot(
            world_x - float(ideal_observation[0]),
            world_y - float(ideal_observation[1]),
        )
        try:
            clearance = float(item.get("clearance_m", 0.0))
        except (TypeError, ValueError):
            clearance = 0.0
        if not math.isfinite(clearance):
            clearance = 0.0
        lateral_limit = max(0.55, 0.26 * target_range)
        excess_lateral = max(0.0, lateral - lateral_limit)
        backward_penalty = max(0.0, -progress) * 0.50
        behind_target_penalty = (
            max(0.0, progress - target_range) * 0.65
        )
        score = (
            ideal_distance
            + excess_lateral * 1.8
            + backward_penalty
            + behind_target_penalty
            - min(clearance, 1.0) * 0.20
        )
        evaluation = {
            "item": item,
            "world_x": world_x,
            "world_y": world_y,
            "distance_to_ideal_m": ideal_distance,
            "target_distance_m": target_distance,
            "progress_m": progress,
            "lateral_m": lateral,
            "clearance_m": clearance,
            "score": score,
            "safe_standoff": (
                target_distance >= minimum_target_clearance
                and robot_distance >= 0.20
            ),
        }
        if evaluation["safe_standoff"]:
            evaluated.append(evaluation)

    if not evaluated:
        summary["reason"] = "no_candidate_outside_target_clearance"
        return None, summary
    selected_evaluation = min(
        evaluated,
        key=lambda value: (
            value["score"],
            int(value["item"].get("id", 999999)),
        ),
    )
    selected = dict(selected_evaluation["item"])
    selected["observation_goal"] = True
    selected["observation_world_xy"] = [
        round(selected_evaluation["world_x"], 4),
        round(selected_evaluation["world_y"], 4),
    ]
    selected["observation_target_distance_m"] = round(
        selected_evaluation["target_distance_m"],
        3,
    )
    selected["observation_progress_m"] = round(
        selected_evaluation["progress_m"],
        3,
    )
    selected["observation_lateral_m"] = round(
        selected_evaluation["lateral_m"],
        3,
    )
    selected["observation_standoff_m"] = round(standoff, 3)
    summary.update(
        {
            "reason": "safe_observation_candidate",
            "selected_candidate_id": int(
                selected.get("id", -1)
            ),
            "selected_world_xyz": [
                round(selected_evaluation["world_x"], 4),
                round(selected_evaluation["world_y"], 4),
                round(target_z, 4),
            ],
            "selected_target_distance_m": round(
                selected_evaluation["target_distance_m"],
                3,
            ),
            "selected_ideal_distance_m": round(
                selected_evaluation["distance_to_ideal_m"],
                3,
            ),
            "selected_lateral_m": round(
                selected_evaluation["lateral_m"],
                3,
            ),
            "selected_clearance_m": round(
                selected_evaluation["clearance_m"],
                3,
            ),
        }
    )
    return selected, summary


def global_bev_local_sampling_mask(
    local_size,
    local_range_m,
    robot_pose,
    global_image,
    global_meta,
    obstacle_clearance_m=0.10,
):
    """Project the global known-obstacle gate into the local BEV grid.

    Local fusion remains the owner of the required robot clearance.  This mask
    only guides candidate sampling away from obstacles already confirmed in
    Geometric Global BEV, so a globally rejected point can be replaced by a
    nearby point in the same current reachable branch instead of deleting the
    entire direction.
    """
    try:
        size = int(local_size)
        local_range = float(local_range_m)
    except (TypeError, ValueError):
        return None
    if size < 16 or local_range <= 1e-6:
        return None
    if (
        global_image is None
        or not isinstance(global_image, np.ndarray)
        or global_image.ndim < 2
        or not isinstance(global_meta, dict)
    ):
        return None
    try:
        center_x = float(global_meta["center_x"])
        center_y = float(global_meta["center_y"])
        view_range = float(global_meta["view_range_m"])
        robot_x, robot_y, robot_yaw = (
            float(value) for value in robot_pose[:3]
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (
            center_x,
            center_y,
            view_range,
            robot_x,
            robot_y,
            robot_yaw,
        )
    ) or view_range <= 1e-6:
        return None

    _, blocked, _ = extract_global_bev_masks(global_image)
    height, width = blocked.shape[:2]
    pixels_per_m_x = float(width) / view_range
    pixels_per_m_y = float(height) / view_range
    clearance_m = max(0.0, float(obstacle_clearance_m))
    clearance_x = (
        max(1, int(math.ceil(clearance_m * pixels_per_m_x)))
        if clearance_m > 0.0
        else 0
    )
    clearance_y = (
        max(1, int(math.ceil(clearance_m * pixels_per_m_y)))
        if clearance_m > 0.0
        else 0
    )
    blocked_dilated = cv2.dilate(
        blocked.astype(np.uint8),
        np.ones(
            (clearance_y * 2 + 1, clearance_x * 2 + 1),
            dtype=np.uint8,
        ),
    ).astype(bool)
    globally_allowed = ~blocked_dilated

    center = size // 2
    yy, xx = np.indices((size, size), dtype=np.float64)
    pixels_per_m = float(size) / local_range
    forward = (float(center) - yy) / pixels_per_m
    left = (float(center) - xx) / pixels_per_m
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    world_x = (
        robot_x
        + forward * cos_yaw
        - left * sin_yaw
    )
    world_y = (
        robot_y
        + forward * sin_yaw
        + left * cos_yaw
    )
    global_u = np.rint(
        float(width // 2)
        + (world_x - center_x) * pixels_per_m_x
    ).astype(np.int32)
    global_v = np.rint(
        float(height // 2)
        - (world_y - center_y) * pixels_per_m_y
    ).astype(np.int32)
    valid = (
        (global_u >= 0)
        & (global_u < width)
        & (global_v >= 0)
        & (global_v < height)
    )
    allowed = np.zeros((size, size), dtype=bool)
    allowed[valid] = globally_allowed[
        global_v[valid],
        global_u[valid],
    ]
    return allowed


def filter_fused_candidates_with_global_bev(
    candidates,
    robot_pose,
    global_image,
    global_meta,
    obstacle_clearance_m=0.35,
):
    """Reject local candidates that hit known global-BEV obstacles.

    The fused current-frame map establishes connectivity and current safety.
    This second gate rejects points whose world projection is outside the
    Geometric Global BEV or inside a known global obstacle clearance zone.
    Global unknown cells remain allowed because they are commonly the next
    frontier and are already constrained by the current local evidence.  If
    the global map and metadata are not simultaneously available, candidates
    fail closed rather than bypassing the required second safety gate.
    """
    local_candidates = [
        dict(item) for item in (candidates or [])
    ]
    summary = {
        "available": False,
        "checked_count": 0,
        "kept_count": len(local_candidates),
        "rejected_count": 0,
        "obstacle_clearance_m": round(
            max(0.0, float(obstacle_clearance_m)),
            3,
        ),
        "rejected_candidates": [],
        "reason": "",
    }
    if not local_candidates:
        return [], summary
    geometry_ok = (
        global_image is not None
        and isinstance(global_image, np.ndarray)
        and global_image.ndim == 3
        and global_image.shape[0] > 0
        and global_image.shape[1] > 0
        and isinstance(global_meta, dict)
    )
    if geometry_ok:
        try:
            center_x = float(global_meta["center_x"])
            center_y = float(global_meta["center_y"])
            view_range = float(global_meta["view_range_m"])
        except (KeyError, TypeError, ValueError):
            geometry_ok = False
        else:
            geometry_ok = (
                math.isfinite(center_x)
                and math.isfinite(center_y)
                and math.isfinite(view_range)
                and view_range > 1e-6
            )
    if not geometry_ok:
        summary["kept_count"] = 0
        summary["rejected_count"] = len(local_candidates)
        summary["reason"] = "geometric_global_bev_unavailable"
        return [], summary

    projected = {
        int(item["id"]): dict(item)
        for item in fused_candidates_to_world(
            local_candidates,
            robot_pose,
        )
    }
    if not projected:
        summary.update(
            {
                "available": True,
                "checked_count": len(local_candidates),
                "kept_count": 0,
                "rejected_count": len(local_candidates),
                "reason": "candidate_world_projection_unavailable",
            }
        )
        return [], summary

    height, width = global_image.shape[:2]
    pixels_per_m_x = float(width) / view_range
    pixels_per_m_y = float(height) / view_range
    center_u = width // 2
    center_v = height // 2
    clearance_m = max(0.0, float(obstacle_clearance_m))
    clearance_px_x = max(
        1,
        int(math.ceil(clearance_m * pixels_per_m_x)),
    )
    clearance_px_y = max(
        1,
        int(math.ceil(clearance_m * pixels_per_m_y)),
    )
    _, global_obstacle, _ = extract_global_bev_masks(global_image)
    kept = []
    rejected = []
    for candidate in local_candidates:
        try:
            candidate_id = int(candidate["id"])
        except (KeyError, TypeError, ValueError):
            rejected.append(
                {
                    "id": None,
                    "reason": "invalid_candidate_id",
                }
            )
            continue
        world_candidate = projected.get(candidate_id)
        if world_candidate is None:
            rejected.append(
                {
                    "id": candidate_id,
                    "reason": "world_projection_unavailable",
                }
            )
            continue
        world_x = float(world_candidate["world_x"])
        world_y = float(world_candidate["world_y"])
        u_float = (
            center_u
            + (world_x - center_x) * pixels_per_m_x
        )
        v_float = (
            center_v
            - (world_y - center_y) * pixels_per_m_y
        )
        if not (
            math.isfinite(u_float)
            and math.isfinite(v_float)
            and 0 <= u_float < width
            and 0 <= v_float < height
        ):
            rejected.append(
                {
                    "id": candidate_id,
                    "world_x": round(world_x, 4),
                    "world_y": round(world_y, 4),
                    "reason": "outside_geometric_global_bev",
                }
            )
            continue
        u = int(round(u_float))
        v = int(round(v_float))
        y0 = max(0, v - clearance_px_y)
        y1 = min(height, v + clearance_px_y + 1)
        x0 = max(0, u - clearance_px_x)
        x1 = min(width, u + clearance_px_x + 1)
        if bool(global_obstacle[y0:y1, x0:x1].any()):
            rejected.append(
                {
                    "id": candidate_id,
                    "world_x": round(world_x, 4),
                    "world_y": round(world_y, 4),
                    "reason": "geometric_global_bev_obstacle",
                }
            )
            continue
        safe = dict(candidate)
        safe["geometric_global_bev_checked"] = True
        safe["geometric_global_bev_clearance_m"] = round(
            clearance_m,
            3,
        )
        kept.append(safe)

    summary.update(
        {
            "available": True,
            "checked_count": len(local_candidates),
            "kept_count": len(kept),
            "rejected_count": len(rejected),
            "rejected_candidates": rejected[:12],
            "reason": (
                "all_candidates_rejected"
                if not kept
                else "ok"
            ),
        }
    )
    return kept, summary


def filter_candidates_by_global_navigation_reachability(
    candidates,
    reachable_mask,
    layout,
    robot_pose=None,
):
    """Keep only candidates connected to the robot under BEV A* inflation."""
    local_candidates = [
        dict(item)
        for item in (candidates or [])
        if isinstance(item, dict)
    ]
    summary = {
        "checked_count": len(local_candidates),
        "kept_count": 0,
        "rejected_count": 0,
        "rejected_candidates": [],
        "reason": "",
    }
    if (
        not isinstance(reachable_mask, np.ndarray)
        or reachable_mask.ndim != 2
        or not isinstance(layout, dict)
    ):
        summary["rejected_count"] = len(local_candidates)
        summary["reason"] = "global_navigation_reachability_unavailable"
        return [], summary
    try:
        map_left, map_top, map_size, _ = layout["map_rect"]
        center_x = float(layout["center_x"])
        center_y = float(layout["center_y"])
        view_range_m = float(layout["view_range_m"])
    except (KeyError, TypeError, ValueError):
        summary["rejected_count"] = len(local_candidates)
        summary["reason"] = "global_navigation_layout_invalid"
        return [], summary
    if (
        reachable_mask.shape[0] != int(map_size)
        or reachable_mask.shape[1] != int(map_size)
        or view_range_m <= 1e-6
    ):
        summary["rejected_count"] = len(local_candidates)
        summary["reason"] = "global_navigation_mask_invalid"
        return [], summary

    missing_world = [
        item
        for item in local_candidates
        if item.get("world_x") is None
        or item.get("world_y") is None
    ]
    projected = {
        int(item["id"]): dict(item)
        for item in fused_candidates_to_world(
            missing_world,
            robot_pose,
        )
        if item.get("id") is not None
    }
    kept = []
    rejected = []
    for candidate in local_candidates:
        candidate_id = candidate.get("id")
        try:
            candidate_id = int(candidate_id)
        except (TypeError, ValueError):
            rejected.append(
                {
                    "id": None,
                    "reason": "invalid_candidate_id",
                }
            )
            continue
        world_candidate = (
            candidate
            if candidate.get("world_x") is not None
            and candidate.get("world_y") is not None
            else projected.get(candidate_id)
        )
        if world_candidate is None:
            rejected.append(
                {
                    "id": candidate_id,
                    "reason": "world_projection_unavailable",
                }
            )
            continue
        try:
            world_x = float(world_candidate["world_x"])
            world_y = float(world_candidate["world_y"])
        except (KeyError, TypeError, ValueError):
            rejected.append(
                {
                    "id": candidate_id,
                    "reason": "world_coordinates_invalid",
                }
            )
            continue
        norm_x = 0.5 + (world_x - center_x) / view_range_m
        norm_y = 0.5 - (world_y - center_y) / view_range_m
        if not (
            math.isfinite(norm_x)
            and math.isfinite(norm_y)
            and 0.0 <= norm_x <= 1.0
            and 0.0 <= norm_y <= 1.0
        ):
            rejected.append(
                {
                    "id": candidate_id,
                    "world_x": round(world_x, 4),
                    "world_y": round(world_y, 4),
                    "reason": "outside_global_navigation_map",
                }
            )
            continue
        pixel_x = int(
            round(norm_x * float(int(map_size) - 1))
        )
        pixel_y = int(
            round(norm_y * float(int(map_size) - 1))
        )
        if not bool(reachable_mask[pixel_y, pixel_x]):
            rejected.append(
                {
                    "id": candidate_id,
                    "world_x": round(world_x, 4),
                    "world_y": round(world_y, 4),
                    "bev_x": round(norm_x, 6),
                    "bev_y": round(norm_y, 6),
                    "reason": "outside_robot_connected_a_star_space",
                }
            )
            continue
        safe = dict(candidate)
        safe["world_x"] = round(world_x, 4)
        safe["world_y"] = round(world_y, 4)
        safe["world_z"] = round(
            float(world_candidate.get("world_z", 0.0)),
            4,
        )
        safe["bev_x"] = round(norm_x, 6)
        safe["bev_y"] = round(norm_y, 6)
        safe["canvas_u"] = int(map_left + pixel_x)
        safe["canvas_v"] = int(map_top + pixel_y)
        safe["global_a_star_reachable"] = True
        kept.append(safe)

    summary.update(
        {
            "kept_count": len(kept),
            "rejected_count": len(rejected),
            "rejected_candidates": rejected[:12],
            "reason": (
                "all_candidates_unreachable"
                if local_candidates and not kept
                else "ok"
            ),
        }
    )
    return kept, summary




def filter_agent_candidates_with_spatial_memory(
    frontier_candidates,
    panorama_candidates,
    memory,
    robot_pose,
    *,
    recent_count=8,
    repeat_radius_m=1.0,
    visited_radius_m=0.75,
):
    """Annotate and suppress candidates that return to visited goal cells."""
    robot_xy = None
    if robot_pose is not None:
        try:
            robot_x, robot_y = (
                float(robot_pose[0]),
                float(robot_pose[1]),
            )
            if math.isfinite(robot_x) and math.isfinite(robot_y):
                robot_xy = robot_x, robot_y
        except (TypeError, ValueError, IndexError):
            robot_xy = None

    recent = list((memory or [])[-max(1, int(recent_count)):])
    visited_goals = []
    for item in recent:
        if not isinstance(item, dict):
            continue
        try:
            world_x = float(item["world_x"])
            world_y = float(item["world_y"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(world_x)
            and math.isfinite(world_y)
        ):
            continue
        reached = (
            item.get("reached") is True
            or item.get("stalled") is True
        )
        if not reached and robot_xy is not None:
            reached = (
                math.hypot(
                    world_x - robot_xy[0],
                    world_y - robot_xy[1],
                )
                <= visited_radius_m
            )
        if reached:
            visited_goals.append(
                (
                    int(item.get("sequence", 0)),
                    world_x,
                    world_y,
                )
            )

    def annotate(candidates):
        annotated = []
        for candidate in candidates or []:
            item = dict(candidate)
            world = None
            try:
                world_x = float(item["world_x"])
                world_y = float(item["world_y"])
                if math.isfinite(world_x) and math.isfinite(world_y):
                    world = world_x, world_y
            except (KeyError, TypeError, ValueError):
                world = None
            if world is None and robot_pose is not None:
                projected = fused_candidates_to_world(
                    [item],
                    robot_pose,
                )
                if projected:
                    world = (
                        float(projected[0]["world_x"]),
                        float(projected[0]["world_y"]),
                    )
            nearest = None
            if world is not None and visited_goals:
                nearest = min(
                    visited_goals,
                    key=lambda goal: math.hypot(
                        world[0] - goal[1],
                        world[1] - goal[2],
                    ),
                )
            if nearest is None:
                repeat_distance = None
                repeat_sequence = None
                repeat = False
            else:
                repeat_distance = math.hypot(
                    world[0] - nearest[1],
                    world[1] - nearest[2],
                )
                repeat_sequence = nearest[0]
                repeat = repeat_distance <= repeat_radius_m
            item["recent_visited_goal_distance_m"] = (
                None
                if repeat_distance is None
                else round(repeat_distance, 3)
            )
            item["recent_visited_goal_sequence"] = repeat_sequence
            item["recent_visited_goal_repeat"] = bool(repeat)
            annotated.append(item)
        return annotated

    frontier_annotated = annotate(frontier_candidates)
    panorama_annotated = annotate(panorama_candidates)
    combined = frontier_annotated + panorama_annotated
    removed_frontier = []
    removed_panorama = []
    kept_frontier = []
    for item in frontier_annotated:
        if item.get("recent_visited_goal_repeat"):
            removed_frontier.append(item.get("id"))
        else:
            kept_frontier.append(item)
    kept_panorama = []
    for item in panorama_annotated:
        if item.get("recent_visited_goal_repeat"):
            removed_panorama.append(item.get("id"))
        else:
            kept_panorama.append(item)
    active = bool(
        visited_goals and (removed_frontier or removed_panorama)
    )
    all_candidates_overlap = bool(
        visited_goals
        and combined
        and not kept_frontier
        and not kept_panorama
    )
    summary = {
        "visited_goal_count": len(visited_goals),
        "visited_sequences": [
            sequence for sequence, _, _ in visited_goals
        ],
        "filter_active": active,
        "all_candidates_overlap_visited": all_candidates_overlap,
        "removed_frontier_ids": removed_frontier,
        "removed_panorama_ids": removed_panorama,
        "remaining_frontier_count": len(kept_frontier),
        "remaining_panorama_count": len(kept_panorama),
        "recent_count": len(recent),
        "repeat_radius_m": round(float(repeat_radius_m), 3),
    }
    return kept_frontier, kept_panorama, summary


SPATIAL_MEMORY_MAX_POINTS = 512


def append_spatial_goal(
    memory,
    result,
    stamp,
    goal_topic,
    max_points=SPATIAL_MEMORY_MAX_POINTS,
):
    """Append one approved, published goal to session-only spatial memory."""
    try:
        target = result["target_xyz"]
        world_x = float(target[0])
        world_y = float(target[1])
        world_z = float(target[2]) if len(target) > 2 else 0.0
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if not all(
        math.isfinite(value)
        for value in (world_x, world_y, world_z)
    ):
        return None
    try:
        selected_at = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    except (AttributeError, TypeError, ValueError):
        selected_at = 0.0
    previous = memory[-1] if memory else None
    distance_from_previous = 0.0
    if previous is not None:
        try:
            distance_from_previous = math.hypot(
                world_x - float(previous["world_x"]),
                world_y - float(previous["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            distance_from_previous = 0.0
    try:
        candidate_id = (
            None
            if result.get("candidate_id") is None
            else int(result["candidate_id"])
        )
    except (TypeError, ValueError):
        candidate_id = None
    sequence = (
        int(memory[-1].get("sequence", len(memory))) + 1
        if memory
        else 1
    )
    entry = {
        "sequence": sequence,
        "world_x": round(world_x, 4),
        "world_y": round(world_y, 4),
        "world_z": round(world_z, 4),
        "selected_at": round(selected_at, 6),
        "goal_topic": str(goal_topic),
        "target_source": str(result.get("target_source", "")),
        "route_source": str(result.get("route_source", "")),
        "selected_map_source": str(
            result.get("selected_map_source", "")
        ),
        "candidate_id": candidate_id,
        "reached": False,
        "reached_at": None,
        "distance_from_previous_m": round(
            distance_from_previous,
            3,
        ),
    }
    memory.append(entry)
    if max_points > 0 and len(memory) > max_points:
        del memory[:-max_points]
    return entry


def build_bev_global_route_queue(
    waypoints,
    current_xy,
    final_xy,
    *,
    minimum_spacing_m=0.25,
    minimum_segment_m=0.8,
    turn_angle_rad=math.radians(20.0),
):
    """Build sequential SCAN goals while merging dense straight sections."""
    try:
        current_x, current_y = (
            float(current_xy[0]),
            float(current_xy[1]),
        )
        final_x, final_y = (
            float(final_xy[0]),
            float(final_xy[1]),
        )
    except (TypeError, ValueError, IndexError):
        return []
    if not all(
        math.isfinite(value)
        for value in (
            current_x,
            current_y,
            final_x,
            final_y,
        )
    ):
        return []
    spacing = max(0.0, float(minimum_spacing_m))
    candidates = []
    for raw in waypoints or []:
        try:
            point = (float(raw[0]), float(raw[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if not (
            math.isfinite(point[0])
            and math.isfinite(point[1])
        ):
            continue
        if (
            math.hypot(
                point[0] - current_x,
                point[1] - current_y,
            )
            < spacing
        ):
            continue
        if candidates and (
            math.hypot(
                point[0] - candidates[-1][0],
                point[1] - candidates[-1][1],
            )
            < spacing
        ):
            continue
        candidates.append(point)

    def turn_angle(previous, current, following):
        incoming = (
            current[0] - previous[0],
            current[1] - previous[1],
        )
        outgoing = (
            following[0] - current[0],
            following[1] - current[1],
        )
        incoming_length = math.hypot(
            incoming[0],
            incoming[1],
        )
        outgoing_length = math.hypot(
            outgoing[0],
            outgoing[1],
        )
        if incoming_length <= 1e-9 or outgoing_length <= 1e-9:
            return 0.0
        cosine = (
            incoming[0] * outgoing[0]
            + incoming[1] * outgoing[1]
        ) / (incoming_length * outgoing_length)
        return math.acos(max(-1.0, min(1.0, cosine)))

    segment_limit = max(0.0, float(minimum_segment_m))
    turn_limit = max(0.0, float(turn_angle_rad))
    result = []
    for index, point in enumerate(candidates):
        if not result:
            result.append(point)
            continue
        segment = math.hypot(
            point[0] - result[-1][0],
            point[1] - result[-1][1],
        )
        if index + 1 < len(candidates):
            following = candidates[index + 1]
        elif math.hypot(
            point[0] - final_x,
            point[1] - final_y,
        ) > 1e-9:
            following = (final_x, final_y)
        else:
            following = point
        turn = turn_angle(
            result[-1],
            point,
            following,
        )
        if segment >= segment_limit or turn >= turn_limit:
            result.append(point)
    if not result or (
        math.hypot(
            result[-1][0] - final_x,
            result[-1][1] - final_y,
        )
        > 0.05
    ):
        result.append((final_x, final_y))
    return result


def spatial_memory_total_length_m(memory):
    total = 0.0
    previous = None
    for item in memory or []:
        try:
            current = (
                float(item["world_x"]),
                float(item["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            previous = None
            continue
        if not all(math.isfinite(value) for value in current):
            previous = None
            continue
        if previous is not None:
            total += math.hypot(
                current[0] - previous[0],
                current[1] - previous[1],
            )
        previous = current
    return total


ODOMETRY_TRAJECTORY_MAX_POINTS = 4096
ODOMETRY_TRAJECTORY_MIN_STEP_M = 0.08
ODOMETRY_TRAJECTORY_MAX_STEP_M = 0.35
ODOMETRY_TRAJECTORY_MAX_TIME_GAP_S = 1.0


def append_odometry_trajectory(
    trajectory,
    world_x,
    world_y,
    world_z=0.0,
    odom_stamp_ns=0,
    *,
    min_step_m=ODOMETRY_TRAJECTORY_MIN_STEP_M,
    max_step_m=ODOMETRY_TRAJECTORY_MAX_STEP_M,
    max_time_gap_s=ODOMETRY_TRAJECTORY_MAX_TIME_GAP_S,
    max_points=ODOMETRY_TRAJECTORY_MAX_POINTS,
):
    """Record a sampled actual robot path and break unsafe data gaps."""
    try:
        world_x = float(world_x)
        world_y = float(world_y)
        world_z = float(world_z)
        stamp_value = int(odom_stamp_ns)
        min_step = max(0.0, float(min_step_m))
        max_step = max(min_step, float(max_step_m))
        max_time_gap = max(0.0, float(max_time_gap_s))
        point_limit = max(2, int(max_points))
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (world_x, world_y, world_z)
    ):
        return None

    connected = False
    segment_id = 1
    sequence = 1
    if trajectory:
        last = trajectory[-1]
        try:
            distance = math.hypot(
                world_x - float(last["world_x"]),
                world_y - float(last["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            distance = math.inf
        if math.isfinite(distance) and distance < min_step:
            return None
        time_continuous = True
        try:
            previous_stamp = int(
                last.get("odom_stamp_ns", 0)
            )
            if previous_stamp > 0 and stamp_value > 0:
                time_gap_s = (
                    stamp_value - previous_stamp
                ) / 1e9
                time_continuous = (
                    0.0 <= time_gap_s <= max_time_gap
                )
        except (TypeError, ValueError):
            time_continuous = False
        connected = bool(
            math.isfinite(distance)
            and distance <= max_step
            and time_continuous
        )
        try:
            segment_id = int(last.get("segment_id", 1))
        except (TypeError, ValueError):
            segment_id = 1
        if not connected:
            segment_id += 1
        try:
            sequence = int(last.get("sequence", len(trajectory))) + 1
        except (TypeError, ValueError):
            sequence = len(trajectory) + 1

    entry = {
        "sequence": sequence,
        "segment_id": segment_id,
        "connected_from_previous": connected,
        "draw_marker": False,
        "world_x": round(world_x, 4),
        "world_y": round(world_y, 4),
        "world_z": round(world_z, 4),
        "odom_stamp_ns": stamp_value,
        "source": "odometry_actual_path",
    }
    trajectory.append(entry)
    if len(trajectory) > point_limit:
        del trajectory[:-point_limit]
    if trajectory:
        trajectory[0]["connected_from_previous"] = False
    return entry


def format_spatial_memory_prompt(
    memory,
    robot_pose=None,
    recent_limit=10,
):
    """Describe the approved-goal history relative to current robot pose."""
    if not memory:
        return (
            "\n历史空间记忆（仅本次启动）：目前还没有已批准并发送给"
            "导航的历史选点，所有当前可通行区域都尚未被历史选点覆盖。"
            "Geometric Global BEV 中的紫色 HISTORY 来自里程计记录的"
            "实际行进轨迹，不会在相邻选点之间补画直线。\n"
        )
    pose = None
    if robot_pose is not None:
        try:
            robot_x, robot_y, robot_yaw = (
                float(value) for value in robot_pose[:3]
            )
            if all(
                math.isfinite(value)
                for value in (robot_x, robot_y, robot_yaw)
            ):
                pose = robot_x, robot_y, robot_yaw
        except (TypeError, ValueError):
            pose = None
    history = list(memory)
    try:
        recent_count = max(1, int(recent_limit))
    except (TypeError, ValueError):
        recent_count = 10
    # Keep the full recent working set and an evenly spaced sample of older
    # goals.  This preserves the complete route shape in a compact prompt
    # without growing request latency linearly with the 512-point history.
    if len(history) <= recent_count * 2:
        context_points = history
        older_was_sampled = False
    else:
        older = history[:-recent_count]
        sample_count = recent_count
        if sample_count <= 1 or len(older) <= 1:
            sampled_older = [older[0]]
        else:
            sampled_older = [
                older[
                    int(
                        round(
                            index
                            * (len(older) - 1)
                            / float(sample_count - 1)
                        )
                    )
                ]
                for index in range(sample_count)
            ]
        context_points = sampled_older + history[-recent_count:]
        older_was_sampled = True
    lines = [
        "历史空间记忆（仅本次启动）：已记录 %d 个已批准并发送给"
        "导航的目标点，选点路径长度约 %.2f 米。Geometric Global BEV "
        "中的紫色 HISTORY 是里程计持续记录的机械狗实际行进轨迹，"
        "不是把相邻选点直接连线；实际轨迹遇到定位跳变时会断开。"
        "选点记录以目标近似机器人已经探索过的方向，不保证每个目标"
        "都已实际到达。不在历史选点上的"
        "可通行区域只表示尚未纳入历史选点，不等于障碍或不可达。"
        % (
            len(memory),
            spatial_memory_total_length_m(memory),
        )
    ]
    if older_was_sampled:
        lines.append(
            "下面按旧到新列出轨迹代表点：较早部分为等间隔抽样，"
            "最近 %d 个完整保留；完整选点记录保留在程序内存中，"
            "当前请求只提供上述代表点。Geometric Global BEV 的紫色"
            "实际行进轨迹与这些选点记录是两个独立信息源。"
            % recent_count
        )
    if pose is not None:
        robot_x, robot_y, robot_yaw = pose
        cos_yaw = math.cos(robot_yaw)
        sin_yaw = math.sin(robot_yaw)
        point_rows = []
        for item in context_points:
            try:
                dx = float(item["world_x"]) - robot_x
                dy = float(item["world_y"]) - robot_y
            except (KeyError, TypeError, ValueError):
                continue
            forward = dx * cos_yaw + dy * sin_yaw
            left = -dx * sin_yaw + dy * cos_yaw
            point_rows.append(
                "#%s 前%+.1fm 左%+.1fm（距%.1fm）%s"
                % (
                    item.get("sequence", "?"),
                    forward,
                    left,
                    math.hypot(forward, left),
                    (
                        (
                            "，已到达"
                            if item.get("reached") is True
                            else (
                                "，未产生运动，避免重复"
                                if item.get("stalled") is True
                                else "，历史目标"
                            )
                        )
                    ),
                )
            )
        if point_rows:
            lines.append(
                "历史点（相对机器人当前朝向，前+、左+）："
                + "；".join(point_rows)
                + "。"
            )
    elif context_points:
        lines.append(
            "历史序列：%s。"
            % "、".join(
                "#%s" % item.get("sequence", "?")
                for item in context_points
            )
        )
    lines.append(
        "这里的选点历史不代表实际轨迹，不是当前占据图，也不证明目标均已"
        "实际到达。用户任务允许自由探索时，可用它识别尚未覆盖的方向并"
        "优先选择通向新区域的安全候选；前往新区域时仍可沿已有路线继续"
        "前进，不能为了避开历史点而偏离用户指令或拒绝唯一安全通道。"
        "任务要求返回时可利用轨迹保持空间连续性。历史记忆不能覆盖"
        "融合局部 BEV、几何全局 BEV 或当前雷达与相机的安全判断。\n"
        "Agent 选点阶段会再次读取最近已到达或未产生运动的目标：只要"
        "仍有不重叠的安全候选，系统就会从候选集合中删除与这些目标"
        "重合的点；"
        "如果全部候选都重叠，VLM 应优先旋转视角或选择距离已访问区域"
        "最远的安全方向，不得在原路两个位置之间反复往返。\n"
    )
    return "\n".join(lines)




class VlmPixelShadow(Node):
    def __init__(self, args):
        super().__init__("vlm_pixel_shadow")
        self.args = args
        self.lock = threading.Lock()
        self.detection_poller = (
            ObjectDetectionPoller(
                args.detections_url,
                interval=args.detection_poll_interval,
                stale_after=args.detection_stale_after,
            )
            if args.detections_url
            else None
        )
        self.semantic_objects = []
        self.semantic_objects_updated_at = 0.0
        self.semantic_projection_busy = False
        self.last_semantic_projection_at = 0.0
        self.last_hsgm_render_at = 0.0
        self.latest_image = None
        self.latest_image_header = None
        self.latest_panorama_image = None
        self.latest_panorama_header = None
        self.latest_panorama_compressed = None
        self.latest_panorama_compressed_header = None
        self.panorama_frame_samples = deque(maxlen=32)
        self.latest_panorama_candidates = []
        self.panorama_candidate_revision = None
        self.selected_panorama_target = None
        self.detected_target = None
        # A VLM box is valid visual evidence even when its floor contact
        # cannot be projected into the LiDAR map.  Keep the two states
        # separate so a mapping failure never erases the visible box.
        self.panorama_detected_box = None
        self.detected_target_revision = 0
        # Session-only spatial memory of goals that were approved and sent to
        # SCAN.  It never changes the current fused/geometric maps.
        self.spatial_memory = []
        self.odometry_trajectory = []
        self.last_candidate_history_filter = {}
        self.latest_fused_local_bev_image = None
        self.latest_fused_local_bev_header = None
        self.latest_fused_ground_height_m = None
        self.fused_local_bev_revision = None
        self.fused_local_bev_last_published_revision = None
        self.fused_local_bev_last_selected_key = None
        self.latest_fused_global_candidates = []
        self.latest_fused_candidate_monotonic = 0.0
        self.latest_fused_candidate_stability = {}
        self.candidate_warmup_stable_anchor_monotonic = 0.0
        self.candidate_warmup_last_frame_key = None
        self.candidate_warmup_frame_count = 0
        self.candidate_warmup_last_update_monotonic = 0.0
        self.candidate_warmup_last_frame_ready = False
        self.candidate_pose_anchor = None
        self.candidate_motion_confirm_count = 0
        self.candidate_motion_confirmed = False
        self.astra_candidate_stabilizer = AstraCandidateStabilizer(
            max_candidates=int(
                getattr(args, "fused_candidate_max_count", 10)
            ),
            match_radius_m=float(
                getattr(
                    args,
                    "fused_stability_match_radius_m",
                    0.45,
                )
            ),
            hold_seconds=float(
                getattr(
                    args,
                    "fused_stability_hold_seconds",
                    8.0,
                )
            ),
            confirm_frames=int(
                getattr(
                    args,
                    "fused_stability_confirm_frames",
                    4,
                )
            ),
        )
        self.fusion_cache_lock = threading.Lock()
        self.current_panorama_decode_cache = None
        self.current_panorama_evidence_cache = None
        self.panorama_overlay_stop_event = threading.Event()
        self.panorama_overlay_wake_event = threading.Event()
        self.panorama_overlay_thread = None
        self.panorama_fusion_thread = None
        self.panorama_overlay_publish_lock = threading.Lock()
        self.panorama_overlay_published_frames = deque(maxlen=128)
        self.panorama_overlay_last_warning_at = 0.0
        self.panorama_road_segmenter = None
        self.autonomous_target_confirmation_enabled = bool(
            getattr(
                args,
                "panorama_target_confirmation",
                True,
            )
        )
        self.latest_panorama_road_geometric_mask = None
        self.latest_panorama_road_geometric_projection = {}
        self.latest_bev_image = None
        self.latest_bev_header = None
        self.latest_global_bev_image = None
        self.latest_global_bev_header = None
        self.latest_global_bev_meta = None
        self.latest_global_bev_safety_image = None
        self.latest_global_bev_safety_header = None
        self.synced_global_bev_image = None
        self.synced_global_bev_header = None
        self.synced_global_bev_meta = None
        self.synced_global_bev_safety_image = None
        self.synced_global_bev_safety_header = None
        self.latest_geometric_global_bev_image = None
        self.latest_geometric_global_bev_header = None
        self.latest_geometric_global_bev_meta = None
        self.latest_geometric_global_bev_candidates = []
        self.latest_geometric_global_bev_frontiers = []
        self.hsgm_display_target = None
        self.hsgm_render_lock = threading.Lock()
        self.latest_camera_info = None
        self.latest_cloud = None
        self.latest_cloud_header = None
        self.latest_odom = None
        self.latest_imu_yaw = None
        self.last_imu_yaw_monotonic = 0.0
        self.motion_samples = deque(maxlen=40)
        self.motion_ready = False
        self.is_moving = False
        self.stable_since = 0.0
        self.stable_since_monotonic = 0.0
        self.last_odom_monotonic = 0.0
        self.last_odom_stamp = 0.0
        self.last_panorama_gate_log_monotonic = 0.0
        self.last_candidate_gate_log_monotonic = 0.0
        self.busy = False
        self.task_generation = 0
        self.last_query_at = 0.0
        self.selection_requested = False
        self.locked_result = None
        self.goal_published = False
        self.pending_rotation = None
        self.pending_backup = None
        self.rotation_active = False
        self.rotation_start_yaw = 0.0
        self.rotation_requested_rad = 0.0
        self.rotation_target_yaw = None
        self.rotation_deadline = 0.0
        self.rotation_resume_at = 0.0
        self.backup_active = False
        self.backup_start_x = 0.0
        self.backup_start_y = 0.0
        self.backup_start_yaw = 0.0
        self.backup_target_distance = 0.0
        self.backup_travel = 0.0
        self.backup_deadline = 0.0
        self.bev_global_route_queue = deque()
        self.bev_global_route_total = 0
        self.bev_global_route_index = 0
        self.bev_global_route_active_waypoint = None
        self.auto_active = False
        self.auto_phase = "idle"
        self.auto_action_started_at = 0.0
        self.auto_action = "none"
        self.auto_cycle = 0
        self.auto_stall_replan_count = 0
        self.scan_navigation_status = {}
        self.scan_recovery_guard_until = 0.0
        self.auto_message = ""
        self.auto_last_publish = 0.0
        self.auto_rotation_count = 0
        self.auto_rotation_total_deg = 0.0
        self.auto_rotation_anchor = None
        self.navigation_instruction = ""
        self.session_start_pose = None
        self.previous_mission_start_pose = None
        self.mission_start_pose = None
        self.mission_completed = False
        self.instruction_tasks = []
        self.instruction_decomposition_required = None
        self.instruction_decomposition_instruction = ""
        self.decomposition_busy = False
        self.subtask_index = -1
        self.subtask_start_pose = None
        self.subtask_verification_busy = False
        self.last_subtask_result = ""
        self.last_subtask_front_clearance = None
        self.selection_mode = "agent"
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.panorama_calibration = None
        self.panorama_calibration_error = ""
        panorama_calibration_file = str(
            getattr(self.args, "panorama_calibration_file", "")
            or ""
        ).strip()
        if panorama_calibration_file:
            try:
                self.panorama_calibration = (
                    load_panorama_calibration(
                        panorama_calibration_file
                    )
                )
            except Exception as exc:
                self.panorama_calibration_error = str(exc)
                self.get_logger().warning(
                    "Panorama calibration unavailable; using "
                    "height/horizon fallback: %s" % exc
                )

        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        map_image_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        camera_info_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        status_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        panorama_compressed_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(
            Image, args.image_topic, self.image_callback, image_qos
        )
        self.create_subscription(
            CompressedImage,
            args.panorama_compressed_topic,
            self.panorama_compressed_callback,
            panorama_compressed_qos,
        )
        self.create_subscription(
            Image,
            args.bev_image_topic,
            self.bev_image_callback,
            image_qos,
        )
        self.create_subscription(
            Image,
            args.global_bev_image_topic,
            self.global_bev_image_callback,
            image_qos,
        )
        self.create_subscription(
            Image,
            args.global_bev_safety_image_topic,
            self.global_bev_safety_image_callback,
            image_qos,
        )
        self.create_subscription(
            String,
            args.global_bev_meta_topic,
            self.global_bev_meta_callback,
            10,
        )
        self.create_subscription(
            CameraInfo,
            args.camera_info_topic,
            self.camera_info_callback,
            camera_info_qos,
        )
        self.create_subscription(
            PointCloud2,
            args.ground_cloud_topic,
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry,
            args.odom_topic,
            self.odom_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Float32,
            args.imu_yaw_topic,
            self.imu_yaw_callback,
            qos_profile_sensor_data,
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, args.marker_topic, marker_qos
        )
        self.image_pub = self.create_publisher(
            Image, args.image_output_topic, image_qos
        )
        self.panorama_candidate_overlay_pub = self.create_publisher(
            Image,
            args.panorama_candidate_overlay_topic,
            image_qos,
        )
        self.fused_local_bev_pub = self.create_publisher(
            Image,
            args.fused_local_bev_topic,
            image_qos,
        )
        self.semantic_objects_pub = self.create_publisher(
            String,
            args.semantic_objects_topic,
            status_qos,
        )
        self.hsgm_geometry_image_pub = self.create_publisher(
            Image,
            args.hsgm_geometry_image_topic,
            map_image_qos,
        )
        self.hsgm_geometry_meta_pub = self.create_publisher(
            String,
            args.hsgm_geometry_meta_topic,
            status_qos,
        )
        self.status_pub = self.create_publisher(
            String, args.status_topic, status_qos
        )
        self.auto_status_pub = self.create_publisher(
            String, "/vlm_pixel_shadow/auto_status", status_qos
        )
        self.vlm_reasoning_pub = self.create_publisher(
            String,
            "/vlm_pixel_shadow/vlm_reasoning",
            status_qos,
        )
        self.instruction_tasks_pub = self.create_publisher(
            String, "/vlm_pixel_shadow/instruction_tasks", status_qos
        )
        self.decision_events_pub = self.create_publisher(
            String,
            args.decision_events_topic,
            status_qos,
        )
        self.cmd_vel_pub = self.create_publisher(
            Twist, args.cmd_vel_topic, 10
        )
        self.execution_pause_pub = self.create_publisher(
            Bool, "/planning/go2_execution_pause", 10
        )
        self.navigation_cancel_pub = self.create_publisher(
            Bool, "/planning/task_cancel", 10
        )
        self._ignore_self_task_cancel_until = 0.0
        self.goal_pub = None
        self.approval_sub = None
        if args.drive:
            self.goal_pub = self.create_publisher(
                PoseStamped, args.goal_topic, 10
            )
            self.approval_sub = self.create_subscription(
                String,
                args.approval_topic,
                self.approval_callback,
                10,
            )
        self.task_cancel_sub = self.create_subscription(
            Bool,
            "/planning/task_cancel",
            self.task_cancel_callback,
            10,
        )
        self.create_subscription(
            String,
            "/planning/navigation_status",
            self.scan_navigation_status_callback,
            status_qos,
        )
        self.create_timer(0.5, self.maybe_query)
        self.create_timer(0.1, self.rotation_tick)
        self.create_timer(0.05, self.backup_tick)
        self.create_timer(0.2, self.auto_tick)
        self.panorama_overlay_thread = threading.Thread(
            target=self.panorama_overlay_worker,
            name="panorama-candidate-overlay",
            daemon=True,
        )
        self.panorama_overlay_thread.start()
        if getattr(args, "panorama_road_segmentation", True):
            model_path = os.path.expanduser(
                str(
                    getattr(
                        args,
                        "panorama_road_model",
                        default_panorama_road_model_path(),
                    )
                )
            )
            if os.path.isfile(model_path):
                try:
                    road_segmenter = SegformerRoadSegmenter(
                        model_path,
                        input_size=getattr(
                            args,
                            "panorama_road_input_size",
                            512,
                        ),
                        intra_op_threads=getattr(
                            args,
                            "panorama_road_cpu_threads",
                            1,
                        ),
                        threshold=getattr(
                            args,
                            "panorama_road_threshold",
                            0.65,
                        ),
                        min_component_cells=getattr(
                            args,
                            "panorama_road_min_component_cells",
                            32,
                        ),
                    )
                    self.panorama_road_segmenter = (
                        LatestPanoramaRoadSegmenter(
                            road_segmenter,
                            minimum_interval_s=getattr(
                                args,
                                "panorama_road_min_interval",
                                0.20,
                            ),
                            status_callback=(
                                self.report_panorama_road_status
                            ),
                        )
                    )
                    self.panorama_road_segmenter.start()
                except Exception as exc:
                    self.get_logger().warning(
                        "Panorama road segmentation disabled: %s"
                        % exc
                    )
            else:
                self.get_logger().warning(
                    "Panorama road segmentation model is missing: %s"
                    % model_path
                )
        self.panorama_fusion_thread = threading.Thread(
            target=self.panorama_fusion_worker,
            name="panorama-fusion",
            daemon=True,
        )
        self.panorama_fusion_thread.start()
        self.get_logger().info(
            "VLM pixel shadow ready; one-shot drive=%s"
            % args.drive
        )
        if self.detection_poller is not None:
            self.get_logger().info(
                "Object detections: %s (stale %.1fs)"
                % (args.detections_url, args.detection_stale_after)
            )

    def publish_decision_event(
        self,
        phase,
        *,
        message="",
        severity=None,
        accepted=None,
        status="",
        error_code="",
        decision=None,
        details=None,
        instruction=None,
        cycle=None,
        attempt=None,
        subtask=None,
        reasoning=None,
    ):
        """Publish one bounded diagnostic event without blocking ROS work."""
        now = time.time()
        if instruction is None:
            instruction = str(
                getattr(self, "navigation_instruction", "") or ""
            )
        else:
            instruction = str(instruction or "")
        if cycle is None:
            cycle = getattr(self, "auto_cycle", None)
        if subtask is None:
            tasks = getattr(self, "instruction_tasks", [])
            index = getattr(self, "subtask_index", -1)
            subtask = (
                str(tasks[index].get("task", ""))
                if (
                    isinstance(tasks, list)
                    and 0 <= index < len(tasks)
                    and isinstance(tasks[index], dict)
                )
                else ""
            )
        else:
            subtask = str(subtask or "")
        generation = getattr(self, "task_generation", None)
        selection_mode = getattr(self, "selection_mode", "agent")
        payload = {
            "schema_version": 1,
            "event_id": "%d-%d" % (os.getpid(), time.monotonic_ns()),
            "timestamp": round(now, 6),
            "generation": generation,
            "cycle": cycle,
            "phase": str(phase),
            "selection_mode": str(selection_mode or ""),
            "attempt": attempt,
            "instruction": instruction[:240],
            "subtask": subtask,
            "decision": decision,
            "reasoning": str(reasoning or ""),
            "accepted": accepted,
            "severity": str(
                severity
                or (
                    "success"
                    if accepted is True
                    else (
                        "warning"
                        if accepted is False
                        else "info"
                    )
                )
            ),
            "status": str(status or ""),
            "error_code": str(error_code or ""),
            "message": str(message or "")[:2000],
            "details": details if isinstance(details, dict) else {},
        }
        publisher = getattr(self, "decision_events_pub", None)
        if publisher is not None:
            publisher.publish(
                String(
                    data=json.dumps(
                        payload,
                        ensure_ascii=False,
                        default=str,
                    )
                )
            )
        return payload

    def publish_vlm_reasoning(
        self,
        diagnostics,
        decision,
        *,
        selection_mode,
        attempt,
        elapsed_ms,
        instruction=None,
    ):
        """Publish the model's exported reasoning and final JSON decision."""
        diagnostics = dict(diagnostics or {})
        reasoning = str(
            diagnostics.get("reasoning_content", "")
            or ""
        ).strip()
        content = str(
            diagnostics.get("content", "")
            or ""
        ).strip()
        with self.lock:
            cycle = int(getattr(self, "auto_cycle", 0))
            phase = str(getattr(self, "auto_phase", ""))
            if instruction is None:
                instruction = str(
                    getattr(
                        self,
                        "navigation_instruction",
                        "",
                    )
                )
            else:
                instruction = str(instruction)
        payload = {
            "ok": True,
            "unix_time": round(time.time(), 6),
            "auto_cycle": cycle,
            "auto_phase": phase,
            "selection_mode": str(selection_mode),
            "attempt": int(attempt),
            "elapsed_ms": round(float(elapsed_ms), 1),
            "finish_reason": str(
                diagnostics.get("finish_reason", "")
            ),
            "navigation_instruction": instruction[:240],
            "reasoning": reasoning,
            "reasoning_chars": len(reasoning),
            "final_content": content,
            "decision": decision,
        }
        publisher = getattr(self, "vlm_reasoning_pub", None)
        if publisher is not None:
            publisher.publish(
                String(
                    data=json.dumps(payload, ensure_ascii=False)
                )
            )
        self.get_logger().info(
            "VLM reasoning [cycle=%d mode=%s attempt=%d]\n%s"
            % (
                cycle,
                selection_mode,
                int(attempt),
                reasoning or "(模型未返回 reasoning_content)",
            )
        )
        self.get_logger().info(
            "VLM decision [cycle=%d mode=%s attempt=%d]: %s"
            % (
                cycle,
                selection_mode,
                int(attempt),
                json.dumps(decision, ensure_ascii=False),
            )
        )
        return payload

    def destroy_node(self):
        if self.detection_poller is not None:
            self.detection_poller.stop()
            self.detection_poller = None
        if self.panorama_road_segmenter is not None:
            self.panorama_road_segmenter.stop()
            self.panorama_road_segmenter = None
        self.panorama_overlay_stop_event.set()
        self.panorama_overlay_wake_event.set()
        fusion_thread = getattr(
            self,
            "panorama_fusion_thread",
            None,
        )
        if (
            fusion_thread is not None
            and fusion_thread.is_alive()
        ):
            fusion_thread.join(timeout=2.0)
            self.panorama_fusion_thread = None
        if (
            self.panorama_overlay_thread is not None
            and self.panorama_overlay_thread.is_alive()
        ):
            self.panorama_overlay_thread.join(timeout=2.0)
            self.panorama_overlay_thread = None
        return super().destroy_node()

    def report_panorama_road_status(self, message, error=False):
        if error:
            self.get_logger().warning(message)
        else:
            self.get_logger().info(message)

    def refined_panorama_road_mask(self, road_mask):
        """Keep the complete lower ground hemisphere in panorama images.

        The navigation projection separately enforces its own minimum
        range.  Cropping the overlay here created an artificial horizontal
        cutoff across the road under the robot.
        """
        return restrict_road_mask_to_min_ground_range(
            road_mask,
            camera_height_m=getattr(
                self.args,
                "panorama_camera_height_m",
                0.45,
            ),
            horizon_fraction=getattr(
                self.args,
                "panorama_horizon_fraction",
                0.5,
            ),
            min_range_m=None,
        )

    def panorama_road_mask_for_frame(
        self,
        image,
        frame_stamp_ns,
    ):
        """Fetch a recent mask and submit this frame without blocking."""
        worker = getattr(self, "panorama_road_segmenter", None)
        if worker is None:
            return None, None
        result = worker.latest_result(
            max_age_s=getattr(
                self.args,
                "panorama_road_max_mask_age",
                0.75,
            ),
            frame_stamp_ns=frame_stamp_ns,
        )
        worker.submit(image, frame_stamp_ns)
        if result is None:
            return None, None
        mask = self.refined_panorama_road_mask(result.mask)
        return mask, result.sequence

    def add_object_detections(self, image):
        if self.detection_poller is None:
            return image
        detections = self.detection_poller.snapshot()
        if detections:
            draw_object_detections(image, detections)
        return image


    def snapshot_vlm_bev(self):
        with self.lock:
            local_image = (
                None
                if self.latest_bev_image is None
                else self.latest_bev_image.copy()
            )
            local_header = self.latest_bev_header
            local_semantic_objects = [
                dict(item)
                for item in self.semantic_objects
                if time.monotonic() - self.semantic_objects_updated_at
                <= self.args.semantic_object_hold_after
            ]
            (
                consistent_image,
                consistent_safety,
                consistent_header,
                consistent_meta,
            ) = self._consistent_global_bev_locked()
            global_image = (
                None
                if consistent_image is None
                else consistent_image.copy()
            )
            global_header = consistent_header
            global_meta = (
                None
                if consistent_meta is None
                else dict(consistent_meta)
            )
            global_safety_image = (
                None
                if consistent_safety is None
                else consistent_safety.copy()
            )
            global_safety_header = consistent_header
            geometric_image = (
                None
                if self.latest_geometric_global_bev_image is None
                else self.latest_geometric_global_bev_image.copy()
            )
            geometric_header = self.latest_geometric_global_bev_header
            geometric_meta = (
                None
                if self.latest_geometric_global_bev_meta is None
                else dict(self.latest_geometric_global_bev_meta)
            )
            geometric_candidates = [
                dict(item)
                for item in self.latest_geometric_global_bev_candidates
            ]
            frontier_candidates = [
                dict(item)
                for item in getattr(
                    self,
                    "latest_geometric_global_bev_frontiers",
                    [],
                )
            ]
            panorama_road_mask = getattr(
                self,
                "latest_panorama_road_geometric_mask",
                None,
            )
            panorama_road_mask = (
                None
                if panorama_road_mask is None
                else panorama_road_mask.copy()
            )
            panorama_road_projection = dict(
                getattr(
                    self,
                    "latest_panorama_road_geometric_projection",
                    {},
                )
                or {}
            )
            return {
                "semantic_objects": local_semantic_objects,
                "local_image": local_image,
                "local_header": local_header,
                "local_semantic_objects": local_semantic_objects,
                "global_image": global_image,
                "global_header": global_header,
                "global_meta": global_meta,
                "global_safety_image": global_safety_image,
                "global_safety_header": global_safety_header,
                "geometric_image": geometric_image,
                "geometric_header": geometric_header,
                "geometric_meta": geometric_meta,
                "geometric_candidates": geometric_candidates,
                "frontier_candidates": frontier_candidates,
                "panorama_road_mask": panorama_road_mask,
                "panorama_road_projection": panorama_road_projection,
            }

    def append_autonomous_global_bev_observations(
        self,
        query_images,
        bev_snapshot,
        reference_stamp,
        *,
        panorama_candidates=None,
        robot_pose=None,
    ):
        """Attach the synchronized geometric global BEV used for decisions.

        Autonomous navigation currently gives the VLM the front camera,
        geometric global BEV and panorama.  Candidate sets are deliberately
        shared: every cyan P# is one current physical ground point projected
        into the front image, geometric map and panorama with the same ID.
        Accumulated semantic labels remain available to internal safety code
        but are not sent as a fourth VLM image.
        """
        if not isinstance(bev_snapshot, dict):
            raise ObservationUnavailableError(
                "global BEV observations are unavailable"
            )
        semantic_objects = [
            dict(item)
            for item in (bev_snapshot.get("semantic_objects") or [])
            if isinstance(item, dict)
        ]
        raw_image = bev_snapshot.get("global_image")
        safety_image = bev_snapshot.get("global_safety_image")
        raw_meta = bev_snapshot.get("global_meta")
        raw_header = bev_snapshot.get("global_header")
        output_size = int(
            getattr(self.args, "hsgm_output_size", 320)
        )
        target_width = int(
            getattr(self.args, "hsgm_vlm_image_width", 512)
        )
        frontier_candidates = [
            dict(item)
            for item in (
                bev_snapshot.get("frontier_candidates")
                or []
            )
            if isinstance(item, dict)
        ]
        with self.lock:
            odom = getattr(self, "latest_odom", None)
            trajectory = [
                dict(item)
                for item in getattr(
                    self,
                    "odometry_trajectory",
                    [],
                )
            ]

        rendered_from_current = (
            raw_image is not None
            and raw_header is not None
            and isinstance(raw_meta, dict)
            and all(
                key in raw_meta
                for key in (
                    "center_x",
                    "center_y",
                    "view_range_m",
                )
            )
        )
        geometric_masks = None
        if rendered_from_current:
            render_meta = dict(raw_meta)
            if robot_pose is not None and len(robot_pose) >= 3:
                render_meta["robot_x"] = float(robot_pose[0])
                render_meta["robot_y"] = float(robot_pose[1])
                render_meta["robot_yaw"] = float(robot_pose[2])
            if odom is not None:
                render_meta["robot_z"] = float(
                    odom.pose.pose.position.z
                )
            if (
                panorama_candidates is None
                and bev_snapshot.get("geometric_candidates")
            ):
                geometric_candidates = [
                    dict(item)
                    for item in bev_snapshot[
                        "geometric_candidates"
                    ]
                    if isinstance(item, dict)
                ]
            else:
                geometric_candidates = fused_candidates_to_world(
                    panorama_candidates or [],
                    robot_pose,
                )

            def render_geometry(candidates, frontiers):
                return render_hsgm_bev(
                    raw_image,
                    render_meta,
                    output_size=output_size,
                    candidates=candidates,
                    frontier_candidates=frontiers,
                    build_candidates=False,
                    title_text="GEOMETRIC GLOBAL BEV",
                    trajectory=trajectory,
                    panorama_road_mask=bev_snapshot.get(
                        "panorama_road_mask"
                    ),
                    panorama_road_opacity=float(
                        getattr(
                            self.args,
                            "panorama_road_map_opacity",
                            0.38,
                        )
                    ),
                    safety_image=safety_image,
                )

            (
                geometry_image,
                geometric_meta,
                geometric_masks,
            ) = render_geometry(
                geometric_candidates,
                frontier_candidates,
            )
            navigation_candidate_filter = {}
            navigation_frontier_filter = {}
            if (
                (geometric_candidates or frontier_candidates)
                and geometric_masks is not None
                and isinstance(geometric_meta, dict)
            ):
                navigation_reachable, reachable_error = (
                    global_bev_reachable_mask(
                        geometric_masks,
                        geometric_meta,
                        robot_radius_m=float(
                            getattr(
                                self.args,
                                "global_plan_robot_radius_m",
                                0.12,
                            )
                        ),
                    )
                )
                if navigation_reachable is not None:
                    (
                        filtered_candidates,
                        navigation_candidate_filter,
                    ) = (
                        filter_candidates_by_global_navigation_reachability(
                            geometric_candidates,
                            navigation_reachable,
                            geometric_meta,
                            robot_pose,
                        )
                    )
                    if frontier_candidates:
                        (
                            filtered_frontiers,
                            navigation_frontier_filter,
                        ) = (
                            filter_candidates_by_global_navigation_reachability(
                                frontier_candidates,
                                navigation_reachable,
                                geometric_meta,
                                robot_pose,
                            )
                        )
                        frontier_candidates = filtered_frontiers
                    if (
                        navigation_candidate_filter.get(
                            "rejected_count",
                            0,
                        )
                        > 0
                        or navigation_frontier_filter.get(
                            "rejected_count",
                            0,
                        )
                        > 0
                    ):
                        geometric_candidates = (
                            filtered_candidates
                        )
                        (
                            geometry_image,
                            geometric_meta,
                            geometric_masks,
                        ) = render_geometry(
                            geometric_candidates,
                            frontier_candidates,
                        )
                else:
                    navigation_candidate_filter = {
                        "checked_count": len(
                            geometric_candidates
                        ),
                        "kept_count": 0,
                        "rejected_count": 0,
                        "rejected_candidates": [],
                        "reason": str(reachable_error),
                    }
                    navigation_frontier_filter = dict(
                        navigation_candidate_filter
                    )
                    frontier_candidates = []
            if isinstance(geometric_meta, dict):
                geometric_meta[
                    "global_navigation_candidate_filter"
                ] = dict(navigation_candidate_filter)
                geometric_meta[
                    "global_navigation_frontier_filter"
                ] = dict(navigation_frontier_filter)
                for metadata_key in (
                    "map_source",
                    "incremental_global",
                    "corridor_focus",
                    "geometry_cleanup",
                ):
                    if metadata_key in render_meta:
                        value = render_meta[metadata_key]
                        geometric_meta[metadata_key] = (
                            dict(value)
                            if isinstance(value, dict)
                            else value
                        )
                panorama_road_projection = (
                    bev_snapshot.get(
                        "panorama_road_projection"
                    )
                )
                if isinstance(
                    panorama_road_projection,
                    dict,
                ):
                    geometric_meta[
                        "panorama_road_mapping"
                    ] = dict(panorama_road_projection)
                geometric_candidates = [
                    dict(item)
                    for item in (
                        geometric_meta.get("candidates") or []
                    )
                    if isinstance(item, dict)
                ]
                frontier_candidates = [
                    dict(item)
                    for item in (
                        geometric_meta.get(
                            "frontier_candidates"
                        )
                        or []
                    )
                    if isinstance(item, dict)
                ]
            observation_header = raw_header
        else:
            observation_header = bev_snapshot.get("geometric_header")
            geometry_image = bev_snapshot.get("geometric_image")
            geometric_meta = bev_snapshot.get("geometric_meta")
            geometric_masks = bev_snapshot.get("geometric_masks")
            if panorama_candidates is None:
                geometric_candidates = [
                    dict(item)
                    for item in (
                        bev_snapshot.get(
                            "geometric_candidates",
                        )
                        or []
                    )
                    if isinstance(item, dict)
                ]
            else:
                geometric_candidates = fused_candidates_to_world(
                    panorama_candidates,
                    robot_pose,
                )
            frontier_candidates = [
                dict(item)
                for item in (
                    bev_snapshot.get("frontier_candidates")
                    or []
                )
                if isinstance(item, dict)
            ]

        if (
            geometry_image is None
            or observation_header is None
            or not isinstance(geometric_meta, dict)
        ):
            raise ObservationUnavailableError(
                "autonomous navigation requires fresh Geometric Global "
                "BEV and panorama inputs"
            )

        max_age_s = float(
            getattr(
                self.args,
                "fused_global_map_max_age",
                3.0,
            )
        )
        age_s = max(
            0.0,
            (
                stamp_ns(reference_stamp)
                - stamp_ns(observation_header.stamp)
            )
            / 1e9,
        )
        if age_s > max_age_s:
            raise ObservationUnavailableError(
                "global BEV observations are stale by %.2f s"
                % age_s
            )

        def with_canvas(candidates, meta):
            result = []
            for candidate in candidates:
                item = dict(candidate)
                if (
                    item.get("canvas_u") is None
                    or item.get("canvas_v") is None
                ):
                    try:
                        pixel = world_to_hsgm_pixel(
                            float(item["world_x"]),
                            float(item["world_y"]),
                            meta,
                        )
                    except (KeyError, TypeError, ValueError):
                        pixel = None
                    if pixel is not None:
                        item["canvas_u"] = int(round(pixel[0]))
                        item["canvas_v"] = int(round(pixel[1]))
                result.append(item)
            return result

        geometric_candidates = with_canvas(
            geometric_candidates,
            geometric_meta,
        )
        frontier_candidates = with_canvas(
            frontier_candidates,
            geometric_meta,
        )
        geometry_vlm = annotate_hsgm_candidate_prefixes(
            geometry_image,
            geometric_candidates,
            prefix="P",
        )
        geometry_vlm = annotate_hsgm_candidate_prefixes(
            geometry_vlm,
            frontier_candidates,
            prefix="F",
            marker_style="diamond",
        )

        geometry_number = len(query_images) + 1
        panorama_number = geometry_number + 1
        panorama_road_projection = (
            geometric_meta.get("panorama_road_mapping")
            or {}
        )
        panorama_road_available = bool(
            panorama_road_projection.get("available", False)
        )
        geometry_label = (
            "IMAGE %d GEOMETRIC GLOBAL BEV timestamp=%s "
            "age=%.2fs; world-aligned cumulative geometry only; "
            "built primarily from time-aligned fused Mid-360 + L1 "
            "LiDAR hit/free-ray evidence; isolated spurs and small "
            "disconnected specks are suppressed while continuous "
            "walls and the dominant connected corridor axis near the robot "
            "are retained; each filtered local corridor view is committed "
            "incrementally into this world-aligned global map, which keeps "
            "previously visited corridors as its bounds expand; lateral "
            "side rooms/rays from each local update are intentionally "
            "excluded; never-observed areas are unknown rather than "
            "obstacle; "
            "NO semantic class labels; light gray=confirmed "
            "traversable, black=obstacle, white hatch=unknown; "
            "blue arrow+dot=current robot pose and heading; "
            "colored history line=actual travel path; cyan P# "
            "circles=current short-range fused candidates projected "
            "into this global geometry and sharing the same IDs as "
            "PANORAMA; orange F# diamonds=geometric exploration-frontier "
            "points on confirmed reachable road cells next to unknown space"
        ) % (
            geometry_number,
            format_stamp(observation_header.stamp),
            age_s,
        )
        if panorama_road_available:
            geometry_label += (
                "; semi-transparent GREEN region and green outline=current "
                "road surface visibly observed in the PANORAMA and "
                "ground-projected into this global map; it shows the "
                "geometry-map location corresponding to panorama-visible "
                "road, but does not modify occupied/free masks or replace "
                "LiDAR safety checks"
            )
        else:
            geometry_label += (
                "; no fresh PANORAMA road projection is overlaid in this "
                "frame"
            )
        query_images.append(
            {
                "label": geometry_label,
                "jpeg": self._encode_vlm_image(
                    geometry_vlm,
                    target_width,
                ),
            }
        )
        geometry_ids = sorted(
            int(item["id"])
            for item in geometric_candidates
            if item.get("id") is not None
        )
        frontier_ids = sorted(
            int(item["id"])
            for item in frontier_candidates
            if item.get("id") is not None
        )
        prompt_block = (
            "本轮自主导航使用三张图，输入定义与位置对应关系如下：\n"
            "1) IMAGE 1 CURRENT_FRONT 是机械狗当前前置鱼眼相机 RGB："
            "只覆盖机械狗前方视野，用来确认近处道路、遮挡和目标外观。"
            "图中出现的青色 P# 是当前候选投影到前置相机内的可见部分；"
            "不在前视视野内的候选不会出现在这张图中，这不表示候选不存在。\n"
            "2) IMAGE %d GEOMETRIC GLOBAL BEV 是几何全局地图："
            "固定世界坐标、跨帧维护，主要依据时间对齐后的 "
            "Mid-360 与 L1 双雷达命中/自由射线证据构建；孤立毛刺、"
            "单点噪声和互不连接的小碎片已清理，连续的墙体和成片"
            "障碍、主要道路结构会被保留。每个当前局部图先按主走廊"
            "方向过滤，去掉该次更新中的左右侧门、玻璃穿透射线和"
            "远处房间，再把过滤后的道路与墙面证据增量写入固定世界"
            "坐标的全局地图。地图范围随累计证据逐步扩大，已经走过的"
            "区域和主体通道会持续保留，不会因离开当前画面而消失；"
            "尚未观测到的区域显示为未知，不表示障碍。它只回答"
            "“哪里是可通行/"
            "障碍/未知、全局是否连通、机器人实际走过哪里”。"
            "它不含物体类别；"
            "浅灰可通行、黑障碍、白斜纹未知，蓝色箭头是机器人当前位置"
            "和朝向。青色 P# 是当前近距融合候选投影到全局几何后的位置，"
            "与前置相机和全景中同编号的 P# 是同一个时间快照下的同一个"
            "地面物理点，仅用于跨图核对。橙色菱形 F# 是从几何全局图"
            "可通行区与未知区边界生成的前沿探索点；F# 位于机器人连通"
            "道路上并经过净空与分支间隔检查。当前 P 编号=%s；当前 F 编号=%s。\n"
            "3) IMAGE %d PANORAMA 是当前时刻完整 360 度等距柱状全景："
            "画面中心是机械狗正前方，25%% 是左侧，75%% 是右侧，"
            "左右边缘在机械狗后方相接。青色 P# 是由当前全景、双雷达点云"
            "和局部融合 BEV 生成的同一批候选；它与 IMAGE 1 和 IMAGE %d "
            "上的相同 P# 编号一一对应，不是三套独立编号。"
            "半透明绿色及绿色轮廓是当前全景中实际视觉可见并被识别为"
            "道路/地面的区域；其下的原始场景仍然决定材质、障碍和边界，"
            "绿色不能覆盖黑色障碍或代替雷达安全判断。\n"
            "精确选点与映射规则：\n"
            "A. 如果当前已探索区域及全景图中没有找到目标，并且存在橙色"
            "菱形 F#，优先考虑选择一个能向尚未观测区域推进的 F#，返回 "
            'route_source="frontier"、candidate_id="F#"。F# 不是普通'
            "路面自由点；不得编造不存在的编号。程序会对所选 F# 执行"
            "全局 BEV A* 和 SCAN 安全规划。\n"
            "B. 在全景绿色道路区域内部选择归一化点，返回 "
            'route_source="panorama_road"、panorama_x 和 panorama_y。'
            "panorama_x/y 以整张全景为范围，左上(0,0)、右下(1,1)，"
            "x 向右、y 向下。不需要自己计算世界坐标；后端使用当前"
            "全景相机标定、地面高度、机器人位姿/TF 和射线-地面交点，"
            "把该点精确映射到机器人坐标和几何全局 BEV，再执行连通性"
            "和障碍净空检查。BEV 全局 A* 用于优先路线建议；累计地图"
            "暂时缺少历史连接时不会否决当前帧已验证道路点，最终由 "
            "SCAN 局部规划器完成碰撞检查。不要选择绿色以外的画面、障碍、"
            "墙面、桌面或道路边缘。\n"
            "C. 也可以直接在 IMAGE %d 的浅灰色连通道路内部自由选点，"
            '返回 route_source="geometric"、geometric_x 和 geometric_y。'
            "这两个值以方形地图边框为准，左上角是(0,0)、右下角是(1,1)，"
            "x 从左向右增大，y 从上向下增大；它不能是整张图片包含标题和"
            "图例后的坐标；点击几何道路时也不要把它误写成全景像素。\n"
            "D. 青色圆形 P# 只作为当前局部融合 BEV 候选与全景、几何图"
            "的跨图核对信息，不作为常规离散目标。当前 F# 和 B/C 两类"
            "自由点都不能安全推进任务时，才使用有限旋转或后退。\n"
            "三张图的时间和候选对应关系必须一起使用：全景负责 360 度"
            "真实方向和当前可见道路，前置相机负责前方近景细节，几何地图"
            "负责固定世界位置、历史道路拓扑和全局可达性。不得把全景屏幕"
            "方向直接等同于固定世界坐标；必须结合蓝色机器人箭头及 P# 的"
            "共同编号理解两者位置关系。若目标、道路或候选在三个视角中"
            "暂时不可见，仍可由你选择安全探索点或有限旋转，但不能仅因"
            "一个视角缺失就猜测位置。阅读几何图时以连续的浅灰道路带、"
            "成片障碍边界和连接拓扑为主要依据，不把已被清理机制抑制的"
            "孤立亮点当作主要障碍结构。\n"
            % (
                geometry_number,
                (
                    ", ".join("P%d" % value for value in geometry_ids)
                    or "无"
                ),
                (
                    ", ".join("F%d" % value for value in frontier_ids)
                    or "无"
                ),
                panorama_number,
                geometry_number,
                geometry_number,
            )
        )
        if panorama_road_available:
            prompt_block = (
                "全景路面区域映射说明：图%d中半透明绿色区域及绿色轮廓，"
                "表示全景相机当前实际可见、并被识别为道路/地面的区域。"
                "这些可见路面像素按相机标定射线投影到地面后，再映射到"
                "固定世界坐标几何图，因此绿色覆盖处就是全景中可见路面"
                "在几何图上的对应位置。该层不是新的安全占据图，不会修改"
                "浅灰可通行、黑色障碍或 A* 连通掩膜。"
                "绿色层不能覆盖或否决几何图中的黑色真实障碍。\n"
                % geometry_number
            ) + prompt_block
        return {
            "geometry_number": geometry_number,
            "panorama_number": panorama_number,
            "header": observation_header,
            "geometric_image": geometry_image,
            "geometric_meta": geometric_meta,
            "geometric_masks": geometric_masks,
            "semantic_objects": semantic_objects,
            "geometric_candidates": geometric_candidates,
            "frontier_candidates": frontier_candidates,
            "panorama_road_projection": dict(
                panorama_road_projection
            ),
            "prompt_block": prompt_block,
        }

    def snapshot_vlm_panorama(
        self,
        reference_stamp,
        minimum_stamp_ns=None,
    ):
        with self.lock:
            compressed = getattr(
                self,
                "latest_panorama_compressed",
                None,
            )
            if compressed is not None:
                compressed = bytes(compressed)
                header = self.latest_panorama_compressed_header
            else:
                header = self.latest_panorama_header
            image = (
                None
                if compressed is not None
                or self.latest_panorama_image is None
                else self.latest_panorama_image.copy()
            )
        if header is None:
            return None
        header_stamp_ns = stamp_ns(header.stamp)
        if (
            minimum_stamp_ns is not None
            and header_stamp_ns < int(minimum_stamp_ns)
        ):
            return None
        age_s = max(
            0.0,
            (stamp_ns(reference_stamp) - header_stamp_ns) / 1e9,
        )
        if age_s > self.args.panorama_max_age:
            return None
        if compressed is not None:
            image = cv2.imdecode(
                np.frombuffer(compressed, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                return None
        if image is None:
            return None
        alignment = {}
        aligned = False
        calibration = self.candidate_panorama_calibration()
        if calibration is not None:
            image, alignment = align_panorama_to_body_forward(
                image,
                calibration,
            )
            aligned = True
        return {
            "image": image,
            "header": header,
            "age_s": age_s,
            "alignment": dict(alignment),
            "aligned": aligned,
        }

    def settled_panorama_status(self):
        """Require fresh panorama frames captured after the current stop."""
        now = time.monotonic()
        with self.lock:
            last_odom_monotonic = float(
                getattr(self, "last_odom_monotonic", 0.0)
            )
            motion_ready = bool(
                getattr(self, "motion_ready", False)
            )
            is_moving = bool(
                getattr(self, "is_moving", False)
            )
            stable_since = float(
                getattr(self, "stable_since", 0.0)
            )
            stable_since_monotonic = float(
                getattr(
                    self,
                    "stable_since_monotonic",
                    0.0,
                )
            )
            samples = list(
                getattr(
                    self,
                    "panorama_frame_samples",
                    (),
                )
            )
            header = getattr(
                self,
                "latest_panorama_compressed_header",
                None,
            )
            if header is None:
                header = getattr(
                    self,
                    "latest_panorama_header",
                    None,
                )
            has_panorama = (
                getattr(
                    self,
                    "latest_panorama_compressed",
                    None,
                )
                is not None
                or getattr(
                    self,
                    "latest_panorama_image",
                    None,
                )
                is not None
            )

        result = {
            "ready": False,
            "reason": "",
            "required_stamp_ns": 0,
            "latest_stamp_ns": 0,
            "post_settle_frame_count": 0,
            "required_frame_count": 0,
            "stable_for_s": 0.0,
        }
        if (
            last_odom_monotonic <= 0.0
            or now - last_odom_monotonic > 1.0
        ):
            result["reason"] = "odom_unavailable"
            return result
        if not motion_ready:
            result["reason"] = "motion_settling"
            return result
        if is_moving:
            result["reason"] = "robot_moving"
            return result
        if stable_since <= 0.0 or stable_since_monotonic <= 0.0:
            result["reason"] = "waiting_stable_window"
            return result

        margin_s = max(
            0.0,
            float(
                getattr(
                    self.args,
                    "panorama_post_settle_margin_s",
                    0.25,
                )
            ),
        )
        required_frames = max(
            1,
            int(
                getattr(
                    self.args,
                    "panorama_post_settle_min_frames",
                    2,
                )
            ),
        )
        required_stamp_ns = (
            int(round(stable_since * 1e9))
            + int(round(margin_s * 1e9))
        )
        result.update(
            {
                "required_stamp_ns": required_stamp_ns,
                "required_frame_count": required_frames,
                "stable_for_s": max(
                    0.0,
                    now - stable_since_monotonic,
                ),
            }
        )
        if header is not None:
            try:
                result["latest_stamp_ns"] = stamp_ns(header.stamp)
            except (AttributeError, TypeError, ValueError):
                pass
        if not has_panorama or header is None:
            result["reason"] = "panorama_unavailable"
            return result

        valid_samples = []
        for sample in samples:
            if (
                not isinstance(sample, (tuple, list))
                or len(sample) < 2
            ):
                continue
            source_stamp_ns = int(sample[0])
            received_monotonic = float(sample[1])
            if source_stamp_ns > result["latest_stamp_ns"]:
                result["latest_stamp_ns"] = source_stamp_ns
            if (
                source_stamp_ns >= required_stamp_ns
                and received_monotonic >= stable_since_monotonic
            ):
                valid_samples.append(source_stamp_ns)
        distinct_completed = {
            stamp for stamp in valid_samples if stamp > 0
        }
        result["post_settle_frame_count"] = len(
            distinct_completed
        )
        if len(distinct_completed) < required_frames:
            result["reason"] = "waiting_post_settle_frames"
            return result

        get_clock = getattr(self, "get_clock", None)
        if callable(get_clock):
            try:
                reference_stamp_ns = stamp_ns(
                    get_clock().now().to_msg()
                )
            except (AttributeError, TypeError, ValueError):
                reference_stamp_ns = 0
            max_age = float(
                getattr(self.args, "panorama_max_age", 3.0)
            )
            if (
                reference_stamp_ns > 0
                and result["latest_stamp_ns"] > 0
                and (
                    reference_stamp_ns
                    - result["latest_stamp_ns"]
                )
                / 1e9
                > max_age
            ):
                result["reason"] = "panorama_frames_too_old"
                return result

        result["ready"] = True
        result["reason"] = "ready"
        return result

    def clear_detected_target(self):
        with self.lock:
            had_target = (
                getattr(self, "detected_target", None) is not None
            )
            had_visual_box = (
                getattr(self, "panorama_detected_box", None)
                is not None
            )
            self.detected_target = None
            self.panorama_detected_box = None
            self.hsgm_display_target = None
            if had_target or had_visual_box:
                self.detected_target_revision = int(
                    getattr(self, "detected_target_revision", 0)
                ) + 1
        if had_target or had_visual_box:
            wake_event = getattr(
                self,
                "panorama_overlay_wake_event",
                None,
            )
            if wake_event is not None:
                wake_event.set()
        return had_target

    def remember_panorama_detection_box(
        self,
        detection,
        panorama_snapshot,
    ):
        """Persist the VLM's image-space box independently of 3-D mapping."""
        if not isinstance(detection, dict):
            return None
        panorama_stamp_ns = None
        if (
            isinstance(panorama_snapshot, dict)
            and panorama_snapshot.get("header") is not None
        ):
            panorama_stamp_ns = stamp_ns(
                panorama_snapshot["header"].stamp
            )
        box = {
            "label": str(detection.get("label", "target")),
            "confidence": float(
                detection.get("confidence", 0.0)
            ),
            "bbox_norm": [
                float(value)
                for value in detection.get("bbox_norm") or []
            ],
            "panorama_frame_stamp_ns": panorama_stamp_ns,
            "tracked": False,
        }
        with self.lock:
            self.panorama_detected_box = box
            self.detected_target_revision = int(
                getattr(self, "detected_target_revision", 0)
            ) + 1
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        return dict(box)

    def estimate_panorama_target_distance(
        self,
        detection,
        panorama_snapshot,
    ):
        """Estimate target range before deciding whether map projection is needed."""
        if (
            not isinstance(detection, dict)
            or not isinstance(panorama_snapshot, dict)
            or panorama_snapshot.get("image") is None
        ):
            return None
        bbox = detection.get("bbox_norm")
        image = panorama_snapshot["image"]
        estimate = None
        floor_estimate = None
        calibration = self.candidate_panorama_calibration()
        if calibration is not None:
            ground_height = getattr(
                self,
                "latest_fused_ground_height_m",
                None,
            )
            if ground_height is None:
                ground_height = -abs(
                    float(
                        getattr(
                            self.args,
                            "panorama_camera_height_m",
                            0.45,
                        )
                    )
                )
            try:
                floor_point = panorama_bbox_to_local_ground(
                    calibration,
                    bbox,
                    float(ground_height),
                    min_range_m=0.25,
                    max_range_m=float(
                        getattr(
                            self.args,
                            "panorama_target_max_range_m",
                            15.0,
                        )
                    ),
                )
                if floor_point is not None:
                    floor_range = math.hypot(
                        float(floor_point[0]),
                        float(floor_point[1]),
                    )
                    if (
                        math.isfinite(floor_range)
                        and 0.05 <= floor_range <= 50.0
                    ):
                        floor_estimate = {
                            "distance_m": round(floor_range, 3),
                            "source": (
                                "calibrated_panorama_floor"
                            ),
                            "metric_verified": True,
                            "local_xyz": [
                                round(
                                    float(value),
                                    4,
                                )
                                for value in floor_point[:3]
                            ],
                            "point_count": 0,
                            "cluster_point_count": 0,
                        }
            except Exception as exc:
                self.get_logger().warning(
                    "Panorama floor range estimate failed: %s"
                    % exc
                )
        with self.lock:
            cloud = getattr(self, "latest_cloud", None)
            cloud_header = getattr(
                self,
                "latest_cloud_header",
                None,
            )
            odom = getattr(self, "latest_odom", None)
        if cloud is not None and cloud_header is not None:
            try:
                cloud_stamp = stamp_ns(cloud_header.stamp)
                panorama_stamp = stamp_ns(
                    panorama_snapshot["header"].stamp
                )
                maximum_age_ns = int(
                    max(
                        1.5,
                        float(
                            getattr(
                                self.args,
                                "panorama_max_age",
                                3.0,
                            )
                        ),
                    )
                    * 1e9
                )
                cloud_fresh = (
                    abs(cloud_stamp - panorama_stamp)
                    <= maximum_age_ns
                )
                points = pointcloud_xyz(cloud)
                if (
                    cloud_fresh
                    and points is not None
                    and points.shape[0] >= 2
                ):
                    frame = str(
                        getattr(cloud_header, "frame_id", "")
                        or "body"
                    ).lstrip("/")
                    coordinate_mode = str(
                        getattr(
                            self.args,
                            "fused_cloud_coordinate_frame",
                            "body",
                        )
                        or "body"
                    )
                    points_local = points
                    if frame == "body" and coordinate_mode != "world":
                        if calibration is None:
                            calibration = getattr(
                                self,
                                "panorama_calibration",
                                None,
                            )
                    elif (
                        coordinate_mode == "world"
                        or frame in ("world", "map")
                    ):
                        if odom is not None:
                            position = odom.pose.pose.position
                            points_local = world_xyz_to_robot_local(
                                points,
                                float(position.x),
                                float(position.y),
                                yaw_from_quaternion(
                                    odom.pose.pose.orientation
                                ),
                            )
                            if points_local.size:
                                points_local[:, 2] -= float(
                                    position.z
                                )
                            calibration = (
                                self.candidate_panorama_calibration()
                            )
                    else:
                        target_frame = str(
                            getattr(
                                self.args,
                                "distance_frame",
                                "base",
                            )
                            or "base"
                        ).lstrip("/")
                        if frame == target_frame:
                            calibration = (
                                self.candidate_panorama_calibration()
                            )
                    if calibration is not None:
                        estimate = (
                            estimate_panorama_bbox_lidar_range(
                                calibration,
                                bbox,
                                points_local,
                                image.shape[1],
                                image.shape[0],
                                min_range_m=0.25,
                                max_range_m=float(
                                    getattr(
                                        self.args,
                                        "panorama_target_max_range_m",
                                        15.0,
                                    )
                                ),
                            )
                        )
            except Exception as exc:
                self.get_logger().warning(
                    "Panorama target LiDAR depth estimate failed: %s"
                    % exc
                )

        vlm_estimate = detection.get("estimated_distance_m")
        try:
            vlm_estimate = float(vlm_estimate)
        except (TypeError, ValueError):
            vlm_estimate = None
        if vlm_estimate is not None:
            if not (
                math.isfinite(vlm_estimate)
                and 0.05 <= vlm_estimate <= 50.0
            ):
                vlm_estimate = None
        if estimate is not None:
            estimate["metric_verified"] = True
            if floor_estimate is not None:
                floor_distance = float(
                    floor_estimate["distance_m"]
                )
                lidar_distance = float(estimate["distance_m"])
                estimate["floor_estimated_distance_m"] = (
                    round(floor_distance, 3)
                )
                estimate["floor_lidar_difference_m"] = round(
                    abs(lidar_distance - floor_distance),
                    3,
                )
            if vlm_estimate is not None:
                estimate["vlm_estimated_distance_m"] = round(
                    vlm_estimate,
                    3,
                )
        elif floor_estimate is not None:
            estimate = floor_estimate
            if vlm_estimate is not None:
                estimate["vlm_estimated_distance_m"] = round(
                    vlm_estimate,
                    3,
                )
        elif vlm_estimate is not None:
            estimate = {
                "distance_m": round(vlm_estimate, 3),
                "source": "vlm_estimated",
                "metric_verified": False,
                "point_count": 0,
                "cluster_point_count": 0,
            }
        if estimate is not None:
            with self.lock:
                box = getattr(
                    self,
                    "panorama_detected_box",
                    None,
                )
                if isinstance(box, dict):
                    box = dict(box)
                    box.update(estimate)
                    self.panorama_detected_box = box
        return estimate

    def update_detected_target_from_decision(
        self,
        decision,
        panorama_snapshot,
        *,
        accept_near_target=False,
    ):
        """Persist one VLM panorama target and project its floor contact."""
        detection = parse_panorama_target_detection(
            decision,
            image_width=(
                None
                if panorama_snapshot is None
                else panorama_snapshot["image"].shape[1]
            ),
            image_height=(
                None
                if panorama_snapshot is None
                else panorama_snapshot["image"].shape[0]
            ),
        )
        if detection is None:
            with self.lock:
                existing = getattr(self, "detected_target", None)
                return (
                    None
                    if existing is None
                    else dict(existing)
                )
        min_confidence = float(
            getattr(
                self.args,
                "panorama_target_min_confidence",
                0.60,
            )
        )
        if detection["confidence"] < min_confidence:
            self.get_logger().warning(
                "Ignoring low-confidence panorama target %s: "
                "%.2f < %.2f"
                % (
                    detection["label"],
                    detection["confidence"],
                    min_confidence,
                )
            )
            with self.lock:
                existing = getattr(self, "detected_target", None)
                return (
                    None
                    if existing is None
                    else dict(existing)
                )
        # The image-space box is already useful evidence.  Persist it before
        # attempting calibration/floor projection so a failed 3-D mapping can
        # no longer remove the box the user asked VLM to display.
        self.remember_panorama_detection_box(
            detection,
            panorama_snapshot,
        )
        distance_estimate = self.estimate_panorama_target_distance(
            detection,
            panorama_snapshot,
        )
        near_distance_m = float(
            getattr(
                self.args,
                "panorama_target_near_distance_m",
                4.0,
            )
        )
        if (
            accept_near_target
            and distance_estimate is not None
            and float(distance_estimate["distance_m"])
            <= near_distance_m
        ):
            distance_m = float(distance_estimate["distance_m"])
            distance_source = str(
                distance_estimate.get(
                    "source",
                    "unknown",
                )
            )
            with self.lock:
                box = dict(
                    getattr(
                        self,
                        "panorama_detected_box",
                        {},
                    )
                    or {}
                )
                box.update(
                    {
                        "estimated_distance_m": round(
                            distance_m,
                            3,
                        ),
                        "distance_source": distance_source,
                        "distance_band": "near",
                        "near_target": True,
                        "tracked": False,
                        "world_xyz": [],
                    }
                )
                self.panorama_detected_box = box
                near_target = dict(box)
            self.get_logger().info(
                "Panorama target is already near: %s distance=%.2fm "
                "source=%s; skipping LiDAR-map projection"
                % (
                    detection["label"],
                    distance_m,
                    distance_source,
                )
            )
            return near_target
        if panorama_snapshot is None:
            return None
        calibration = self.candidate_panorama_calibration()
        if calibration is None:
            self.get_logger().warning(
                "Panorama target %s cannot be mapped to the LiDAR map: "
                "shared panorama calibration is unavailable"
                % detection["label"]
            )
            return None
        ground_height = getattr(
            self,
            "latest_fused_ground_height_m",
            None,
        )
        if ground_height is None:
            ground_height = -abs(
                float(
                    getattr(
                        self.args,
                        "panorama_camera_height_m",
                        0.45,
                    )
                )
            )
        try:
            local_point = None
            projection_model = "calibrated_equirectangular_floor"
            if (
                distance_estimate is not None
                and isinstance(
                    distance_estimate.get("local_xyz"),
                    (list, tuple),
                )
                and len(distance_estimate["local_xyz"]) >= 2
            ):
                local_point_values = np.asarray(
                    distance_estimate["local_xyz"][:3],
                    dtype=np.float64,
                )
                if (
                    local_point_values.shape == (3,)
                    and np.isfinite(local_point_values).all()
                ):
                    local_point = local_point_values
                    projection_model = (
                        "calibrated_panorama_floor_geometry"
                    )
            elif distance_estimate is not None:
                local_point = panorama_bbox_to_local_at_range(
                    calibration,
                    detection["bbox_norm"],
                    float(distance_estimate["distance_m"]),
                    ground_height,
                )
                if local_point is not None:
                    projection_model = "calibrated_range_bearing"
            if local_point is None:
                local_point = panorama_bbox_to_local_ground(
                    calibration,
                    detection["bbox_norm"],
                    ground_height,
                    min_range_m=0.25,
                    max_range_m=float(
                        getattr(
                            self.args,
                            "panorama_target_max_range_m",
                            15.0,
                        )
                    ),
                )
            if local_point is None:
                raise RuntimeError(
                    "box-bottom ray does not meet the floor inside "
                    "the allowed range"
                )
            panorama_stamp_ns = stamp_ns(
                panorama_snapshot["header"].stamp
            )
            world_point, debug = self.panorama_target_to_world(
                float(local_point[0]),
                float(local_point[1]),
                panorama_stamp_ns,
                max_distance_m=float(
                    getattr(
                        self.args,
                        "panorama_target_max_range_m",
                        15.0,
                    )
                ),
            )
        except Exception as exc:
            self.get_logger().warning(
                "Panorama target %s was boxed but could not be projected "
                "onto the LiDAR map: %s"
                % (detection["label"], exc)
            )
            return None

        world_point = np.asarray(world_point, dtype=np.float64)
        if distance_estimate is None:
            distance_estimate = {
                "distance_m": round(
                    float(debug["target_distance_m"]),
                    3,
                ),
                "source": "floor_ray_fallback",
                "metric_verified": True,
                "point_count": 0,
                "cluster_point_count": 0,
            }
        detection_range = float(
            distance_estimate["distance_m"]
        )
        near_distance_m = float(
            getattr(
                self.args,
                "panorama_target_near_distance_m",
                4.0,
            )
        )
        distance_band = (
            "near"
            if detection_range <= near_distance_m
            else "far"
        )
        detection_stamp = int(panorama_stamp_ns)
        now = time.time()
        with self.lock:
            previous = (
                None
                if getattr(self, "detected_target", None) is None
                else dict(self.detected_target)
            )
            observations = 1
            smoothed_world = world_point.copy()
            if previous is not None:
                same_label = (
                    str(previous.get("label", "")).strip().casefold()
                    == detection["label"].strip().casefold()
                )
                previous_world = np.asarray(
                    previous.get("world_xyz") or [],
                    dtype=np.float64,
                )
                if (
                    same_label
                    and previous_world.shape == (3,)
                    and np.isfinite(previous_world).all()
                    and float(
                        np.linalg.norm(
                            previous_world[:2] - world_point[:2]
                        )
                    )
                    <= 3.0
                ):
                    observations = int(
                        previous.get("observations", 1)
                    ) + 1
                    smoothed_world = (
                        0.65 * previous_world + 0.35 * world_point
                    )
            target = {
                "label": detection["label"],
                "confidence": detection["confidence"],
                "bbox_norm": list(detection["bbox_norm"]),
                "world_xyz": [
                    round(float(value), 4)
                    for value in smoothed_world
                ],
                "measurement_world_xyz": [
                    round(float(value), 4)
                    for value in world_point
                ],
                "detection_range_m": round(detection_range, 3),
                "estimated_distance_m": round(
                    detection_range,
                    3,
                ),
                "distance_source": str(
                    distance_estimate.get("source", "unknown")
                ),
                "distance_metric_verified": bool(
                    distance_estimate.get(
                        "metric_verified",
                        False,
                    )
                ),
                "distance_band": distance_band,
                "near_target": distance_band == "near",
                "panorama_frame_stamp_ns": detection_stamp,
                "observations": observations,
                "updated_unix_time": now,
                "projection_model": projection_model,
                "robot_origin": list(debug.get("robot_origin") or []),
            }
            self.detected_target = target
            visual_box = getattr(
                self,
                "panorama_detected_box",
                None,
            )
            if isinstance(visual_box, dict):
                visual_box = dict(visual_box)
                visual_box["world_xyz"] = list(
                    target["world_xyz"]
                )
                visual_box["detection_range_m"] = (
                    target["detection_range_m"]
                )
                visual_box["estimated_distance_m"] = (
                    target["estimated_distance_m"]
                )
                visual_box["distance_source"] = (
                    target["distance_source"]
                )
                visual_box["distance_metric_verified"] = (
                    target["distance_metric_verified"]
                )
                visual_box["distance_band"] = (
                    target["distance_band"]
                )
                visual_box["tracked"] = observations > 1
                self.panorama_detected_box = visual_box
            self.hsgm_display_target = None
            result = dict(target)
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        self.get_logger().info(
            "Panorama target mapped to LiDAR map: %s bbox=%s "
            "world=[%.3f, %.3f, %.3f] range=%.2fm source=%s "
            "metric_verified=%s "
            "confidence=%.2f"
            % (
                target["label"],
                target["bbox_norm"],
                target["world_xyz"][0],
                target["world_xyz"][1],
                target["world_xyz"][2],
                detection_range,
                target["distance_source"],
                target["distance_metric_verified"],
                target["confidence"],
            )
        )
        return result

    def detected_target_boxes_for_panorama(
        self,
        image_width,
        image_height,
        frame_stamp_ns=None,
    ):
        """Return the target box, falling back to the VLM's source box."""
        with self.lock:
            target = (
                None
                if getattr(self, "detected_target", None) is None
                else dict(self.detected_target)
            )
            visual_box = (
                None
                if getattr(self, "panorama_detected_box", None)
                is None
                else dict(self.panorama_detected_box)
            )
            odom = getattr(self, "latest_odom", None)

        def box_payload(record):
            if not isinstance(record, dict):
                return []
            bbox = record.get("bbox_norm")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                return []
            try:
                normalized = [float(value) for value in bbox]
            except (TypeError, ValueError):
                return []
            if not all(
                math.isfinite(value) for value in normalized
            ):
                return []
            return [
                {
                    "label": record.get("label", "target"),
                    "confidence": float(
                        record.get("confidence", 0.0)
                    ),
                    "bbox_norm": normalized,
                    "tracked": bool(record.get("tracked", False)),
                    "world_xyz": list(
                        record.get("world_xyz") or []
                    ),
                }
            ]

        fallback = box_payload(visual_box)
        if target is None:
            return fallback
        bbox = target.get("bbox_norm")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return fallback
        try:
            source_stamp = int(
                target.get("panorama_frame_stamp_ns")
            )
        except (TypeError, ValueError):
            source_stamp = None
        if (
            frame_stamp_ns is not None
            and source_stamp is not None
            and int(frame_stamp_ns) == source_stamp
        ):
            record = dict(target)
            record["tracked"] = bool(
                int(target.get("observations", 1)) > 1
            )
            return box_payload(record)
        if odom is None or not target.get("world_xyz"):
            return fallback
        position = odom.pose.pose.position
        world = np.asarray(
            [target["world_xyz"]],
            dtype=np.float64,
        )
        local = world_xyz_to_robot_local(
            world,
            float(position.x),
            float(position.y),
            yaw_from_quaternion(odom.pose.pose.orientation),
        )
        if not local.size:
            return fallback
        local_point = local[0].copy()
        local_point[2] -= float(position.z)
        if math.hypot(
            float(local_point[0]),
            float(local_point[1]),
        ) <= 0.05:
            return fallback
        projected = project_panorama_candidates(
            [
                {
                    "id": 0,
                    "forward_m": float(local_point[0]),
                    "left_m": float(local_point[1]),
                    "radius_m": math.hypot(
                        float(local_point[0]),
                        float(local_point[1]),
                    ),
                    "local_z_m": float(local_point[2]),
                }
            ],
            int(image_width),
            int(image_height),
            calibration=self.candidate_panorama_calibration(),
            preserve_ids=True,
        )
        if not projected:
            return fallback
        current_range = math.hypot(
            float(local_point[0]),
            float(local_point[1]),
        )
        source_range = float(
            target.get("detection_range_m", current_range)
        )
        scale = (
            max(0.30, min(2.20, source_range / current_range))
            if current_range > 0.10
            else 1.0
        )
        original_width = float(bbox[2]) - float(bbox[0])
        original_height = float(bbox[3]) - float(bbox[1])
        box_width = max(0.018, min(0.48, original_width * scale))
        box_height = max(0.022, min(0.82, original_height * scale))
        center_u = float(projected[0]["panorama_x"])
        bottom_v = float(projected[0]["panorama_y"])
        left = max(0.0, min(1.0 - box_width, center_u - box_width * 0.5))
        right = min(1.0, left + box_width)
        bottom = max(0.02, min(1.0, bottom_v))
        top = max(0.0, bottom - box_height)
        if right - left < 0.01 or bottom - top < 0.01:
            return fallback
        return [
            {
                "label": target.get("label", "target"),
                "confidence": float(target.get("confidence", 0.0)),
                "bbox_norm": [
                    round(left, 6),
                    round(top, 6),
                    round(right, 6),
                    round(bottom, 6),
                ],
                "tracked": True,
                "world_xyz": list(target.get("world_xyz") or []),
            }
        ]

    def target_detection_prompt_block(self):
        with self.lock:
            target = (
                None
                if getattr(self, "detected_target", None) is None
                else dict(self.detected_target)
            )
        if target is None:
            return ""
        return (
            "\n系统当前会话已跟踪目标「%s」（置信度 %.2f）。"
            "如果它在本张全景中仍可见，请返回更新后的 detected_target "
            "边界框；不可见时不要编造箱子。导航终点仍由程序在已验证"
            "候选点中选择安全观察位置，不会直接设到目标本体上。\n"
            % (
                target.get("label", "object"),
                float(target.get("confidence", 0.0)),
            )
        )

    def detected_target_payload(self, target):
        if not isinstance(target, dict):
            return None
        return {
            "label": str(target.get("label", "object")),
            "confidence": float(target.get("confidence", 0.0)),
            "bbox_norm": list(target.get("bbox_norm") or []),
            "world_xyz": list(target.get("world_xyz") or []),
            "detection_range_m": target.get("detection_range_m"),
            "estimated_distance_m": target.get(
                "estimated_distance_m"
            ),
            "distance_source": target.get("distance_source"),
            "distance_band": target.get("distance_band"),
            "near_target": bool(target.get("near_target", False)),
            "observations": int(target.get("observations", 1)),
            "panorama_frame_stamp_ns": target.get(
                "panorama_frame_stamp_ns"
            ),
        }

    def select_target_observation_candidate(
        self,
        candidates,
        detected_target,
        robot_pose,
    ):
        if (
            not isinstance(detected_target, dict)
            or detected_target.get("world_xyz") is None
        ):
            return None, {"reason": "no_detected_target"}
        selected, diagnostics = choose_safe_observation_candidate(
            candidates,
            robot_pose,
            detected_target["world_xyz"],
            standoff_m=float(
                getattr(
                    self.args,
                    "panorama_target_standoff_m",
                    1.10,
                )
            ),
            min_target_clearance_m=float(
                getattr(
                    self.args,
                    "panorama_target_min_clearance_m",
                    0.70,
                )
            ),
        )
        if selected is None:
            return None, diagnostics
        selected["observation_target_label"] = str(
            detected_target.get("label", "object")
        )
        return selected, diagnostics

    def observation_goal_payload(
        self,
        selected_candidate,
        diagnostics,
        detected_target,
        original_candidate_id,
    ):
        if not selected_candidate.get("observation_goal"):
            return None
        target_world = list(detected_target.get("world_xyz") or [])
        observation_world = list(
            selected_candidate.get("observation_world_xy") or []
        )
        if len(target_world) >= 2:
            target_world = [
                round(float(target_world[0]), 4),
                round(float(target_world[1]), 4),
                round(
                    float(target_world[2])
                    if len(target_world) > 2
                    else 0.0,
                    4,
                ),
            ]
        if len(observation_world) >= 2:
            observation_world = [
                round(float(observation_world[0]), 4),
                round(float(observation_world[1]), 4),
                round(
                    float(target_world[2])
                    if len(target_world) > 2
                    else 0.0,
                    4,
                ),
            ]
        payload = {
            "target_label": str(
                detected_target.get("label", "object")
            ),
            "target_confidence": float(
                detected_target.get("confidence", 0.0)
            ),
            "target_world_xyz": target_world,
            "observation_world_xyz": observation_world,
            "standoff_m": float(
                diagnostics.get(
                    "standoff_m",
                    detected_target.get(
                        "observation_standoff_m",
                        0.0,
                    ),
                )
            ),
            "candidate_id": int(
                selected_candidate.get("id", -1)
            ),
            "vlm_selected_candidate_id": original_candidate_id,
            "selected_target_distance_m": float(
                selected_candidate.get(
                    "observation_target_distance_m",
                    0.0,
                )
            ),
            "selection_reason": str(
                diagnostics.get("reason", "")
            ),
        }
        return payload

    def observation_unavailable_result(
        self,
        detected_target,
        diagnostics,
        elapsed_ms,
        original_candidate_id,
    ):
        """Fail closed when a detected target has no safe reachable viewpoint."""
        diagnostics = dict(diagnostics or {})
        label = str(detected_target.get("label", "object"))
        reason = (
            "已识别目标“%s”，但当前候选点中不存在同时满足可达性和"
            "安全观察距离的位置；未发布导航目标"
            % label
        )
        with self.lock:
            self.hsgm_display_target = None
            self.selected_panorama_target = None
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        self.get_logger().warning(reason)
        return {
            "ok": True,
            "walkable": False,
            "action": "none",
            "goal_publishing": False,
            "target_source": "safe_observation_unavailable",
            "detected_target": self.detected_target_payload(
                detected_target
            ),
            "observation_goal": None,
            "observation_diagnostics": diagnostics,
            "vlm_selected_candidate_id": original_candidate_id,
            "confidence": max(
                0.0,
                min(
                    1.0,
                    float(detected_target.get("confidence", 0.0)),
                ),
            ),
            "reason": reason[:80],
            "elapsed_ms": round(float(elapsed_ms), 1),
        }

    def panorama_target_prompt(self, object_name):
        """Prompt an independent one-image panorama target check."""
        quoted_name = json.dumps(
            object_name,
            ensure_ascii=False,
        )
        return (
            "你正在执行一次单帧目标存在性检查。只观察 IMAGE 1 当前全景相机"
            "图像，不要使用历史记忆、地图或其他任务信息补全画面。\n"
            "要查找的对象是：" + quoted_name + "。\n"
            "类别判别规则："
            + semantic_object_guidance(object_name)
            + "\n"
            "图像是完整360度等距柱状全景图，中心为机械狗正前方，25%处为"
            "左方，50%处为前方，75%处为右方，左右边缘为后方。\n"
            "只有当目标在当前画面中清晰可见时才能回答存在。必须区分相似"
            "类别和编号，例如“编号3的椅子”不能匹配其他椅子；目标被遮挡、"
            "模糊、过小或无法确认时不得猜测，应返回不存在。\n"
            "请完整扫描整张全景后再判断，不要看到第一个相似轮廓就停止。"
            "如果画面有多个相似候选，选择同时满足上述定义性结构特征、"
            "且边界框完整包住该物体的一个；不能选择门、柜体或其他"
            "干扰物来替代目标。\n"
            "存在时必须返回紧贴目标可见区域的全景归一化边界框，左上角为"
            "(0,0)，右下角为(1,1)，bbox_norm=[left,top,right,bottom]，"
            "底部中心尽量落在目标与地面的可见接触位置。label 必须与用户"
            "查询名称一字不差。还必须用 estimated_distance_m 给出目标可见"
            "表面到机械狗的近似水平距离（米），结合目标视尺寸、透视和桌面/"
            "地面等支撑面判断；物体放在桌上时必须按桌面高度估计，不能把"
            "框底射线延伸到远处地板。无法可靠估计时填 null。不要返回像素"
            "坐标，不要选路，不要输出导航候选点。\n"
            "严格只输出JSON。存在时格式："
            '{"object_exists":true,"answer":"存在","object_name":'
            + quoted_name
            + ',"confidence":0.95,"estimated_distance_m":1.20,'
            '"reason":"简短说明可见依据",'
            '"detected_target":{"label":'
            + quoted_name
            + ',"confidence":0.95,'
            '"bbox_norm":[0.62,0.32,0.66,0.65]}}。'
            "不存在时格式："
            '{"object_exists":false,"answer":"不存在","object_name":'
            + quoted_name
            + ',"confidence":0.90,"reason":"当前全景中未看到该对象",'
            '"detected_target":null}。'
            "object_exists=false 时绝不能附带检测框。"
        )

    def request_autonomous_panorama_target_confirmation(
        self,
        object_name,
        panorama_snapshot,
    ):
        """Run a dedicated native-resolution panorama target check."""
        diagnostics = {
            "object_name": str(object_name),
            "image_width": 0,
            "image_height": 0,
            "found": False,
            "elapsed_ms": 0.0,
        }
        if (
            not str(object_name or "").strip()
            or not isinstance(panorama_snapshot, dict)
            or panorama_snapshot.get("image") is None
            or panorama_snapshot.get("header") is None
        ):
            diagnostics["error"] = "confirmation_panorama_unavailable"
            return None, diagnostics
        source_image = panorama_snapshot["image"]
        if (
            not isinstance(source_image, np.ndarray)
            or source_image.ndim != 3
            or source_image.shape[2] != 3
        ):
            diagnostics["error"] = "confirmation_panorama_invalid"
            return None, diagnostics
        requested_width = int(
            getattr(
                self.args,
                "panorama_target_confirm_image_width",
                1920,
            )
        )
        # Never invent detail by upscaling.  Use the largest source pixels
        # available up to the configured confirmation width.
        image = source_image
        target_width = min(
            int(image.shape[1]),
            requested_width if requested_width > 0 else int(image.shape[1]),
        )
        if target_width != int(image.shape[1]):
            scale = target_width / float(image.shape[1])
            image = cv2.resize(
                image,
                (
                    target_width,
                    max(1, int(round(image.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        quality = int(
            getattr(
                self.args,
                "panorama_target_confirm_jpeg_quality",
                92,
            )
        )
        encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )[1].tobytes()
        diagnostics.update(
            {
                "image_width": int(image.shape[1]),
                "image_height": int(image.shape[0]),
                "jpeg_bytes": len(encoded),
            }
        )
        prompt = self.panorama_target_prompt(object_name) + (
            "\n这是机械狗停稳后专门进行的高分辨率全景目标复核。"
            "请独立检查当前图像，不要受上一轮选路回答或历史地图影响。"
            "主决策即使已经给出了一个候选框，也不代表它正确；请把它当作"
            "不存在的普通背景重新检查整张全景，并重点比较所有相似候选，"
            "绝不为了配合上一轮回答而确认错误目标。"
            "只有清晰看到指定物体时才返回 object_exists=true；"
            "若所谓候选缺少该类别的定义性结构，必须返回 false。"
            "返回框必须是这张完整全景自身归一化坐标，"
            "并尽量给出可靠的距离估计。"
        )
        confirmation_images = [
            {
                "label": (
                    "IMAGE 1 PANORAMA_TARGET_CONFIRM %dx%d "
                    "native high-resolution current panorama; "
                    "normalized pixel coordinates"
                )
                % (
                    int(image.shape[1]),
                    int(image.shape[0]),
                ),
                "jpeg": encoded,
            }
        ]
        started = time.monotonic()
        decision = query_json(
            self.args,
            prompt,
            confirmation_images,
            max_tokens=384,
        )
        diagnostics["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000.0,
            1,
        )
        parsed = parse_panorama_target_response(
            decision,
            object_name,
            image_width=int(image.shape[1]),
            image_height=int(image.shape[0]),
        )
        if parsed is None:
            diagnostics["error"] = "invalid_confirmation_response"
            return None, diagnostics
        diagnostics["found"] = bool(parsed.get("object_exists"))
        diagnostics["confidence"] = float(
            parsed.get("confidence", 0.0)
        )
        diagnostics["reason"] = str(parsed.get("reason", ""))
        if not parsed.get("object_exists"):
            return None, diagnostics
        return parsed, diagnostics

    def select_object_observation_candidate(
        self,
        detected_target,
        robot_pose,
    ):
        """Try local fused candidates, then geometric-map frontier points."""
        diagnostics = {
            "reason": "no_candidate_source_available",
            "sources": {},
        }
        fused_selection = None
        try:
            fused_selection = self.snapshot_live_fused_selection()
            fused_candidates = (
                [dict(item) for item in fused_selection["candidates"]]
                if fused_selection.get("ready")
                else []
            )
            selected, fused_diagnostics = (
                choose_safe_observation_candidate(
                    fused_candidates,
                    robot_pose,
                    detected_target["world_xyz"],
                    standoff_m=float(
                        getattr(
                            self.args,
                            "panorama_target_standoff_m",
                            1.10,
                        )
                    ),
                    min_target_clearance_m=float(
                        getattr(
                            self.args,
                            "panorama_target_min_clearance_m",
                            0.70,
                        )
                    ),
                )
            )
            diagnostics["sources"]["fused_local_bev"] = (
                dict(fused_diagnostics)
            )
            if selected is not None:
                selected["observation_goal"] = True
                selected["selected_map_source"] = "fused_local_bev"
                return (
                    selected,
                    dict(fused_diagnostics),
                    "fused_local_bev",
                )
        except Exception as exc:
            diagnostics["sources"]["fused_local_bev"] = {
                "available": False,
                "reason": "snapshot_error",
                "error": str(exc)[:160],
            }

        try:
            bev_selection = self.snapshot_vlm_bev()
            bev_candidates = [
                dict(item)
                for item in (
                    bev_selection.get("frontier_candidates") or []
                )
                if isinstance(item, dict)
            ]
            selected, bev_diagnostics = (
                choose_safe_observation_candidate(
                    bev_candidates,
                    robot_pose,
                    detected_target["world_xyz"],
                    standoff_m=float(
                        getattr(
                            self.args,
                            "panorama_target_standoff_m",
                            1.10,
                        )
                    ),
                    min_target_clearance_m=float(
                        getattr(
                            self.args,
                            "panorama_target_min_clearance_m",
                            0.70,
                        )
                    ),
                )
            )
            diagnostics["sources"][
                "geometric_global_frontier"
            ] = dict(bev_diagnostics)
            if selected is not None:
                selected["observation_goal"] = True
                selected["selected_map_source"] = (
                    "geometric_global_bev"
                )
                return (
                    selected,
                    dict(bev_diagnostics),
                    "frontier",
                )
        except Exception as exc:
            diagnostics["sources"][
                "geometric_global_frontier"
            ] = {
                "available": False,
                "reason": "snapshot_error",
                "error": str(exc)[:160],
            }

        # Last resort: sample the current overlay-free geometric safety map.
        # This keeps object approach usable when the current local fusion and
        # frontier candidate lists are temporarily empty, while still keeping
        # every returned waypoint on confirmed, connected road.
        try:
            safety_image, safety_meta = (
                self.snapshot_global_bev_safety_geometry()
            )
            if safety_image is not None and safety_meta is not None:
                render_meta = dict(safety_meta)
                render_meta.update(
                    {
                        "robot_x": float(robot_pose[0]),
                        "robot_y": float(robot_pose[1]),
                        "robot_yaw": float(robot_pose[2]),
                    }
                )
                _, _, masks = render_hsgm_base(
                    safety_image,
                    render_meta,
                    output_size=max(
                        128,
                        int(
                            getattr(
                                self.args,
                                "hsgm_output_size",
                                320,
                            )
                        ),
                    ),
                )
                global_candidates = (
                    build_agent_exploration_candidates(
                        masks,
                        render_meta,
                        semantic_objects=[],
                        spatial_memory=[],
                        min_range_m=0.75,
                        max_range_m=float(
                            getattr(
                                self.args,
                                "geometric_click_max_range_m",
                                5.5,
                            )
                        ),
                    )
                )
                selected, global_diagnostics = (
                    choose_safe_observation_candidate(
                        global_candidates,
                        robot_pose,
                        detected_target["world_xyz"],
                        standoff_m=float(
                            getattr(
                                self.args,
                                "panorama_target_standoff_m",
                                1.10,
                            )
                        ),
                        min_target_clearance_m=float(
                            getattr(
                                self.args,
                                "panorama_target_min_clearance_m",
                                0.70,
                            )
                        ),
                    )
                )
                diagnostics["sources"][
                    "global_geometric_safety"
                ] = dict(global_diagnostics)
                if selected is not None:
                    selected["observation_goal"] = True
                    selected["selected_map_source"] = (
                        "global_geometric_safety"
                    )
                    return (
                        selected,
                        dict(global_diagnostics),
                        "global_geometric_safety",
                    )
        except Exception as exc:
            diagnostics["sources"][
                "global_geometric_safety"
            ] = {
                "available": False,
                "reason": "snapshot_error",
                "error": str(exc)[:160],
            }
        diagnostics["reason"] = "no_safe_observation_candidate"
        return None, diagnostics, ""

    def prepare_autonomous_safe_observation(self, result):
        """Turn a detected object into a validated observation waypoint.

        The VLM may select a free geometric point, a global candidate, or a
        panorama candidate.  Autonomous execution must not send that point to
        SCAN when it is actually the detected object itself.  This single
        post-processing boundary replaces every Agent goal with a connected,
        clearance-checked observation waypoint and attaches a fresh global
        A* route.  If no such point exists, execution fails closed.
        """
        if not isinstance(result, dict):
            return result
        if (
            not result.get("agent_mode")
            or not result.get("walkable")
            or result.get("target_source") == "safe_observation_waypoint"
        ):
            return result
        detected_target = result.get("detected_target")
        if (
            not isinstance(detected_target, dict)
            or not detected_target.get("world_xyz")
        ):
            return result

        with self.lock:
            odom = getattr(self, "latest_odom", None)
        if odom is None:
            diagnostics = {
                "available": False,
                "reason": "robot_pose_unavailable",
            }
            return self.observation_unavailable_result(
                detected_target,
                diagnostics,
                result.get("elapsed_ms", 0.0),
                result.get("candidate_id"),
            )
        position = odom.pose.pose.position
        robot_pose = (
            float(position.x),
            float(position.y),
            yaw_from_quaternion(
                odom.pose.pose.orientation
            ),
        )
        selected, diagnostics, selected_source = (
            self.select_object_observation_candidate(
                detected_target,
                robot_pose,
            )
        )
        original_target = list(result.get("target_xyz") or [])
        if selected is None and len(original_target) >= 2:
            # The VLM's direct geometric point was already checked against
            # road connectivity, clearance and global A*, so it is a useful
            # final observation candidate when both candidate lists are empty.
            try:
                seeded_id = -abs(
                    int(result.get("candidate_id"))
                )
            except (TypeError, ValueError):
                seeded_id = -1
            seeded = {
                "id": seeded_id,
                "world_x": float(original_target[0]),
                "world_y": float(original_target[1]),
                "clearance_m": float(
                    result.get("geometric_clearance_m", 0.0)
                ),
                "source": "validated_agent_waypoint",
            }
            seeded_selected, seeded_diagnostics = (
                choose_safe_observation_candidate(
                    [seeded],
                    robot_pose,
                    detected_target["world_xyz"],
                    standoff_m=float(
                        getattr(
                            self.args,
                            "panorama_target_standoff_m",
                            1.10,
                        )
                    ),
                    min_target_clearance_m=float(
                        getattr(
                            self.args,
                            "panorama_target_min_clearance_m",
                            0.70,
                        )
                    ),
                )
            )
            diagnostics = dict(diagnostics)
            diagnostics.setdefault("sources", {})[
                "validated_agent_waypoint"
            ] = dict(seeded_diagnostics)
            if seeded_selected is not None:
                selected = seeded_selected
                selected["selected_map_source"] = (
                    "validated_agent_waypoint"
                )
                selected_source = "validated_agent_waypoint"
                diagnostics = seeded_diagnostics
        if selected is None:
            return self.observation_unavailable_result(
                detected_target,
                diagnostics,
                result.get("elapsed_ms", 0.0),
                result.get("candidate_id"),
            )

        observation_world = list(
            selected.get("observation_world_xy") or []
        )
        if len(observation_world) < 2:
            # This should only occur for a malformed injected candidate.
            # Treat it as an unavailable observation point rather than
            # falling back to the detected object itself.
            return self.observation_unavailable_result(
                detected_target,
                {
                    "available": False,
                    "reason": "observation_world_missing",
                },
                result.get("elapsed_ms", 0.0),
                result.get("candidate_id"),
            )
        safety_image, safety_meta = (
            self.snapshot_global_bev_safety_geometry()
        )
        if safety_image is None or safety_meta is None:
            return self.observation_unavailable_result(
                detected_target,
                {
                    "available": False,
                    "reason": "global_safety_map_unavailable",
                },
                result.get("elapsed_ms", 0.0),
                result.get("candidate_id"),
            )
        render_meta = dict(safety_meta)
        render_meta.update(
            {
                "robot_x": robot_pose[0],
                "robot_y": robot_pose[1],
                "robot_yaw": robot_pose[2],
            }
        )
        _, layout, masks = render_hsgm_base(
            safety_image,
            render_meta,
            output_size=max(
                128,
                int(getattr(self.args, "hsgm_output_size", 320)),
            ),
        )
        planned, plan_error = plan_agent_candidate_global_route(
            {
                "world_x": float(observation_world[0]),
                "world_y": float(observation_world[1]),
            },
            masks,
            render_meta,
            robot_radius_m=float(
                getattr(
                    self.args,
                    "global_plan_robot_radius_m",
                    0.12,
                )
            ),
        )
        if plan_error:
            diagnostics = dict(diagnostics)
            diagnostics["plan_error"] = str(plan_error)
            return self.observation_unavailable_result(
                detected_target,
                diagnostics,
                result.get("elapsed_ms", 0.0),
                result.get("candidate_id"),
            )

        observation_goal = self.observation_goal_payload(
            selected,
            diagnostics,
            detected_target,
            result.get("candidate_id"),
        )
        target_world = [
            float(value)
            for value in detected_target["world_xyz"]
        ]
        if len(target_world) < 3:
            target_world.append(0.0)
        observation_x = float(planned["world_x"])
        observation_y = float(planned["world_y"])
        observation_z = float(
            planned.get(
                "world_z",
                target_world[2],
            )
        )
        observation_distance = math.hypot(
            observation_x - robot_pose[0],
            observation_y - robot_pose[1],
        )
        detected_distance = math.hypot(
            target_world[0] - robot_pose[0],
            target_world[1] - robot_pose[1],
        )
        pixel = world_to_hsgm_pixel(
            observation_x,
            observation_y,
            layout,
        )
        updated = dict(result)
        try:
            selected_candidate_id = int(
                selected.get("id", -1)
            )
        except (TypeError, ValueError):
            selected_candidate_id = -1
        updated.update(
            {
                "candidate_id": selected_candidate_id,
                "target_xyz": [
                    round(observation_x, 4),
                    round(observation_y, 4),
                    round(observation_z, 4),
                ],
                "target_source": "safe_observation_waypoint",
                "selected_map_source": str(selected_source),
                "vlm_route_source": str(
                    result.get("route_source", "")
                ),
                "target_distance_m": round(
                    observation_distance,
                    3,
                ),
                "detected_target_distance_m": round(
                    detected_distance,
                    3,
                ),
                "target_slant_range_m": round(
                    observation_distance,
                    3,
                ),
                "observation_goal": observation_goal,
                "observation_diagnostics": dict(diagnostics),
                "global_plan": candidate_global_plan_payload(
                    planned
                ),
                "coordinate_space": "safe_observation_world",
                "bev_pixel": (
                    []
                    if pixel is None
                    else [int(round(pixel[0])), int(round(pixel[1]))]
                ),
                "geometric_clicked": False,
                "safe_observation_replacement": {
                    "original_target_xyz": original_target,
                    "selected_source": str(selected_source),
                    "standoff_m": float(
                        observation_goal.get("standoff_m", 0.0)
                    ),
                },
            }
        )
        self.get_logger().info(
            "Autonomous object goal replaced with safe observation "
            "waypoint [%.3f, %.3f] from %s; object=[%.3f, %.3f], "
            "range=%.2fm, target clearance=%.2fm"
            % (
                observation_x,
                observation_y,
                selected_source,
                target_world[0],
                target_world[1],
                observation_distance,
                float(
                    observation_goal.get(
                        "selected_target_distance_m",
                        0.0,
                    )
                ),
            )
        )
        return updated

    def candidate_stable_robot_pose(
        self,
        current_pose,
        *,
        pending_motion=False,
    ):
        if current_pose is None:
            return None
        args = getattr(self, "args", None)
        with self.lock:
            anchor = getattr(
                self,
                "candidate_pose_anchor",
                None,
            )
            stationary = not bool(
                getattr(
                    self,
                    "candidate_motion_confirmed",
                    not getattr(self, "motion_ready", False)
                    or getattr(self, "is_moving", False),
                )
            )
            stable_pose = stabilize_candidate_robot_pose(
                anchor,
                current_pose,
                stationary=stationary,
                pending_motion=pending_motion,
                translation_deadband_m=float(
                    getattr(
                        args,
                        "candidate_pose_translation_deadband_m",
                        0.10,
                    )
                ),
                yaw_deadband_deg=float(
                    getattr(
                        args,
                        "candidate_pose_yaw_deadband_deg",
                        3.0,
                    )
                ),
            )
            if stable_pose is not None:
                self.candidate_pose_anchor = stable_pose
            return stable_pose

    def snapshot_live_fusion_sources(self):
        """Capture only currently fresh inputs for one stateless fusion."""
        max_age_s = float(
            getattr(self.args, "fused_source_max_age", 0.85)
        )
        with self.lock:
            compressed = (
                None
                if self.latest_panorama_compressed is None
                else bytes(self.latest_panorama_compressed)
            )
            compressed_header = self.latest_panorama_compressed_header
            raw_panorama = (
                None
                if self.latest_panorama_image is None
                else self.latest_panorama_image.copy()
            )
            raw_panorama_header = self.latest_panorama_header
            local_bev = (
                None
                if self.latest_bev_image is None
                else self.latest_bev_image.copy()
            )
            local_bev_header = self.latest_bev_header
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
            odom = self.latest_odom
            odom_header = (
                None if odom is None else odom.header
            )

        now_header = self.get_clock().now().to_msg()
        now_ns = stamp_ns(now_header)
        with self.lock:
            raw_motion = bool(
                not getattr(self, "motion_ready", False)
                or getattr(self, "is_moving", False)
            )
            if raw_motion:
                self.candidate_motion_confirm_count = int(
                    getattr(
                        self,
                        "candidate_motion_confirm_count",
                        0,
                    )
                ) + 1
            else:
                self.candidate_motion_confirm_count = 0
            candidate_motion_confirmed = bool(
                raw_motion
                and self.candidate_motion_confirm_count >= 3
            )
            self.candidate_motion_confirmed = (
                candidate_motion_confirmed
            )
        robot_pose = None
        try:
            position = odom.pose.pose.position
            robot_pose = self.candidate_stable_robot_pose(
                (
                    float(position.x),
                    float(position.y),
                    yaw_from_quaternion(
                        odom.pose.pose.orientation
                    ),
                ),
                pending_motion=bool(
                    raw_motion
                    and not candidate_motion_confirmed
                ),
            )
        except (AttributeError, TypeError, ValueError):
            robot_pose = None
        source_items = {
            "panorama": compressed_header or raw_panorama_header,
            "local_bev": local_bev_header,
            "lidar": cloud_header,
            "localization": odom_header,
        }
        ages_s = {}
        source_stamps = {}
        missing = []
        for name, header in source_items.items():
            if header is None:
                ages_s[name] = None
                source_stamps[name] = None
                missing.append(name)
                continue
            source_stamp_ns = stamp_ns(header.stamp)
            source_stamps[name] = source_stamp_ns
            age_s = max(
                0.0,
                (now_ns - source_stamp_ns) / 1e9,
            )
            ages_s[name] = round(age_s, 3)
            if age_s > max_age_s:
                missing.append("%s_stale" % name)

        source_key = (
            "fusion-sources",
            tuple(
                (name, source_stamps.get(name))
                for name in (
                    "panorama",
                    "local_bev",
                    "lidar",
                    "localization",
                )
            ),
            tuple(missing),
        )
        snapshot = {
            "ready": not missing,
            "missing_sources": missing,
            "ages_s": ages_s,
            "source_stamps": source_stamps,
            "source_key": source_key,
            "panorama_image": None,
            "panorama_header": (
                compressed_header or raw_panorama_header
            ),
            "local_bev_image": None,
            "local_bev_header": local_bev_header,
            "lidar_points_local": None,
            "cloud_header": cloud_header,
            "odom_header": odom_header,
            "robot_pose": robot_pose,
            "candidate_motion_confirmed": (
                candidate_motion_confirmed
            ),
        }
        panorama = None
        panorama_is_fresh = not any(
            name == "panorama"
            or name.startswith("panorama_")
            for name in missing
        )
        if panorama_is_fresh:
            source_stamp_ns = source_stamps.get("panorama")
            cache_key = (
                source_stamp_ns,
                "compressed" if compressed is not None else "raw",
                len(compressed or b""),
                None if raw_panorama is None else raw_panorama.shape,
            )
            with self.fusion_cache_lock:
                cached = self.current_panorama_decode_cache
                if cached is not None and cached[0] == cache_key:
                    panorama = cached[1]
                else:
                    if compressed is not None:
                        panorama = cv2.imdecode(
                            np.frombuffer(compressed, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                    elif raw_panorama is not None:
                        panorama = raw_panorama
                    self.current_panorama_decode_cache = (
                        cache_key,
                        panorama,
                    )
            if panorama is not None:
                snapshot["panorama_image"] = panorama
                calibration = self.candidate_panorama_calibration()
                if calibration is not None:
                    aligned, alignment = (
                        align_panorama_to_body_forward(
                            panorama,
                            calibration,
                        )
                    )
                    snapshot["panorama_image"] = aligned
                    snapshot["panorama_alignment"] = dict(
                        alignment
                    )
                    snapshot["panorama_aligned"] = True
        if missing:
            return snapshot

        if panorama is None:
            snapshot["ready"] = False
            snapshot["missing_sources"] = ["panorama_decode"]
            return snapshot

        points = pointcloud_xyz(cloud)
        if points is None:
            snapshot["ready"] = False
            snapshot["missing_sources"] = ["lidar_decode"]
            return snapshot
        # /LIO/clouds_lidar is built from FAST-LIO's cloud_registered_body and
        # therefore normally carries robot-local points.  Keep the coordinate
        # contract explicit so a world-aligned replay source can opt in.
        cloud_is_world = (
            getattr(
                self.args,
                "fused_cloud_coordinate_frame",
                "body",
            )
            == "world"
        )
        if cloud_is_world:
            position = odom.pose.pose.position
            points_local = world_xyz_to_robot_local(
                points,
                float(position.x),
                float(position.y),
                yaw_from_quaternion(
                    odom.pose.pose.orientation
                ),
            )
            cloud_transform = {
                "applied": True,
                "from": "world",
                "to": getattr(
                    getattr(self, "args", None),
                    "distance_frame",
                    "base",
                ),
                "source": "odometry_yaw",
            }
        else:
            points_local = points[:, :3]
            target_frame = str(
                getattr(
                    getattr(self, "args", None),
                    "distance_frame",
                    "base",
                )
                or "base"
            ).lstrip("/")
            source_frame = str(
                getattr(cloud_header, "frame_id", "")
                or "body"
            ).lstrip("/")
            cloud_transform = {
                "applied": False,
                "from": source_frame,
                "to": target_frame,
                "source": "cloud_header",
            }
            tf_buffer = getattr(self, "tf_buffer", None)
            if (
                tf_buffer is not None
                and source_frame
                and source_frame != target_frame
            ):
                try:
                    query_time = Time.from_msg(
                        cloud_header.stamp
                    )
                except Exception:
                    query_time = Time()
                try:
                    transform = tf_buffer.lookup_transform(
                        target_frame,
                        source_frame,
                        query_time,
                        timeout=Duration(seconds=0.1),
                    )
                except TransformException:
                    try:
                        transform = tf_buffer.lookup_transform(
                            target_frame,
                            source_frame,
                            Time(),
                            timeout=Duration(seconds=0.1),
                        )
                    except TransformException:
                        transform = None
                if transform is not None:
                    points_local = apply_transform_to_xyz(
                        points_local,
                        transform.transform,
                    )
                    cloud_transform.update(
                        {
                            "applied": True,
                            "source": "tf",
                        }
                    )

        snapshot.update(
            {
                "panorama_image": panorama,
                "local_bev_image": local_bev,
                "lidar_points_local": points_local,
                "cloud_transform": cloud_transform,
            }
        )
        return snapshot

    def _remember_synced_global_bev_locked(self):
        """Cache the newest image/meta pair; caller holds ``self.lock``."""
        image = getattr(self, "latest_global_bev_image", None)
        header = getattr(self, "latest_global_bev_header", None)
        meta = getattr(self, "latest_global_bev_meta", None)
        if image is None or header is None or meta is None:
            return
        try:
            image_stamp = (
                float(header.stamp.sec)
                + float(header.stamp.nanosec) * 1e-9
            )
            meta_stamp = float(meta["stamp"])
        except (AttributeError, KeyError, TypeError, ValueError):
            return
        if abs(image_stamp - meta_stamp) > 0.01:
            return
        self.synced_global_bev_image = image.copy()
        self.synced_global_bev_header = header
        self.synced_global_bev_meta = dict(meta)
        safety_image = getattr(
            self,
            "latest_global_bev_safety_image",
            None,
        )
        safety_header = getattr(
            self,
            "latest_global_bev_safety_header",
            None,
        )
        if safety_image is not None and safety_header is not None:
            try:
                safety_stamp = (
                    float(safety_header.stamp.sec)
                    + float(safety_header.stamp.nanosec) * 1e-9
                )
                meta_stamp = float(meta["stamp"])
            except (
                AttributeError,
                KeyError,
                TypeError,
                ValueError,
            ):
                safety_stamp = None
                meta_stamp = None
            if (
                safety_stamp is not None
                and meta_stamp is not None
                and abs(safety_stamp - meta_stamp) <= 0.01
            ):
                self.synced_global_bev_safety_image = (
                    safety_image.copy()
                )
                self.synced_global_bev_safety_header = (
                    safety_header
                )

    def _consistent_global_bev_locked(self):
        """Return one timestamp-consistent display/safety/metadata group."""

        def stamp_value(header):
            if header is None:
                return None
            try:
                return (
                    float(header.stamp.sec)
                    + float(header.stamp.nanosec) * 1e-9
                )
            except (AttributeError, TypeError, ValueError):
                return None

        latest_raw = getattr(
            self,
            "latest_global_bev_image",
            None,
        )
        latest_raw_header = getattr(
            self,
            "latest_global_bev_header",
            None,
        )
        latest_meta = getattr(
            self,
            "latest_global_bev_meta",
            None,
        )
        latest_safety = getattr(
            self,
            "latest_global_bev_safety_image",
            None,
        )
        latest_safety_header = getattr(
            self,
            "latest_global_bev_safety_header",
            None,
        )
        synced_raw = getattr(
            self,
            "synced_global_bev_image",
            None,
        )
        synced_raw_header = getattr(
            self,
            "synced_global_bev_header",
            None,
        )
        synced_meta = getattr(
            self,
            "synced_global_bev_meta",
            None,
        )
        synced_safety = getattr(
            self,
            "synced_global_bev_safety_image",
            None,
        )
        synced_safety_header = getattr(
            self,
            "synced_global_bev_safety_header",
            None,
        )

        def valid_group(
            raw_image,
            raw_header,
            meta,
            safety_image,
            safety_header,
            *,
            require_safety,
        ):
            if (
                raw_image is None
                or raw_header is None
                or not isinstance(meta, dict)
                or "stamp" not in meta
            ):
                return False
            raw_stamp = stamp_value(raw_header)
            try:
                meta_stamp = float(meta["stamp"])
            except (TypeError, ValueError):
                return False
            if (
                raw_stamp is None
                or abs(raw_stamp - meta_stamp) > 0.01
            ):
                return False
            if safety_image is None or safety_header is None:
                return not require_safety
            safety_stamp = stamp_value(safety_header)
            return bool(
                safety_stamp is not None
                and abs(safety_stamp - meta_stamp) <= 0.01
                and np.asarray(safety_image).shape[:2]
                == np.asarray(raw_image).shape[:2]
            )

        for (
            raw_image,
            raw_header,
            meta,
            safety_image,
            safety_header,
        ) in (
            (
                latest_raw,
                latest_raw_header,
                latest_meta,
                latest_safety,
                latest_safety_header,
            ),
            (
                synced_raw,
                synced_raw_header,
                synced_meta,
                synced_safety,
                synced_safety_header,
            ),
        ):
            if valid_group(
                raw_image,
                raw_header,
                meta,
                safety_image,
                safety_header,
                require_safety=True,
            ):
                return (
                    raw_image,
                    safety_image,
                    raw_header,
                    meta,
                )

        # Fail closed until one complete display/safety/metadata group has
        # arrived.  Recovering occupancy from the annotated display image
        # makes its road contours and candidate markers look like obstacles;
        # a partial publish at startup would otherwise make the geometric
        # outline jump for one render.
        return None, None, None, None

    def snapshot_global_bev_geometry(self):
        """Return the current raw global image and metadata for safety checks."""
        with self.lock:
            image = getattr(
                self,
                "latest_global_bev_image",
                None,
            )
            meta = getattr(
                self,
                "latest_global_bev_meta",
                None,
            )
            header = getattr(
                self,
                "latest_global_bev_header",
                None,
            )
            image = None if image is None else image.copy()
            meta = None if meta is None else dict(meta)
            synced_image = getattr(
                self,
                "synced_global_bev_image",
                None,
            )
            synced_header = getattr(
                self,
                "synced_global_bev_header",
                None,
            )
            synced_meta = getattr(
                self,
                "synced_global_bev_meta",
                None,
            )
            synced_image = (
                None
                if synced_image is None
                else synced_image.copy()
            )
            synced_meta = (
                None
                if synced_meta is None
                else dict(synced_meta)
            )
        if image is None or meta is None:
            image = synced_image
            meta = synced_meta
            header = synced_header
        if image is None or meta is None:
            return None, None
        if header is not None and "stamp" in meta:
            try:
                image_stamp = (
                    float(header.stamp.sec)
                    + float(header.stamp.nanosec) * 1e-9
                )
                meta_stamp = float(meta["stamp"])
                if abs(image_stamp - meta_stamp) > 0.25:
                    image = synced_image
                    meta = synced_meta
                    header = synced_header
                    if image is None or meta is None:
                        return None, None
                    image_stamp = (
                        float(header.stamp.sec)
                        + float(header.stamp.nanosec) * 1e-9
                    )
                    meta_stamp = float(meta["stamp"])
                    if abs(image_stamp - meta_stamp) > 0.25:
                        return None, None
                current_stamp = self.get_clock().now().to_msg()
                current_s = (
                    float(current_stamp.sec)
                    + float(current_stamp.nanosec) * 1e-9
                )
                max_age_s = float(
                    getattr(
                        self.args,
                        "fused_global_map_max_age",
                        3.0,
                    )
                )
                if current_s - image_stamp > max_age_s:
                    return None, None
            except (AttributeError, TypeError, ValueError):
                return None, None
        return image, meta

    def snapshot_global_bev_safety_geometry(self):
        """Return the overlay-free global map when it matches global metadata."""
        fallback_image, meta = self.snapshot_global_bev_geometry()
        if fallback_image is None or meta is None:
            return None, None
        with self.lock:
            safety_image = getattr(
                self,
                "latest_global_bev_safety_image",
                None,
            )
            safety_header = getattr(
                self,
                "latest_global_bev_safety_header",
                None,
            )
            synced_image = getattr(
                self,
                "synced_global_bev_safety_image",
                None,
            )
            synced_header = getattr(
                self,
                "synced_global_bev_safety_header",
                None,
            )
            safety_image = (
                None if safety_image is None else safety_image.copy()
            )
            synced_image = (
                None if synced_image is None else synced_image.copy()
            )
        try:
            meta_stamp = float(meta["stamp"])
        except (KeyError, TypeError, ValueError):
            return fallback_image, meta
        for image, header in (
            (safety_image, safety_header),
            (synced_image, synced_header),
        ):
            if (
                image is None
                or header is None
            ):
                continue
            try:
                header_stamp = (
                    float(header.stamp.sec)
                    + float(header.stamp.nanosec) * 1e-9
                )
            except (
                AttributeError,
                TypeError,
                ValueError,
            ):
                continue
            if abs(header_stamp - meta_stamp) <= 0.25:
                return image, meta
        return fallback_image, meta


    def _fused_local_bev_options(self):
        grid_size = int(
            getattr(self.args, "fused_local_bev_size", 120)
        )
        display_size = int(
            getattr(
                self.args,
                "fused_local_bev_display_size",
                grid_size,
            )
        )
        local_bev_range_m = float(
            getattr(self.args, "bev_range_m", 9.0)
        )
        fused_range_m = float(
            getattr(
                self.args,
                "fused_local_bev_range_m",
                min(local_bev_range_m, 6.0),
            )
        )
        required_clearance_m = float(
            getattr(
                self.args,
                "fused_candidate_clearance_m",
                0.18,
            )
        )
        panorama_max_range_m = float(
            getattr(
                self.args,
                "panorama_candidate_max_range_m",
                2.95,
            )
        )
        max_range_m = float(
            getattr(
                self.args,
                "fused_candidate_max_range_m",
                min(panorama_max_range_m, 2.95),
            )
        )
        max_range_m = min(max_range_m, panorama_max_range_m)
        return {
            # Astra's Go2 candidate top-down grid is 120 x 120 at 5 cm
            # (a 6 m square).  The published view can be enlarged while the
            # physical resolvability remains identical.
            "size": grid_size,
            "display_size": display_size,
            "range_m": fused_range_m,
            "local_bev_range_m": local_bev_range_m,
            "min_range_m": float(
                getattr(
                    self.args,
                    "panorama_candidate_min_range_m",
                0.35,
                )
            ),
            "max_range_m": max_range_m,
            "max_candidates": int(
                getattr(
                    self.args,
                    "fused_candidate_max_count",
                    10,
                )
            ),
            "required_clearance_m": required_clearance_m,
            "min_spacing_m": float(
                getattr(
                    self.args,
                    "panorama_candidate_min_spacing_m",
                    0.60,
                )
            ),
            "camera_height_m": float(
                getattr(
                    self.args,
                    "panorama_camera_height_m",
                    0.45,
                )
            ),
            "horizon_fraction": float(
                getattr(
                    self.args,
                    "panorama_horizon_fraction",
                    0.5,
                )
            ),
            "forward_offset_deg": float(
                getattr(
                    self.args,
                    "panorama_forward_offset_deg",
                    0.0,
                )
            ),
            "cluster_count": int(
                getattr(
                    self.args,
                    "fused_candidate_cluster_count",
                    10,
                )
            ),
            "cluster_iterations": int(
                getattr(
                    self.args,
                    "fused_candidate_cluster_iterations",
                    64,
                )
            ),
            "cluster_seed": int(
                getattr(
                    self.args,
                    "fused_candidate_cluster_seed",
                    42,
                )
            ),
        }

    def candidate_panorama_calibration(self):
        """Return the shared calibration expressed in the candidate frame."""
        calibration = getattr(
            self,
            "panorama_calibration",
            None,
        )
        if calibration is None:
            return None
        target_frame = str(
            getattr(
                getattr(self, "args", None),
                "distance_frame",
                "base",
            )
            or "base"
        ).lstrip("/")
        if target_frame == "body":
            return calibration
        tf_buffer = getattr(self, "tf_buffer", None)
        if tf_buffer is not None:
            try:
                transform = tf_buffer.lookup_transform(
                    target_frame,
                    "body",
                    Time(),
                    timeout=Duration(seconds=0.1),
                )
                base_from_body = np.eye(4, dtype=np.float64)
                base_from_body[:3, :3] = quaternion_matrix(
                    transform.transform.rotation
                )
                base_from_body[:3, 3] = [
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                ]
                return transform_panorama_calibration(
                    calibration,
                    base_from_body,
                )
            except TransformException:
                pass
        return calibration

    def panorama_road_candidate_support_mask(
        self,
        snapshot,
        result,
        options,
    ):
        """Return candidate-grid cells supported by the current road paint."""
        summary = {
            "enabled": bool(
                getattr(
                    self.args,
                    "panorama_road_segmentation",
                    False,
                )
            ),
            "available": False,
            "checked_count": 0,
            "kept_count": 0,
            "rejected_count": 0,
            "reason": "",
        }
        if not summary["enabled"]:
            summary["reason"] = "panorama_road_segmentation_disabled"
            return None, summary
        worker = getattr(
            self,
            "panorama_road_segmenter",
            None,
        )
        if worker is None:
            summary["reason"] = "panorama_road_segmentation_unavailable"
            return None, summary
        frame_stamp_ns = (
            snapshot.get("source_stamps") or {}
        ).get("panorama")
        road_result = worker.latest_result(
            max_age_s=float(
                getattr(
                    self.args,
                    "panorama_road_max_mask_age",
                    0.75,
                )
            ),
            frame_stamp_ns=frame_stamp_ns,
        )
        if road_result is None:
            summary["reason"] = "fresh_panorama_road_mask_unavailable"
            return None, summary
        calibration = self.candidate_panorama_calibration()
        if calibration is None:
            summary["reason"] = "panorama_calibration_unavailable"
            return None, summary
        ground_height = result.get("lidar_ground_z")
        if ground_height is None:
            summary["reason"] = "local_ground_height_unavailable"
            return None, summary
        road_mask = self.refined_panorama_road_mask(
            road_result.mask
        )
        points, projection = panorama_road_mask_to_local_points(
            road_mask,
            calibration,
            ground_height,
            min_range_m=float(
                getattr(
                    self.args,
                    "panorama_road_min_range_m",
                    0.35,
                )
            ),
            max_range_m=float(options["range_m"]) / 2.0,
            sample_width=int(
                getattr(
                    self.args,
                    "panorama_road_map_sample_width",
                    320,
                )
            ),
        )
        support, raster = (
            rasterize_panorama_road_points_to_local_mask(
                points,
                size=int(options["size"]),
                range_m=float(options["range_m"]),
                close_kernel_cells=3,
            )
        )
        summary.update(
            {
                "available": True,
                "road_mask_sequence": int(road_result.sequence),
                "road_mask_age_s": round(
                    max(
                        0.0,
                        time.monotonic()
                        - road_result.source_monotonic,
                    ),
                    3,
                ),
                "projection": dict(projection),
                "rasterization": dict(raster),
                "reason": (
                    ""
                    if np.any(support)
                    else (
                        raster.get("reason")
                        or projection.get("reason")
                        or "empty_road_support"
                    )
                ),
            }
        )
        return support, summary

    def build_fusion_outputs_from_snapshot(self, snapshot):
        options = self._fused_local_bev_options()
        panorama_calibration = (
            self.candidate_panorama_calibration()
        )
        panorama_image = snapshot.get("panorama_image")
        global_image, global_meta = (
            self.snapshot_global_bev_safety_geometry()
        )
        global_obstacle_clearance_m = min(
            options["required_clearance_m"],
            max(
                0.0,
                float(
                    getattr(
                        self.args,
                        "fused_global_obstacle_clearance_m",
                        0.10,
                    )
                ),
            ),
        )
        global_sampling_mask = global_bev_local_sampling_mask(
            options["size"],
            options["range_m"],
            snapshot.get("robot_pose"),
            global_image,
            global_meta,
            obstacle_clearance_m=global_obstacle_clearance_m,
        )
        if panorama_image is not None:
            evidence_key = (
                (snapshot.get("source_stamps") or {}).get(
                    "panorama"
                ),
                options["max_range_m"],
                options["camera_height_m"],
                options["horizon_fraction"],
            )
            with self.fusion_cache_lock:
                cached = self.current_panorama_evidence_cache
                if cached is not None and cached[0] == evidence_key:
                    panorama_evidence = cached[1]
                else:
                    panorama_evidence = panorama_ground_evidence(
                        panorama_image,
                        max_range_m=options["max_range_m"],
                        camera_height_m=options["camera_height_m"],
                        horizon_fraction=options["horizon_fraction"],
                    )
                    self.current_panorama_evidence_cache = (
                        evidence_key,
                        panorama_evidence,
                    )
            result = build_fused_local_bev(
                panorama_image,
                snapshot.get("local_bev_image"),
                snapshot.get("lidar_points_local"),
                panorama_evidence=panorama_evidence,
                sampling_allowed_mask=global_sampling_mask,
                **options,
            )
        else:
            result = build_fused_local_bev(
                None,
                snapshot.get("local_bev_image"),
                snapshot.get("lidar_points_local"),
                sampling_allowed_mask=global_sampling_mask,
                **options,
            )
        global_filter = {
            "available": global_image is not None
            and global_meta is not None,
            "checked_count": 0,
            "kept_count": 0,
            "rejected_count": 0,
            "reason": "fusion_unavailable",
        }
        with self.lock:
            motion_ready = bool(
                getattr(self, "motion_ready", False)
            )
            robot_moving = bool(
                snapshot.get(
                    "candidate_motion_confirmed",
                    not motion_ready
                    or bool(getattr(self, "is_moving", False)),
                )
            )
        if result.get("ready"):
            (
                road_support_mask,
                panorama_road_filter,
            ) = self.panorama_road_candidate_support_mask(
                snapshot,
                result,
                options,
            )
        else:
            road_support_mask = None
            panorama_road_filter = {
                "enabled": bool(
                    getattr(
                        self.args,
                        "panorama_road_segmentation",
                        False,
                    )
                ),
                "available": False,
                "checked_count": 0,
                "kept_count": 0,
                "rejected_count": 0,
                "reason": "fusion_unavailable",
            }
        with self.fusion_cache_lock:
            stabilizer = getattr(
                self,
                "astra_candidate_stabilizer",
                None,
            )
            required_road_mask = None
            if panorama_road_filter["enabled"]:
                required_road_mask = road_support_mask
                if required_road_mask is None:
                    required_road_mask = np.zeros(
                        (int(options["size"]),) * 2,
                        dtype=bool,
                    )
            if result.get("ready"):
                local_candidates = [
                    dict(item)
                    for item in result.get("candidates") or []
                ]
                (
                    result["candidates"],
                    global_filter,
                ) = filter_fused_candidates_with_global_bev(
                    result.get("candidates") or [],
                    snapshot.get("robot_pose"),
                    global_image,
                    global_meta,
                    obstacle_clearance_m=global_obstacle_clearance_m,
                )
                safety_mask = (
                    None
                    if global_sampling_mask is None
                    else result.get("candidate_allowed_mask")
                )
                stability_mask = result.get(
                    "candidate_stability_mask"
                )
                if stability_mask is not None:
                    stability_mask = np.asarray(
                        stability_mask,
                        dtype=bool,
                    ).copy()
                if safety_mask is not None:
                    safety_mask = safety_mask.copy()
                    kept_ids = {
                        int(item["id"])
                        for item in result["candidates"]
                        if item.get("id") is not None
                    }
                    for item in local_candidates:
                        if int(item["id"]) in kept_ids:
                            continue
                        col, row = item["fused_bev_pixel"]
                        if (
                            0 <= int(row) < safety_mask.shape[0]
                            and 0
                            <= int(col)
                            < safety_mask.shape[1]
                        ):
                            safety_mask[int(row), int(col)] = False
                        if (
                            stability_mask is not None
                            and 0 <= int(row)
                            < stability_mask.shape[0]
                            and 0 <= int(col)
                            < stability_mask.shape[1]
                        ):
                            stability_mask[int(row), int(col)] = False
                if panorama_road_filter["enabled"]:
                    checked = [
                        dict(item)
                        for item in result["candidates"]
                    ]
                    kept = []
                    for item in checked:
                        col, row = item["fused_bev_pixel"]
                        supported = bool(
                            road_support_mask is not None
                            and 0 <= int(row)
                            < road_support_mask.shape[0]
                            and 0 <= int(col)
                            < road_support_mask.shape[1]
                            and road_support_mask[int(row), int(col)]
                        )
                        if supported:
                            kept.append(item)
                    panorama_road_filter.update(
                        {
                            "checked_count": len(checked),
                            "kept_count": len(kept),
                            "rejected_count": (
                                len(checked) - len(kept)
                            ),
                        }
                    )
                    result["candidates"] = kept
                    if safety_mask is not None:
                        result["candidate_allowed_mask"] = (
                            safety_mask & required_road_mask
                        )
                if stabilizer is not None:
                    result["candidates"] = stabilizer.update(
                        result,
                        result["candidates"],
                        safety_mask,
                        time.monotonic(),
                        moving=robot_moving,
                        required_mask=required_road_mask,
                        stability_mask=stability_mask,
                        safety_grace_frames=4,
                    )
                else:
                    for candidate_index, candidate in enumerate(
                        result["candidates"],
                        1,
                    ):
                        candidate["id"] = candidate_index
                        candidate["label"] = "g%d" % candidate_index
            else:
                # Do not destroy confirmed anchors for a one-frame source
                # outage.  ``snapshot_live_fused_selection`` holds only the
                # same robot-local anchors within the stability deadline;
                # the stabilizer itself expires them on the next fresh frame.
                result["candidates"] = []
            result["global_bev_filter"] = dict(global_filter)
            result["panorama_road_filter"] = dict(
                panorama_road_filter
            )
            result["branch_aggregation"] = {
                "mode": (
                    "astra_direct_kmeans_centers_with_project_tracking"
                ),
                "cluster_count": int(options["cluster_count"]),
                "min_spacing_m": float(options["min_spacing_m"]),
            }
        if not result["ready"]:
            snapshot_missing = snapshot.get("missing_sources") or []
            if snapshot_missing:
                result["missing_sources"] = list(snapshot_missing)
                result["image"] = render_fused_local_bev(result)
            candidates = []
            source = "fusion unavailable: %s" % (
                ", ".join(result.get("missing_sources") or [])
                or "insufficient current evidence"
            )
        else:
            projected = project_panorama_candidates(
                result["candidates"],
                int(snapshot["panorama_image"].shape[1]),
                int(snapshot["panorama_image"].shape[0]),
                calibration=panorama_calibration,
                ground_height_m=result.get("lidar_ground_z"),
                preserve_ids=True,
            )
            panorama_stamp_ns = int(
                snapshot["source_stamps"]["panorama"]
            )
            candidates = []
            for item in projected:
                stored = dict(item)
                stored["panorama_frame_stamp_ns"] = (
                    panorama_stamp_ns
                )
                stored["fusion_source_stamps_ns"] = dict(
                    snapshot["source_stamps"]
                )
                candidates.append(stored)
            # Keep candidate numbers identical in the fused BEV and panorama.
            result["candidates"] = [
                dict(item) for item in candidates
            ]
            result["image"] = render_fused_local_bev(result)
            source = (
                "current panorama + LiDAR + local BEV fusion; "
                "Astra K-means++ candidates"
            )

        revision = (
            result["ready"],
            snapshot.get("source_key"),
            tuple(result.get("missing_sources") or []),
            tuple(
                (
                    int(item.get("id", -1)),
                    round(float(item.get("forward_m", 0.0)), 3),
                    round(float(item.get("left_m", 0.0)), 3),
                )
                for item in result.get("candidates") or []
            ),
            bool(global_filter.get("available")),
            int(global_filter.get("rejected_count", 0)),
            bool(panorama_road_filter.get("available")),
            int(panorama_road_filter.get("checked_count", 0)),
            int(panorama_road_filter.get("kept_count", 0)),
            int(panorama_road_filter.get("rejected_count", 0)),
        )
        meta = {
            "ready": bool(result["ready"]),
            "missing_sources": list(
                result.get("missing_sources") or []
            ),
            "source_ages_s": dict(snapshot.get("ages_s") or {}),
            "source_stamps_ns": dict(
                snapshot.get("source_stamps") or {}
            ),
            "candidate_count": len(candidates),
            "candidate_max_range_m": options["max_range_m"],
            "candidate_required_clearance_m": options[
                "required_clearance_m"
            ],
            "candidate_grid_size": int(
                result.get("size", options["size"])
            ),
            "candidate_display_size": int(
                result.get(
                    "display_size",
                    options.get("display_size", options["size"]),
                )
            ),
            "candidate_grid_range_m": float(
                result.get("range_m", options["range_m"])
            ),
            "candidate_grid_resolution_m": (
                float(options["range_m"])
                / float(options["size"])
            ),
            "local_bev_source_range_m": options.get(
                "local_bev_range_m"
            ),
            "candidate_builder": (
                "astra_direct_kmeans_pp_centers"
            ),
            "candidate_stability": dict(
                result.get("candidate_stability") or {}
            ),
            "global_bev_filter": dict(global_filter),
            "panorama_road_filter": dict(
                panorama_road_filter
            ),
            "panorama_projection_model": (
                "calibrated_equirectangular"
                if panorama_calibration is not None
                else "height_horizon_equirectangular"
            ),
            "panorama_calibration_loaded": bool(
                panorama_calibration is not None
            ),
            "panorama_calibration_error": str(
                getattr(
                    self,
                    "panorama_calibration_error",
                    "",
                )
            ),
            "cloud_transform": dict(
                snapshot.get("cloud_transform") or {}
            ),
            "resolution_m": result.get("resolution_m"),
            "stateless_current_frame": True,
        }
        return result, candidates, source, revision, meta

    def update_candidate_warmup(
        self,
        *,
        stationary,
        frame_ready,
        frame_key,
        now_s,
    ):
        """Track consecutive post-stop fusion frames before Agent queries."""
        now_value = float(now_s)
        with self.lock:
            stable_anchor = (
                float(
                    getattr(
                        self,
                        "stable_since_monotonic",
                        0.0,
                    )
                )
                if stationary
                else 0.0
            )
            previous_anchor = float(
                getattr(
                    self,
                    "candidate_warmup_stable_anchor_monotonic",
                    0.0,
                )
            )
            if not stationary or stable_anchor <= 0.0:
                self.candidate_warmup_stable_anchor_monotonic = 0.0
                self.candidate_warmup_last_frame_key = None
                self.candidate_warmup_frame_count = 0
                self.candidate_warmup_last_update_monotonic = 0.0
                self.candidate_warmup_last_frame_ready = False
            else:
                if abs(previous_anchor - stable_anchor) > 1e-6:
                    self.candidate_warmup_stable_anchor_monotonic = (
                        stable_anchor
                    )
                    self.candidate_warmup_last_frame_key = None
                    self.candidate_warmup_frame_count = 0
                    self.candidate_warmup_last_update_monotonic = 0.0
                    self.candidate_warmup_last_frame_ready = False
                if frame_ready:
                    self.candidate_warmup_last_frame_ready = True
                else:
                    self.candidate_warmup_last_frame_ready = False
                    last_update = float(
                        getattr(
                            self,
                            "candidate_warmup_last_update_monotonic",
                            0.0,
                        )
                    )
                    grace_s = max(
                        0.5,
                        2.0
                        * float(
                            getattr(
                                getattr(self, "args", None),
                                "fused_source_max_age",
                                0.85,
                            )
                        ),
                    )
                    if (
                        last_update <= 0.0
                        or now_value - last_update > grace_s
                    ):
                        self.candidate_warmup_last_frame_key = None
                        self.candidate_warmup_frame_count = 0
                        self.candidate_warmup_last_update_monotonic = (
                            0.0
                        )
                if frame_ready:
                    try:
                        normalized_key = tuple(frame_key)
                    except TypeError:
                        normalized_key = (frame_key,)
                    if (
                        self.candidate_warmup_last_frame_key
                        != normalized_key
                    ):
                        self.candidate_warmup_frame_count = int(
                            getattr(
                                self,
                                "candidate_warmup_frame_count",
                                0,
                            )
                        ) + 1
                        self.candidate_warmup_last_frame_key = (
                            normalized_key
                        )
                        self.candidate_warmup_last_update_monotonic = (
                            now_value
                        )
            required = max(
                1,
                int(
                    getattr(
                        getattr(self, "args", None),
                        "fused_stability_confirm_frames",
                        4,
                    )
                ),
            )
            completed = int(
                getattr(
                    self,
                    "candidate_warmup_frame_count",
                    0,
                )
            )
            return {
                "ready": bool(
                    stationary
                    and frame_ready
                    and completed >= required
                ),
                "completed_frames": completed,
                "required_frames": required,
                "stable_anchor_monotonic": round(stable_anchor, 4),
                "last_update_monotonic": round(
                    float(
                        getattr(
                            self,
                            "candidate_warmup_last_update_monotonic",
                            0.0,
                        )
                    ),
                    4,
                ),
                "frame_ready": bool(frame_ready),
            }

    def settled_candidate_status(self, panorama_gate=None):
        """Require a completed candidate warm-up after the current stop."""
        window = (
            dict(panorama_gate)
            if isinstance(panorama_gate, dict)
            else {}
        )
        with self.lock:
            last_odom_monotonic = float(
                getattr(self, "last_odom_monotonic", 0.0)
            )
            motion_ready = bool(
                getattr(self, "motion_ready", False)
            )
            is_moving = bool(
                getattr(self, "is_moving", False)
            )
            stable_since_monotonic = float(
                getattr(
                    self,
                    "stable_since_monotonic",
                    0.0,
                )
            )
            stable_anchor = float(
                getattr(
                    self,
                    "candidate_warmup_stable_anchor_monotonic",
                    0.0,
                )
            )
            completed = int(
                getattr(
                    self,
                    "candidate_warmup_frame_count",
                    0,
                )
            )
            last_update = float(
                getattr(
                    self,
                    "candidate_warmup_last_update_monotonic",
                    0.0,
                )
            )
            last_frame_ready = bool(
                getattr(
                    self,
                    "candidate_warmup_last_frame_ready",
                    True,
                )
            )
            required = max(
                1,
                int(
                    getattr(
                        getattr(self, "args", None),
                        "fused_stability_confirm_frames",
                        4,
                    )
                ),
            )
        now = time.monotonic()
        result = {
            "ready": False,
            "reason": "",
            "completed_frames": completed,
            "required_frames": required,
            "stable_for_s": max(
                0.0,
                now - stable_since_monotonic,
            )
            if stable_since_monotonic > 0.0
            else 0.0,
        }
        if window and not window.get("ready"):
            result["reason"] = str(
                window.get("reason") or "panorama_not_settled"
            )
            return result
        if (
            last_odom_monotonic <= 0.0
            or now - last_odom_monotonic > 1.0
        ):
            result["reason"] = "odom_unavailable"
            return result
        if not motion_ready:
            result["reason"] = "motion_settling"
            return result
        if is_moving:
            result["reason"] = "robot_moving"
            return result
        if stable_since_monotonic <= 0.0:
            result["reason"] = "waiting_stable_window"
            return result
        if (
            stable_anchor <= 0.0
            or abs(stable_anchor - stable_since_monotonic) > 1e-6
        ):
            result["reason"] = "candidate_warmup_resetting"
            return result
        if not last_frame_ready:
            result["reason"] = "candidate_sources_unavailable"
            return result
        if last_update < stable_since_monotonic:
            result["reason"] = "candidate_warmup_stale"
            return result
        if completed < required:
            result["reason"] = "waiting_candidate_warmup_frames"
            return result
        result.update(
            {
                "ready": True,
                "reason": "ready",
            }
        )
        return result

    def snapshot_live_fused_selection(self):
        """Build fused BEV, IDs, and panorama projection from one snapshot."""
        snapshot = self.snapshot_live_fusion_sources()
        (
            result,
            candidates,
            source,
            revision,
            meta,
        ) = self.build_fusion_outputs_from_snapshot(snapshot)
        header = snapshot.get("panorama_header")
        if header is None:
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = "base"
        panorama_image = snapshot.get("panorama_image")
        panorama_snapshot = None
        if panorama_image is not None:
            panorama_age_s = (
                snapshot.get("ages_s") or {}
            ).get("panorama")
            if panorama_age_s is None:
                panorama_age_s = max(
                    0.0,
                    (
                        stamp_ns(self.get_clock().now().to_msg())
                        - stamp_ns(header.stamp)
                    )
                    / 1e9,
                )
            panorama_snapshot = {
                "image": panorama_image.copy(),
                "header": header,
                "age_s": max(0.0, float(panorama_age_s)),
                "alignment": dict(
                    snapshot.get("panorama_alignment") or {}
                ),
                "aligned": bool(
                    snapshot.get("panorama_aligned", False)
                ),
            }
        candidates = [dict(item) for item in candidates]
        global_candidates = (
            fused_candidates_to_world(
                candidates,
                snapshot.get("robot_pose"),
            )
            if candidates
            else []
        )
        now_monotonic = time.monotonic()
        with self.lock:
            previous_candidates = [
                dict(item)
                for item in getattr(
                    self,
                    "latest_panorama_candidates",
                    [],
                )
            ]
            previous_global_candidates = [
                dict(item)
                for item in getattr(
                    self,
                    "latest_fused_global_candidates",
                    [],
                )
            ]
            previous_monotonic = float(
                getattr(
                    self,
                    "latest_fused_candidate_monotonic",
                    0.0,
                )
            )
            stationary = bool(
                getattr(self, "motion_ready", False)
                and not getattr(self, "is_moving", False)
                and not snapshot.get(
                    "candidate_motion_confirmed",
                    False,
                )
            )
            hold_limit_s = max(
                0.0,
                float(
                    getattr(
                        getattr(self, "args", None),
                        "fused_stability_hold_seconds",
                        8.0,
                    )
                ),
            )
            hold_age_s = max(
                0.0,
                now_monotonic - previous_monotonic,
            )
            hold_previous = bool(
                not result.get("ready")
                and stationary
                and previous_candidates
                and previous_monotonic > 0.0
                and hold_age_s <= hold_limit_s
            )
            if hold_previous:
                # Keep the same robot-local anchors across a short source
                # outage.  Both views continue to project these 3D anchors
                # onto current frames; no previous panorama pixels or fused
                # map are reused.  The original timestamp is deliberately not
                # refreshed, so this path expires at the normal stability
                # deadline and never becomes an unbounded cache.
                candidates = [
                    dict(
                        item,
                        fusion_source_hold=True,
                        fusion_source_hold_age_s=round(
                            hold_age_s,
                            3,
                        ),
                    )
                    for item in previous_candidates
                ]
                global_candidates = [
                    dict(
                        item,
                        fusion_source_hold=True,
                        fusion_source_hold_age_s=round(
                            hold_age_s,
                            3,
                        ),
                    )
                    for item in previous_global_candidates
                ]
                previous_stability = dict(
                    getattr(
                        self,
                        "latest_fused_candidate_stability",
                        {},
                    )
                )
                previous_stability.update(
                    {
                        "source_hold": True,
                        "source_hold_age_s": round(hold_age_s, 3),
                        "source_hold_limit_s": round(
                            hold_limit_s,
                            3,
                        ),
                    }
                )
                result["candidate_stability"] = dict(
                    previous_stability
                )
                meta["candidate_stability"] = dict(
                    previous_stability
                )
                meta["candidate_count"] = len(candidates)
                self.latest_panorama_candidates = [
                    dict(item) for item in candidates
                ]
                self.latest_fused_global_candidates = [
                    dict(item) for item in global_candidates
                ]
            else:
                self.latest_panorama_candidates = [
                    dict(item) for item in candidates
                ]
                self.latest_fused_global_candidates = [
                    dict(item) for item in global_candidates
                ]
                self.latest_fused_candidate_monotonic = now_monotonic
                self.latest_fused_candidate_stability = dict(
                    result.get("candidate_stability") or {}
                )
                self.panorama_candidate_revision = revision
                self.latest_fused_local_bev_image = (
                    result["image"].copy()
                )
                self.latest_fused_local_bev_header = header
                self.latest_fused_ground_height_m = result.get(
                    "lidar_ground_z"
                )
                self.fused_local_bev_revision = revision
        source_stamps = snapshot.get("source_stamps") or {}
        warmup = self.update_candidate_warmup(
            stationary=stationary,
            frame_ready=bool(result.get("ready")),
            frame_key=tuple(
                (name, source_stamps.get(name))
                for name in (
                    "panorama",
                    "local_bev",
                    "lidar",
                    "localization",
                )
            ),
            now_s=now_monotonic,
        )
        meta["candidate_warmup"] = dict(warmup)
        return {
            "ready": bool(result.get("ready") and panorama_snapshot),
            # Candidate availability is independent from image availability.
            # A fresh panorama with zero P candidates is still a valid VLM
            # observation and allows F# or Geometric Global BEV selection.
            "panorama_ready": panorama_snapshot is not None,
            "candidates_ready": bool(candidates and panorama_snapshot),
            "image": result["image"].copy(),
            "header": header,
            "candidates": candidates,
            "source": source,
            "revision": revision,
            "meta": dict(meta),
            "missing_sources": list(
                result.get("missing_sources") or []
            ),
            "panorama_snapshot": panorama_snapshot,
        }

    def refresh_panorama_candidates(self, force=False):
        selection = self.snapshot_live_fused_selection()
        return (
            [dict(item) for item in selection["candidates"]],
            selection["source"],
        )

    def selected_candidate_for_panorama(
        self,
        image_width,
        image_height,
        panorama_frame_stamp_ns=None,
    ):
        """Project the accepted fused-BEV goal into the current panorama."""
        with self.lock:
            selected = (
                None
                if getattr(self, "selected_panorama_target", None) is None
                else dict(self.selected_panorama_target)
            )
            odom = getattr(self, "latest_odom", None)
        if selected is None:
            return None
        candidate_id = selected.get("candidate_id", "?")
        if (
            panorama_frame_stamp_ns is not None
            and selected.get("panorama_frame_stamp_ns")
            == panorama_frame_stamp_ns
            and selected.get("panorama_x") is not None
            and selected.get("panorama_y") is not None
        ):
            x_norm = min(
                1.0, max(0.0, float(selected["panorama_x"]))
            )
            y_norm = min(
                1.0, max(0.0, float(selected["panorama_y"]))
            )
            return {
                "id": candidate_id,
                "panorama_x": round(x_norm, 6),
                "panorama_y": round(y_norm, 6),
                "panorama_pixel": [
                    int(round(x_norm * (image_width - 1))),
                    int(round(y_norm * (image_height - 1))),
                ],
            }

        forward_m = selected.get("forward_m")
        left_m = selected.get("left_m")
        target_xyz = selected.get("target_xyz")
        if target_xyz is not None and odom is not None:
            position = odom.pose.pose.position
            local = world_xyz_to_robot_local(
                np.asarray([target_xyz], dtype=np.float64),
                float(position.x),
                float(position.y),
                yaw_from_quaternion(odom.pose.pose.orientation),
            )
            if local.size and math.hypot(
                float(local[0, 0]),
                float(local[0, 1]),
            ) > 0.05:
                forward_m = float(local[0, 0])
                left_m = float(local[0, 1])
        try:
            forward_m = float(forward_m)
            left_m = float(left_m)
        except (TypeError, ValueError):
            return None
        projected = project_panorama_candidates(
            [
                {
                    "id": candidate_id,
                    "forward_m": forward_m,
                    "left_m": left_m,
                    "radius_m": math.hypot(forward_m, left_m),
                    "local_z_m": selected.get("local_z_m"),
                }
            ],
            image_width,
            image_height,
            calibration=self.candidate_panorama_calibration(),
            preserve_ids=True,
        )
        return projected[0] if projected else None

    def publish_fused_local_bev(self, force=False):
        with self.lock:
            image = (
                None
                if self.latest_fused_local_bev_image is None
                else self.latest_fused_local_bev_image.copy()
            )
            header = self.latest_fused_local_bev_header
            revision = self.fused_local_bev_revision
            selected = getattr(
                self,
                "selected_panorama_target",
                None,
            )
            selected = (
                None if selected is None else dict(selected)
            )
            odom = getattr(self, "latest_odom", None)
            selected_key = (
                None
                if selected is None
                else (
                    selected.get("candidate_id"),
                    tuple(selected.get("target_xyz") or ()),
                )
            )
            if (
                not force
                and revision
                == self.fused_local_bev_last_published_revision
                and selected_key
                == getattr(
                    self,
                    "fused_local_bev_last_selected_key",
                    None,
                )
            ):
                return False
        if image is None:
            return False
        if selected is not None:
            selected_pixel = selected.get(
                "fused_bev_pixel"
            )
            target_xyz = selected.get("target_xyz")
            if target_xyz is not None and odom is not None:
                position = odom.pose.pose.position
                local = world_xyz_to_robot_local(
                    np.asarray([target_xyz], dtype=np.float64),
                    float(position.x),
                    float(position.y),
                    yaw_from_quaternion(
                        odom.pose.pose.orientation
                    ),
                )
                if local.size:
                    forward = float(local[0, 0])
                    left = float(local[0, 1])
                    size = int(image.shape[1])
                    range_m = max(
                        0.1,
                        float(
                            getattr(
                                self.args,
                                "fused_local_bev_range_m",
                                6.0,
                            )
                        ),
                    )
                    pixels_per_m = float(size) / range_m
                    center = size // 2
                    u = int(round(center - left * pixels_per_m))
                    v = int(round(center - forward * pixels_per_m))
                    selected_pixel = (
                        [u, v]
                        if 0 <= u < image.shape[1]
                        and 0 <= v < image.shape[0]
                        else None
                    )
            elif selected_pixel is not None:
                try:
                    grid_u = float(selected_pixel[0])
                    grid_v = float(selected_pixel[1])
                    grid_size = float(
                        getattr(
                            self.args,
                            "fused_local_bev_size",
                            120,
                        )
                    )
                    selected_pixel = [
                        int(
                            round(
                                (grid_u + 0.5)
                                * image.shape[1]
                                / grid_size
                                - 0.5
                            )
                        ),
                        int(
                            round(
                                (grid_v + 0.5)
                                * image.shape[1]
                                / grid_size
                                - 0.5
                            )
                        ),
                    ]
                except (TypeError, ValueError, IndexError):
                    selected_pixel = None
            try:
                u, v = int(selected_pixel[0]), int(selected_pixel[1])
            except (
                TypeError,
                ValueError,
                IndexError,
            ):
                u = v = None
            if u is not None and v is not None:
                selected_id = selected.get("candidate_id", "?")
                radius = max(10, min(17, image.shape[1] // 42))
                cv2.circle(
                    image,
                    (u, v),
                    radius + 7,
                    (16, 18, 22),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    image,
                    (u, v),
                    radius + 3,
                    (0, 140, 255),
                    4,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    image,
                    (u, v),
                    radius,
                    (245, 245, 245),
                    2,
                    cv2.LINE_AA,
                )
                label = "SELECTED #%s" % selected_id
                label_x = max(
                    5,
                    min(
                        image.shape[1] - 122,
                        u - 44,
                    ),
                )
                label_y = max(
                    30,
                    min(image.shape[0] - 12, v - radius - 8),
                )
                cv2.putText(
                    image,
                    label,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 140, 255),
                    2,
                    cv2.LINE_AA,
                )
        if header is None:
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = "base"
        self.fused_local_bev_pub.publish(
            bgr_to_image_message(image, header)
        )
        with self.lock:
            self.fused_local_bev_last_published_revision = revision
            self.fused_local_bev_last_selected_key = selected_key
        return True

    def publish_panorama_candidate_overlay(self, force=False):
        publish_lock = getattr(
            self,
            "panorama_overlay_publish_lock",
            None,
        )
        if publish_lock is None:
            publish_lock = threading.Lock()
            self.panorama_overlay_publish_lock = publish_lock
        with publish_lock:
            return self._publish_panorama_candidate_overlay(force)

    def _publish_panorama_candidate_overlay(self, force=False):
        with self.lock:
            compressed = (
                None
                if self.latest_panorama_compressed is None
                else bytes(self.latest_panorama_compressed)
            )
            header = self.latest_panorama_compressed_header
            candidates = [
                dict(item) for item in self.latest_panorama_candidates
            ]
            candidate_revision = self.panorama_candidate_revision
            target_revision = getattr(
                self,
                "detected_target_revision",
                0,
            )
            selected = getattr(
                self,
                "selected_panorama_target",
                None,
            )
            motion_ready = bool(
                getattr(self, "motion_ready", False)
            )
            robot_moving = bool(
                getattr(self, "is_moving", False)
            )
            candidate_monotonic = float(
                getattr(
                    self,
                    "latest_fused_candidate_monotonic",
                    0.0,
                )
            )
            selected_key = (
                None
                if selected is None
                else (
                    selected.get("candidate_id"),
                    selected.get("panorama_frame_stamp_ns"),
                    tuple(selected.get("target_xyz") or ()),
                )
            )
        if compressed is None or header is None:
            return False
        frame_stamp_ns = stamp_ns(header.stamp)
        candidate_frame_stamps = {
            int(item["panorama_frame_stamp_ns"])
            for item in candidates
            if item.get("panorama_frame_stamp_ns") is not None
        }
        road_worker = getattr(
            self,
            "panorama_road_segmenter",
            None,
        )
        road_result = (
            road_worker.latest_result(
                max_age_s=getattr(
                    self.args,
                    "panorama_road_max_mask_age",
                    0.75,
                ),
                frame_stamp_ns=frame_stamp_ns,
            )
            if road_worker is not None
            else None
        )
        road_revision = (
            None if road_result is None else road_result.sequence
        )
        if (
            candidate_frame_stamps
            and frame_stamp_ns not in candidate_frame_stamps
        ):
            candidate_age_s = max(
                0.0,
                time.monotonic() - candidate_monotonic,
            )
            # A stabilized robot-local anchor is not a cached panorama
            # pixel.  While the robot is stationary, project that same 3D
            # anchor onto the new panorama frame for the full stability
            # window.  Otherwise a brief gap between expensive fusion
            # snapshots makes every panorama marker blink out even though
            # the geometric map still holds the same verified candidates.
            max_reprojection_age_s = max(
                max(
                    0.1,
                    float(
                        getattr(
                            self.args,
                            "fused_source_max_age",
                            0.85,
                        )
                    ),
                ),
                max(
                    0.0,
                    float(
                        getattr(
                            self.args,
                            "fused_stability_hold_seconds",
                            8.0,
                        )
                    ),
                ),
            )
            can_reproject = (
                bool(candidates)
                and motion_ready
                and not robot_moving
                and candidate_monotonic > 0.0
                and candidate_age_s <= max_reprojection_age_s
            )
            if can_reproject:
                # The candidate is a stabilized robot-local anchor, not a
                # cached panorama pixel.  Re-project that same 3D point onto
                # the new panorama frame so the marker stays continuous while
                # still being tied to the current calibration and image.
                for item in candidates:
                    item["panorama_frame_stamp_ns"] = frame_stamp_ns
                    item["panorama_stable_reprojection"] = True
                    item["panorama_reprojection_age_s"] = round(
                        candidate_age_s,
                        3,
                    )
            else:
                candidates = []
        visual_state = (
            candidate_revision,
            target_revision,
            selected_key,
            road_revision,
        )
        with self.lock:
            published_frames = getattr(
                self,
                "panorama_overlay_published_frames",
                None,
            )
            if published_frames is None:
                published_frames = deque(maxlen=128)
                self.panorama_overlay_published_frames = (
                    published_frames
                )
            published_record = next(
                (
                    record
                    for record in published_frames
                    if record["frame_stamp_ns"] == frame_stamp_ns
                ),
                None,
            )
            if not force and published_record is not None:
                if published_record["visual_state"] == visual_state:
                    return False
                if published_record["count"] >= 2:
                    return False

        image = cv2.imdecode(
            np.frombuffer(compressed, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            return False
        target_width = int(
            getattr(
                self.args,
                "panorama_candidate_overlay_width",
                960,
            )
        )
        if target_width > 0 and image.shape[1] > target_width:
            scale = target_width / float(image.shape[1])
            image = cv2.resize(
                image,
                (
                    target_width,
                    max(1, int(round(image.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        overlay_calibration = self.candidate_panorama_calibration()
        if overlay_calibration is not None:
            image, _ = align_panorama_to_body_forward(
                image,
                overlay_calibration,
            )
        road_mask = None
        if road_worker is not None:
            road_worker.submit(image, frame_stamp_ns)
            if road_result is not None:
                road_mask = self.refined_panorama_road_mask(
                    road_result.mask
                )
                if road_mask.shape[:2] != image.shape[:2]:
                    road_mask = cv2.resize(
                        road_mask.astype(np.uint8),
                        (image.shape[1], image.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
        projected = project_panorama_candidates(
            candidates,
            image.shape[1],
            image.shape[0],
            calibration=overlay_calibration,
            ground_height_m=getattr(
                self,
                "latest_fused_ground_height_m",
                None,
            ),
            preserve_ids=True,
        ) if candidates else []
        selected_candidate = self.selected_candidate_for_panorama(
            image.shape[1],
            image.shape[0],
            frame_stamp_ns,
        )
        if selected_candidate is not None:
            try:
                selected_id = int(selected_candidate["id"])
            except (KeyError, TypeError, ValueError):
                selected_id = None
            if selected_id is not None:
                # The accepted target is rendered in orange.  A freshly
                # regenerated candidate may reuse the same number at a
                # different location after the robot moves; do not show
                # two different cyan/orange points with the same label.
                projected = [
                    item
                    for item in projected
                    if int(item.get("id", -1)) != selected_id
                ]
        age_s = max(
            0.0,
            time.time() - frame_stamp_ns * 1e-9,
        )
        annotated = annotate_panorama_for_vlm(
            image,
            header.stamp,
            age_s,
            projected,
            selected_candidate=selected_candidate,
            candidate_label_prefix="g",
            target_boxes=self.detected_target_boxes_for_panorama(
                image.shape[1],
                image.shape[0],
                frame_stamp_ns,
            ),
            road_mask=road_mask,
            road_overlay_opacity=getattr(
                self.args,
                "panorama_road_overlay_opacity",
                0.38,
            ),
        )
        self.panorama_candidate_overlay_pub.publish(
            bgr_to_image_message(annotated, header)
        )
        with self.lock:
            if published_record is None:
                published_frames.append(
                    {
                        "frame_stamp_ns": frame_stamp_ns,
                        "visual_state": visual_state,
                        "count": 1,
                    }
                )
            else:
                published_record["visual_state"] = visual_state
                published_record["count"] += 1
        return True

    def panorama_overlay_worker(self):
        """Paint current panorama from cached candidates without fusing."""
        interval = max(
            0.05,
            float(
                getattr(
                    self.args,
                    "panorama_candidate_overlay_interval",
                    0.10,
                )
            ),
        )
        while not self.panorama_overlay_stop_event.is_set():
            self.panorama_overlay_wake_event.wait(timeout=interval)
            self.panorama_overlay_wake_event.clear()
            if self.panorama_overlay_stop_event.is_set():
                break
            try:
                self.publish_panorama_candidate_overlay()
            except Exception as exc:
                now = time.monotonic()
                if now - self.panorama_overlay_last_warning_at >= 5.0:
                    self.get_logger().warning(
                        "Live panorama candidate overlay failed: %s"
                        % exc
                    )
                    self.panorama_overlay_last_warning_at = now

    def panorama_fusion_worker(self):
        """Refresh candidates and fused/global views outside display loop."""
        interval = max(
            0.10,
            float(
                getattr(
                    self.args,
                    "panorama_fusion_refresh_interval",
                    0.50,
                )
            ),
        )
        while not self.panorama_overlay_stop_event.is_set():
            try:
                self.refresh_panorama_candidates()
                self.publish_fused_local_bev()
                self.render_hsgm_view()
                self.panorama_overlay_wake_event.set()
            except Exception as exc:
                now = time.monotonic()
                if now - self.panorama_overlay_last_warning_at >= 5.0:
                    self.get_logger().warning(
                        "Live panorama fusion refresh failed: %s"
                        % exc
                    )
                    self.panorama_overlay_last_warning_at = now
            if self.panorama_overlay_stop_event.wait(interval):
                break

    def annotate_front_camera_candidates(
        self,
        image,
        header,
        camera_info,
        world_candidates,
    ):
        """Draw the front-visible P# candidates in their shared map style."""
        if image is None:
            return image, 0
        annotated = image.copy()
        candidates = [
            dict(item)
            for item in (world_candidates or [])
            if isinstance(item, dict)
        ]
        if (
            not candidates
            or header is None
            or camera_info is None
            or getattr(self, "tf_buffer", None) is None
        ):
            return annotated, 0
        try:
            camera_frame = (
                header.frame_id
                or camera_info.header.frame_id
            )
            query_time = Time.from_msg(header.stamp)
            try:
                transform = self.tf_buffer.lookup_transform(
                    camera_frame,
                    self.args.frame_id,
                    query_time,
                    timeout=Duration(seconds=0.05),
                )
            except TransformException:
                transform = self.tf_buffer.lookup_transform(
                    camera_frame,
                    self.args.frame_id,
                    Time(),
                    timeout=Duration(seconds=0.15),
                )
            rotation = quaternion_matrix(
                transform.transform.rotation
            )
            translation = np.array(
                [
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                ],
                dtype=np.float64,
            )
            camera_matrix = np.asarray(
                camera_info.k,
                dtype=np.float64,
            ).reshape(3, 3)
            distortion = np.asarray(
                camera_info.d,
                dtype=np.float64,
            ).reshape(-1, 1)
        except (
            AttributeError,
            KeyError,
            TransformException,
            TypeError,
            ValueError,
        ):
            return annotated, 0

        projected_markers = []
        for candidate in candidates:
            try:
                candidate_id = int(candidate["id"])
                world = np.array(
                    [
                        float(candidate["world_x"]),
                        float(candidate["world_y"]),
                        float(candidate.get("world_z", 0.0)),
                    ],
                    dtype=np.float64,
                )
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(world).all():
                continue
            camera_point = rotation @ world + translation
            if float(camera_point[2]) <= 0.05:
                continue
            image_point, _ = cv2.fisheye.projectPoints(
                camera_point.reshape(1, 1, 3),
                np.zeros((3, 1), dtype=np.float64),
                np.zeros((3, 1), dtype=np.float64),
                camera_matrix,
                distortion,
            )
            u, v = image_point.reshape(2)
            if not math.isfinite(float(u)) or not math.isfinite(float(v)):
                continue
            source_width = max(1, int(camera_info.width))
            source_height = max(1, int(camera_info.height))
            scale_x = annotated.shape[1] / float(source_width)
            scale_y = annotated.shape[0] / float(source_height)
            u_scaled = float(u) * scale_x
            v_scaled = float(v) * scale_y
            if not (
                0.0 <= u_scaled < annotated.shape[1]
                and 0.0 <= v_scaled < annotated.shape[0]
            ):
                continue
            projected_markers.append(
                {
                    "id": candidate_id,
                    "canvas_u": int(round(u_scaled)),
                    "canvas_v": int(round(v_scaled)),
                }
            )
        if not projected_markers:
            return annotated, 0
        return (
            annotate_hsgm_candidate_prefixes(
                annotated,
                projected_markers,
                prefix="P",
            ),
            len(projected_markers),
        )

    def resolve_panorama_road_candidate(
        self,
        decision,
        panorama_snapshot,
        geometric_masks,
        geometric_meta,
        semantic_objects,
        road_mask_override=None,
        alignment_candidates=None,
    ):
        """Map a VLM-selected panorama road pixel into validated global BEV.

        The returned candidate is the single source of truth used for the
        later global A* route and SCAN goal.  No VLM-computed world coordinate
        is trusted.  Current fused-BEV candidates act only as metric anchors
        for correcting the calibrated panorama-to-ground mapping.
        """
        point, parse_error = parse_agent_panorama_road_point(decision)
        if point is None:
            return None, parse_error
        if (
            not isinstance(panorama_snapshot, dict)
            or panorama_snapshot.get("image") is None
            or panorama_snapshot.get("header") is None
        ):
            return None, "current_panorama_unavailable"
        calibration = self.candidate_panorama_calibration()
        if calibration is None:
            return None, "panorama_calibration_unavailable"
        image = panorama_snapshot["image"]
        target_width = int(
            getattr(self.args, "panorama_vlm_image_width", 0)
        )
        if target_width > 0 and image.shape[1] > target_width:
            scale = target_width / float(image.shape[1])
            image = cv2.resize(
                image,
                (
                    target_width,
                    max(1, int(round(image.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        if road_mask_override is not None:
            road_mask = np.asarray(
                road_mask_override,
                dtype=np.bool_,
            ).copy()
        else:
            road_mask, _ = self.panorama_road_mask_for_frame(
                image,
                stamp_ns(panorama_snapshot["header"].stamp),
            )
        if road_mask is None:
            return None, "current_panorama_road_mask_unavailable"
        if road_mask.shape[:2] != image.shape[:2]:
            road_mask = cv2.resize(
                road_mask.astype(np.uint8),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        snapped, snap_debug = snap_panorama_point_to_mask(
            road_mask,
            point[0],
            point[1],
            max_snap_norm=float(
                getattr(
                    self.args,
                    "panorama_road_point_snap_norm",
                    0.018,
                )
            ),
        )
        if snapped is None:
            return None, snap_debug.get(
                "reason",
                "selected_point_not_on_panorama_road",
            )
        ground_height = getattr(
            self,
            "latest_fused_ground_height_m",
            None,
        )
        if ground_height is None:
            ground_height = -abs(
                float(calibration.translation[2])
            )
        minimum_range_m = max(
            0.25,
            float(
                getattr(
                    self.args,
                    "panorama_road_min_range_m",
                    0.35,
                )
            ),
        )
        maximum_range_m = float(
            getattr(
                self.args,
                "geometric_click_max_range_m",
                5.5,
            )
        )
        raw_local_point = panorama_point_to_local_ground(
            calibration,
            snapped[0],
            snapped[1],
            ground_height,
            min_range_m=minimum_range_m,
            max_range_m=maximum_range_m,
        )
        if raw_local_point is None:
            return None, "panorama_road_ground_intersection_failed"
        aligned_local_xy, anchor_alignment = (
            align_panorama_ground_point_with_candidates(
                calibration,
                snapped[0],
                snapped[1],
                ground_height,
                raw_local_point,
                alignment_candidates,
                min_range_m=minimum_range_m,
                max_range_m=maximum_range_m,
                anchor_bandwidth_m=float(
                    getattr(
                        self.args,
                        "panorama_road_anchor_bandwidth_m",
                        2.5,
                    )
                ),
                max_anchor_residual_m=float(
                    getattr(
                        self.args,
                        "panorama_road_anchor_max_residual_m",
                        1.5,
                    )
                ),
                max_correction_m=float(
                    getattr(
                        self.args,
                        "panorama_road_anchor_max_correction_m",
                        0.9,
                    )
                ),
                min_anchor_count=int(
                    getattr(
                        self.args,
                        "panorama_road_anchor_min_count",
                        1,
                    )
                ),
            )
        )
        local_point = np.array(
            [
                float(aligned_local_xy[0]),
                float(aligned_local_xy[1]),
                float(ground_height),
            ],
            dtype=np.float64,
        )
        try:
            target_world, projection_debug = (
                self.panorama_target_to_world(
                    float(local_point[0]),
                    float(local_point[1]),
                    panorama_snapshot["header"],
                    max_distance_m=maximum_range_m,
                )
            )
        except Exception as exc:
            return None, "panorama_world_mapping_failed:%s" % exc
        if not isinstance(geometric_meta, dict):
            return None, "geometric_global_bev_unavailable"
        try:
            center_x = float(geometric_meta["center_x"])
            center_y = float(geometric_meta["center_y"])
            view_range_m = float(
                geometric_meta["view_range_m"]
            )
        except (KeyError, TypeError, ValueError):
            return None, "geometric_global_bev_metadata_invalid"
        if not (
            math.isfinite(view_range_m)
            and view_range_m > 1e-6
        ):
            return None, "geometric_global_bev_range_invalid"
        mapped_x = 0.5 + (
            float(target_world[0]) - center_x
        ) / view_range_m
        mapped_y = 0.5 - (
            float(target_world[1]) - center_y
        ) / view_range_m
        if not (
            0.0 <= mapped_x <= 1.0
            and 0.0 <= mapped_y <= 1.0
        ):
            return None, "panorama_road_maps_outside_geometric_bev"
        candidate, validation_error = validate_hsgm_free_point(
            geometric_masks,
            geometric_meta,
            mapped_x,
            mapped_y,
            semantic_objects=semantic_objects,
            min_range_m=minimum_range_m,
            max_range_m=maximum_range_m,
            clearance_m=float(
                getattr(
                    self.args,
                    "geometric_click_clearance_m",
                    0.28,
                )
            ),
            semantic_clearance_m=float(
                getattr(
                    self.args,
                    "geometric_click_semantic_clearance_m",
                    0.5,
                )
            ),
            snap_max_distance_m=min(
                0.45,
                max(
                    0.0,
                    float(
                        getattr(
                            self.args,
                            "geometric_click_snap_max_m",
                            1.25,
                        )
                    ),
                ),
            ),
        )
        if candidate is None:
            return (
                None,
                "panorama_road_geometric_validation_failed:%s"
                % validation_error,
            )
        planned, plan_error = plan_agent_candidate_global_route(
            candidate,
            geometric_masks,
            geometric_meta,
            robot_radius_m=float(
                getattr(
                    self.args,
                    "global_plan_robot_radius_m",
                    0.12,
                )
            ),
            allow_fallback=bool(
                getattr(
                    self.args,
                    "agent_allow_global_route_fallback",
                    False,
                )
            ),
        )
        if plan_error:
            return None, plan_error
        if planned.get("global_route_fallback"):
            self.get_logger().warning(
                "Panorama road point global BEV route is unavailable "
                "(%s); keeping the locally validated point for SCAN "
                "collision planning"
                % planned.get("global_route_failure", "")
            )
        forward_m = float(
            projection_debug.get(
                "panorama_forward_m",
                local_point[0],
            )
        )
        left_m = float(
            projection_debug.get(
                "panorama_left_m",
                local_point[1],
            )
        )
        radius_m = math.hypot(forward_m, left_m)
        result = dict(planned)
        result.update(
            {
                "id": None,
                "candidate_source": "panorama_road_point",
                "panorama_x": round(float(snapped[0]), 6),
                "panorama_y": round(float(snapped[1]), 6),
                "panorama_pixel": [
                    int(
                        round(
                            float(snapped[0])
                            * float(image.shape[1] - 1)
                        )
                    ),
                    int(
                        round(
                            float(snapped[1])
                            * float(image.shape[0] - 1)
                        )
                    ),
                ],
                "panorama_frame_stamp_ns": int(
                    stamp_ns(
                        panorama_snapshot["header"].stamp
                    )
                ),
                "forward_m": round(forward_m, 3),
                "left_m": round(left_m, 3),
                "radius_m": round(radius_m, 3),
                "bearing_deg": round(
                    math.degrees(math.atan2(left_m, forward_m)),
                    2,
                ),
                "requested_panorama_x": round(
                    float(point[0]),
                    6,
                ),
                "requested_panorama_y": round(
                    float(point[1]),
                    6,
                ),
                "panorama_road_mask_snap": dict(snap_debug),
                "panorama_ground_projection": dict(
                    projection_debug
                ),
                "panorama_candidate_alignment": dict(
                    anchor_alignment
                ),
                "panorama_geometric_mapping": {
                    "source": "calibrated_panorama_ray_ground",
                    "anchor_alignment": dict(
                        anchor_alignment
                    ),
                    "world_xyz": [
                        round(float(value), 4)
                        for value in target_world
                    ],
                    "mapped_geometric_x": round(mapped_x, 6),
                    "mapped_geometric_y": round(mapped_y, 6),
                    "validated_geometric_x": candidate.get(
                        "bev_x"
                    ),
                    "validated_geometric_y": candidate.get(
                        "bev_y"
                    ),
                    "mapping_error_m": round(
                        math.hypot(
                            float(planned["world_x"])
                            - float(target_world[0]),
                            float(planned["world_y"])
                            - float(target_world[1]),
                        ),
                        4,
                    ),
                },
            }
        )
        return result, ""

    def append_vlm_panorama(
        self,
        query_images,
        reference_stamp,
        candidates=None,
        panorama_snapshot=None,
        preserve_candidate_ids=False,
        selection_view=True,
        selected_candidate=None,
        candidate_label_prefix="",
        road_mask_sink=None,
    ):
        snapshot = (
            panorama_snapshot
            if panorama_snapshot is not None
            else self.snapshot_vlm_panorama(reference_stamp)
        )
        if snapshot is None:
            return "", []
        snapshot = dict(snapshot)
        calibration = self.candidate_panorama_calibration()
        if (
            calibration is not None
            and not snapshot.get("aligned", False)
        ):
            aligned_image, alignment = (
                align_panorama_to_body_forward(
                    snapshot["image"],
                    calibration,
                )
            )
            snapshot["image"] = aligned_image
            snapshot["alignment"] = dict(alignment)
            snapshot["aligned"] = True
        target_width = int(self.args.panorama_vlm_image_width)
        image = snapshot["image"]
        if target_width > 0 and image.shape[1] > target_width:
            scale = target_width / float(image.shape[1])
            image = cv2.resize(
                image,
                (
                    target_width,
                    max(1, int(round(image.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        road_mask, _ = self.panorama_road_mask_for_frame(
            image,
            stamp_ns(snapshot["header"].stamp),
        )
        if road_mask is not None and isinstance(
            road_mask_sink,
            dict,
        ):
            road_mask_sink.update(
                {
                    "mask": road_mask.copy(),
                    "frame_stamp_ns": int(
                        stamp_ns(snapshot["header"].stamp)
                    ),
                    "image_size": (
                        int(image.shape[0]),
                        int(image.shape[1]),
                    ),
                }
            )
        projected_candidates = []
        if candidates:
            projected_candidates = project_panorama_candidates(
                candidates,
                image.shape[1],
                image.shape[0],
                calibration=calibration,
                ground_height_m=getattr(
                    self,
                    "latest_fused_ground_height_m",
                    None,
                ),
                preserve_ids=preserve_candidate_ids,
            )
        annotated = annotate_panorama_for_vlm(
            image,
            snapshot["header"].stamp,
            snapshot["age_s"],
            projected_candidates,
            selected_candidate=selected_candidate,
            candidate_label_prefix=candidate_label_prefix,
            target_boxes=self.detected_target_boxes_for_panorama(
                image.shape[1],
                image.shape[0],
                stamp_ns(snapshot["header"].stamp),
            ),
            road_mask=road_mask,
            road_overlay_opacity=getattr(
                self.args,
                "panorama_road_overlay_opacity",
                0.38,
            ),
        )
        image_number = len(query_images) + 1
        panorama_fallback_ids = sorted(
            int(item["id"])
            for item in projected_candidates
            if item.get("candidate_source")
            == "panorama_ground_fallback"
        )
        fallback_note = ""
        if panorama_fallback_ids:
            fallback_note += (
                "; PANORAMA-GROUND EMERGENCY IDs=%s (visual-only fallback "
                "when stronger geometry is unavailable; verify visible road "
                "and prefer a shorter forward continuation)"
                % ",".join(
                    str(value) for value in panorama_fallback_ids
                )
            )
        if road_mask is not None:
            fallback_note += (
                "; PANORAMA ROAD PAINT: semi-transparent GREEN areas mark "
                "the road/floor/sidewalk/path surface that is currently "
                "visible in this PANORAMA camera image and recognized by "
                "the visual segmenter. Green therefore identifies the "
                "camera-visible road region and its correspondence on the "
                "geometry map. Keep using the current "
                "LiDAR, fused/global BEV geometry and SCAN safety checks; "
                "never choose an obstacle because it is painted green, "
                "and ignore the green tint when judging the original "
                "scene, materials, obstacles, objects, or boundaries"
            )
        candidate_note = (
            (
                "; cyan numbered circles use the same style as Geometric "
                "Global BEV candidates; the number inside each circle is "
                "the numeric part of g#. They are the exact same stable "
                "Astra K-means++ candidates shown in IMAGE 2 fused local "
                "BEV, projected onto this same panorama snapshot"
                if candidate_label_prefix == "g"
                else (
                    "; cyan numbered circles are current-frame panorama "
                    "candidates from fused local BEV; choose "
                    "route_source=panorama and the numeric "
                    "candidate_id"
                )
                if candidate_label_prefix and not selection_view
                else (
                    "; cyan numbered circles are the exact same candidate "
                    "IDs and physical positions shown in IMAGE 2 fused "
                    "local BEV, projected onto this same panorama snapshot"
                    if preserve_candidate_ids and not selection_view
                    else (
                        "; cyan numbered circles are stabilized "
                        "K-means++ cluster centers from the current panorama+"
                        "LiDAR+local-BEV Astra grid, projected back to "
                        "the panorama"
                    )
                )
            )
            if projected_candidates
            else ""
        ) + fallback_note
        panorama_jpeg_quality = int(
            getattr(
                self.args,
                "panorama_vlm_jpeg_quality",
                85,
            )
        )
        query_images.append(
            {
                "label": (
                    "IMAGE %d PANORAMA timestamp=%s age=%.2fs; "
                    "equirectangular 360-degree panorama centered on "
                    "robot forward; 25%%=left, 75%%=right, and the "
                    "left/right edges wrap to the rear%s"
                )
                % (
                    image_number,
                    format_stamp(snapshot["header"].stamp),
                    snapshot["age_s"],
                    candidate_note,
                ),
                "jpeg": self._encode_vlm_image(
                    annotated,
                    target_width,
                    quality=panorama_jpeg_quality,
                ),
            }
        )
        if projected_candidates and selection_view:
            return (
                "\n主选点图像 IMAGE %d PANORAMA 是等距柱状 360 度全景图。"
                "画面中心是机器人正前方，25%% 位置是左侧，75%% 位置是"
                "右侧，左右边缘在机器人后方相接。青色带数字圆点来自"
                "同一时刻的全景 RGB、当前双雷达点云和当前局部 BEV "
                "融合地图：程序沿用 Astra 的 120×120、5 cm、6 m "
                "栅格，对机器人连通的绿色可通行区执行确定性 "
                "K-means++，每个簇中心直接成为一个 g# 候选，再把"
                "同一物理点投影回全景。候选满足 Astra 的 0.18 m "
                "净空、0.35～2.95 m 距离和 0.60 m 间距。俯视图和"
                "全景使用同一编号和同一位置；必须"
                "从真实存在的编号中选择 candidate_id，"
                "不得选择未编号位置、墙面、玻璃、家具或障碍物；如果"
                "没有任何编号点，应返回旋转或后退。\n"
                % image_number
            ) + fallback_note + "\n", projected_candidates
        if projected_candidates and not selection_view:
            if candidate_label_prefix:
                return (
                    "\n候选图像 IMAGE %d PANORAMA 是当前帧等距柱状 "
                    "360 度全景，画面中心为机械狗正前方，25%% 为左侧，"
                    "75%% 为右侧，左右边缘在后方相接。青色带数字圆点"
                    "是当前全景、当前雷达点云和当前局部 BEV 融合得到"
                    "的 Astra K-means++ 候选，已经过机器人连通性、"
                    "0.18 m 净空、距离和 0.60 m 间距筛选；这里的 P# "
                    "与几何全局 BEV 上的同编号 P# 是同一个物理地面点。"
                    "选择已标记全景候选时返回 "
                    '{"route_source":"panorama","candidate_id":编号}，'
                    "candidate_id 只填写数字，不填写 P；也可以在绿色道路"
                    "区域自由选点并返回 panorama_road。\n"
                    % image_number
                ) + fallback_note + "\n", projected_candidates
            return (
                "\n补充图像 IMAGE %d PANORAMA 与刚刚用于选点的融合局部 "
                "BEV 来自同一次当前帧快照，不是历史图。画面中心是机器人"
                "正前方，25%% 位置是左侧，75%% 位置是右侧，左右边缘在"
                "机器人后方相接。青色带数字圆点就是融合局部 BEV 中相同"
                "编号候选点在该全景画面上的对应位置。该图用于观察候选"
                "方向上的真实场景、通道和障碍，并验证 IMAGE 2 中的选择；"
                "VLM 确认编号后，界面会在全景上用橙色 SELECTED 标出该"
                "目标。本模式不得改为从全景像素选点，也不得输出图像"
                "坐标。\n"
                % image_number
            ) + fallback_note + "\n", projected_candidates
        if candidates is not None and selection_view:
            return (
                "\n主选点图像 IMAGE %d PANORAMA 当前没有找到满足"
                "同一时刻全景 RGB、双雷达点云和局部 BEV 融合可达性"
                "及通道净空要求的候选区域。不要猜测未编号坐标；如果"
                "看到通道被遮挡或当前朝向不合适，应返回原地旋转或"
                "后退；如果画面或融合仍在刷新，也不得沿用历史候选。\n"
                % image_number
            ), []
        if candidates is not None:
            if candidate_label_prefix:
                return (
                    "\n候选图像 IMAGE %d PANORAMA 是当前帧全景，但当前"
                    "没有满足机器人连通性、通道净空和稀疏间隔要求的"
                    "全景候选点。因此本轮不得返回 route_source=panorama；"
                    "仍可在绿色道路区域选择 panorama_road，或直接在"
                    "几何全局 BEV 的连通道路内部选择 geometric；"
                    "确实没有安全路面时才返回旋转或后退。\n"
                    % image_number
                ), []
            return (
                "\n补充图像 IMAGE %d PANORAMA 与 IMAGE 2 融合局部 BEV "
                "来自同一次当前帧快照。当前没有满足可达性和走廊净空"
                "要求、可映射到全景的候选点，因此不得在 IMAGE 2 或 "
                "IMAGE 3 上猜测目标，应返回旋转或后退。\n"
                % image_number
            ), []
        return (
            "\n补充图像 IMAGE %d PANORAMA 是等距柱状 360 度全景图。"
            "画面中心是机器人正前方，25%% 位置是左侧，75%% 位置是"
            "右侧，左右边缘在机器人后方相接。可用它观察前置相机和 "
            "BEV 的盲区、机器人周围物体以及旁侧或后方通道；它只提供"
            "独立的全景视觉信息，不能替代 CURRENT_FRONT 返回"
            "前置相机像素坐标。\n" % image_number
        ), []

    def project_detection_to_world(
        self,
        detection,
        header,
        camera_info,
        image_shape,
        ground_plane=None,
    ):
        image_height, image_width = image_shape[:2]
        x, y, box_width, box_height = detection["bbox"]
        u = min(image_width - 1, max(0, int(round(x + box_width * 0.5))))
        inset = max(2, int(round(box_height * 0.04)))
        v = min(
            image_height - 1,
            max(0, int(round(y + box_height - inset))),
        )
        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        normalized = cv2.fisheye.undistortPoints(
            np.asarray([[[float(u), float(v)]]], dtype=np.float64),
            camera_matrix,
            distortion,
        ).reshape(2)
        ray_camera = np.array(
            [normalized[0], normalized[1], 1.0], dtype=np.float64
        )
        ray_camera /= np.linalg.norm(ray_camera)
        camera_frame = header.frame_id or camera_info.header.frame_id
        query_time = Time.from_msg(header.stamp)
        transform, _ = self.lookup_transform(camera_frame, query_time)
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        ray_world = rotation @ ray_camera
        ray_world /= np.linalg.norm(ray_world)
        if ground_plane is None:
            ground_plane = self.ground_plane()
        ground_normal, ground_offset, _ = ground_plane
        denominator = float(np.dot(ground_normal, ray_world))
        if denominator >= -1e-5:
            raise RuntimeError("detection ray does not hit the ground")
        ray_length = -(
            float(np.dot(ground_normal, origin)) + ground_offset
        ) / denominator
        if (
            ray_length < self.args.min_target_range
            or ray_length > self.args.semantic_object_max_distance
        ):
            raise RuntimeError(
                "detection ground intersection outside semantic range"
            )
        ground_intersection = origin + ray_length * ray_world
        if self.args.semantic_object_lidar_support:
            try:
                target, target_debug = self.lidar_target_for_ray(
                    origin,
                    ray_world,
                    ground_normal,
                    ground_offset,
                    ground_intersection,
                    camera_frame,
                    query_time,
                    camera_info,
                    np.asarray([u, v], dtype=np.float64),
                )
                target_source = target_debug["source"]
            except Exception:
                target = ground_intersection
                target_source = "ground_plane"
        else:
            target = ground_intersection
            target_source = "ground_plane"
        distance_transform, _ = self.lookup_transform(
            self.args.distance_frame, query_time
        )
        robot_origin = np.array(
            [
                distance_transform.transform.translation.x,
                distance_transform.transform.translation.y,
                distance_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        robot_yaw = yaw_from_quaternion(
            distance_transform.transform.rotation
        )
        bev_x, bev_y, forward, left = world_target_to_bev(
            target,
            robot_origin,
            robot_yaw,
            self.args.bev_range_m,
        )
        distance = math.hypot(forward, left)
        if distance > self.args.semantic_object_max_distance:
            raise RuntimeError("semantic object is outside the local BEV")
        if not (0.0 <= bev_x <= 1.0 and 0.0 <= bev_y <= 1.0):
            raise RuntimeError("semantic object falls outside the BEV image")
        return {
            "label": detection["label"],
            "confidence": round(float(detection["confidence"]), 3),
            "bbox": [int(value) for value in detection["bbox"]],
            "pixel": [u, v],
            "target_xyz": [
                round(float(value), 4) for value in target
            ],
            "bev_x": round(bev_x, 5),
            "bev_y": round(bev_y, 5),
            "forward_m": round(forward, 3),
            "left_m": round(left, 3),
            "distance_m": round(distance, 3),
            "target_source": target_source,
        }

    def maybe_refresh_semantic_objects(
        self, header, image_shape, camera_info
    ):
        if self.detection_poller is None or camera_info is None:
            return
        now = time.monotonic()
        with self.lock:
            if (
                self.semantic_projection_busy
                or now - self.last_semantic_projection_at
                < self.args.semantic_projection_interval
            ):
                return
            self.semantic_projection_busy = True
            self.last_semantic_projection_at = now
        threading.Thread(
            target=self.semantic_projection_worker,
            args=(header, image_shape, camera_info),
            name="bev-semantic-projection",
            daemon=True,
        ).start()

    def semantic_projection_worker(
        self, header, image_shape, camera_info
    ):
        try:
            self.refresh_semantic_objects(
                header,
                image_shape,
                camera_info,
            )
        except Exception as exc:
            self.get_logger().warning(
                "BEV semantic projection failed: %s" % exc
            )
        finally:
            with self.lock:
                self.semantic_projection_busy = False

    def refresh_semantic_objects(self, header, image_shape, camera_info):
        detections = [
            item
            for item in self.detection_poller.snapshot()
            if item["confidence"]
            >= self.args.semantic_object_min_confidence
        ]
        detections.sort(
            key=lambda item: float(item["confidence"]), reverse=True
        )
        try:
            ground_plane = self.ground_plane()
        except Exception:
            ground_plane = None
        candidates = []
        for detection in detections:
            try:
                item = self.project_detection_to_world(
                    detection,
                    header,
                    camera_info,
                    image_shape,
                    ground_plane,
                )
            except Exception:
                continue
            duplicate = False
            for existing in candidates:
                if (
                    existing["label"] == item["label"]
                    and math.hypot(
                        existing["forward_m"] - item["forward_m"],
                        existing["left_m"] - item["left_m"],
                    )
                    < self.args.semantic_object_merge_distance
                ):
                    duplicate = True
                    break
            if not duplicate:
                candidates.append(item)
            if len(candidates) >= self.args.semantic_object_max_instances:
                break
        now = time.monotonic()
        signature = tuple(
            (
                item["label"],
                item["confidence"],
                item["bev_x"],
                item["bev_y"],
            )
            for item in candidates
        )
        with self.lock:
            previous = tuple(
                (
                    item["label"],
                    item["confidence"],
                    item["bev_x"],
                    item["bev_y"],
                )
                for item in self.semantic_objects
            )
            if (
                not candidates
                and self.semantic_objects
                and now - self.semantic_objects_updated_at
                <= self.args.semantic_object_hold_after
            ):
                candidates = [
                    dict(item) for item in self.semantic_objects
                ]
            else:
                self.semantic_objects = candidates
                if candidates or previous:
                    self.semantic_objects_updated_at = now
        if signature != previous:
            self.semantic_objects_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "stamp": format_stamp(header.stamp),
                            "min_confidence": self.args.semantic_object_min_confidence,
                            "objects": candidates,
                        },
                        ensure_ascii=False,
                    )
                )
            )
            self.get_logger().info(
                "High-confidence BEV semantics updated: %d object(s)"
                % len(candidates)
            )
            self.render_hsgm_view()

    def image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning("image rejected: %s" % exc)
            return
        with self.lock:
            self.latest_image = image
            self.latest_image_header = message.header
            locked_result = self.locked_result
            camera_info = self.latest_camera_info
        self.maybe_refresh_semantic_objects(
            message.header,
            image.shape,
            camera_info,
        )
        if locked_result is not None and camera_info is not None:
            try:
                locked_result = self.reproject_locked_result(
                    locked_result, message.header, camera_info
                )
            except (
                TransformException,
                ValueError,
                cv2.error,
            ):
                locked_result = dict(locked_result)
                locked_result["projection_stale"] = True
                locked_result["pixel"] = None
                locked_result["visible"] = False
            self.publish_result(
                locked_result, image, message.header, republish=True
            )
        else:
            self.image_pub.publish(
                bgr_to_image_message(
                    resize_display_image(
                        self.add_object_detections(image),
                        self.args.display_image_width,
                    ),
                    message.header,
                )
            )

    def panorama_compressed_callback(self, message):
        received_monotonic = time.monotonic()
        try:
            source_stamp_ns = stamp_ns(message.header.stamp)
        except (AttributeError, TypeError, ValueError):
            source_stamp_ns = 0
        with self.lock:
            self.latest_panorama_compressed = message.data
            self.latest_panorama_compressed_header = message.header
            samples = getattr(
                self,
                "panorama_frame_samples",
                None,
            )
            if samples is None:
                samples = deque(maxlen=32)
                self.panorama_frame_samples = samples
            if source_stamp_ns > 0:
                samples.append(
                    (source_stamp_ns, received_monotonic)
                )
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()

    def camera_info_callback(self, message):
        with self.lock:
            self.latest_camera_info = message

    def cloud_callback(self, message):
        with self.lock:
            self.latest_cloud = message
            self.latest_cloud_header = message.header

    def global_bev_image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning(
                "Global BEV image rejected: %s" % exc
            )
            return
        with self.lock:
            self.latest_global_bev_image = image
            self.latest_global_bev_header = message.header
            self._remember_synced_global_bev_locked()
        self.render_hsgm_view()

    def global_bev_safety_image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning(
                "Global BEV safety image rejected: %s" % exc
            )
            return
        with self.lock:
            self.latest_global_bev_safety_image = image
            self.latest_global_bev_safety_header = message.header
            self._remember_synced_global_bev_locked()
        self.render_hsgm_view()

    def global_bev_meta_callback(self, message):
        try:
            meta = json.loads(message.data)
        except (TypeError, ValueError):
            return
        if not isinstance(meta, dict):
            return
        with self.lock:
            self.latest_global_bev_meta = meta
            self._remember_synced_global_bev_locked()
        self.render_hsgm_view()

    def panorama_road_geometric_projection(
        self,
        global_meta,
        *,
        now=None,
    ):
        """Map the current panorama road paint into the global map grid."""
        current = time.monotonic() if now is None else float(now)
        summary = {
            "available": False,
            "source": "current_panorama_segformer_road_projection",
            "visual_overlay_only": True,
            "does_not_modify_navigation_masks": True,
            "reason": "",
        }
        worker = getattr(self, "panorama_road_segmenter", None)
        if worker is None:
            summary["reason"] = "panorama_road_segmentation_unavailable"
            return None, summary
        result = worker.latest_result(
            max_age_s=getattr(
                self.args,
                "panorama_road_max_mask_age",
                0.75,
            ),
            now=current,
        )
        if result is None:
            summary["reason"] = "fresh_panorama_road_mask_unavailable"
            return None, summary
        calibration = self.candidate_panorama_calibration()
        if calibration is None:
            summary["reason"] = "panorama_calibration_unavailable"
            return None, summary
        with self.lock:
            ground_height = getattr(
                self,
                "latest_fused_ground_height_m",
                None,
            )
        if ground_height is None:
            summary["reason"] = "local_ground_height_unavailable"
            return None, summary
        projection_started = time.monotonic()
        points, projection = panorama_road_mask_to_local_points(
            result.mask,
            calibration,
            ground_height,
            min_range_m=float(
                getattr(
                    self.args,
                    "panorama_road_min_range_m",
                    0.35,
                )
            ),
            max_range_m=float(
                getattr(
                    self.args,
                    "panorama_road_map_max_range_m",
                    10.0,
                )
            ),
            sample_width=int(
                getattr(
                    self.args,
                    "panorama_road_map_sample_width",
                    320,
                )
            ),
        )
        overlay, raster = (
            rasterize_panorama_road_points_to_geometric_mask(
                points,
                global_meta,
                grid_size=int(
                    getattr(
                        self.args,
                        "panorama_road_map_grid_size",
                        320,
                    )
                ),
            )
        )
        summary.update(
            {
                "available": bool(np.any(overlay)),
                "road_mask_sequence": int(result.sequence),
                "road_mask_source_stamp_ns": int(
                    result.source_stamp_ns
                ),
                "road_mask_age_s": round(
                    max(0.0, current - result.source_monotonic),
                    3,
                ),
                "projection": projection,
                "rasterization": raster,
                "overlay_map_pixels": int(np.count_nonzero(overlay)),
                "processing_ms": round(
                    (
                        time.monotonic()
                        - projection_started
                    )
                    * 1000.0,
                    1,
                ),
                "reason": (
                    ""
                    if np.any(overlay)
                    else (
                        raster.get("reason")
                        or projection.get("reason")
                        or "empty_projection"
                    )
                ),
            }
        )
        return overlay, summary

    def render_hsgm_view(self, force=False):
        now = time.monotonic()
        if (
            not force
            and now - self.last_hsgm_render_at
            < self.args.hsgm_render_interval
        ):
            return
        if not self.hsgm_render_lock.acquire(blocking=False):
            return
        self.last_hsgm_render_at = now
        try:
            with self.lock:
                global_image = (
                    None
                    if self.latest_global_bev_image is None
                    else self.latest_global_bev_image.copy()
                )
                global_meta = (
                    None
                    if self.latest_global_bev_meta is None
                    else dict(self.latest_global_bev_meta)
                )
                global_header = self.latest_global_bev_header
                semantic_objects = [
                    dict(item)
                    for item in self.semantic_objects
                    if time.monotonic()
                    - self.semantic_objects_updated_at
                    <= self.args.semantic_object_hold_after
                ]
                display_target_world = (
                    None
                    if self.hsgm_display_target is None
                    else list(self.hsgm_display_target)
                )
                detected_target = (
                    None
                    if getattr(self, "detected_target", None) is None
                    else dict(self.detected_target)
                )
                fused_global_candidates = [
                    dict(item)
                    for item in self.latest_fused_global_candidates
                ]
                fused_candidate_stability = dict(
                    getattr(
                        self,
                        "latest_fused_candidate_stability",
                        {},
                    )
                )
                odometry_trajectory = [
                    dict(item)
                    for item in getattr(
                        self,
                        "odometry_trajectory",
                        [],
                    )
                ]
                odom = self.latest_odom
            if global_image is None or global_meta is None:
                return
            if global_meta.get("robot_x") is None and odom is not None:
                position = odom.pose.pose.position
                global_meta["robot_x"] = float(position.x)
                global_meta["robot_y"] = float(position.y)
                global_meta["robot_yaw"] = yaw_from_quaternion(
                    odom.pose.pose.orientation
                )
            if odom is not None:
                global_meta["robot_z"] = float(
                    odom.pose.pose.position.z
                )
            else:
                global_meta["robot_z"] = 0.0
            base, layout, masks = render_hsgm_base(
                global_image,
                global_meta,
                output_size=self.args.hsgm_output_size,
            )
            if base is None:
                return
            panorama_road_mask, panorama_road_projection = (
                self.panorama_road_geometric_projection(
                    global_meta,
                    now=now,
                )
            )
            (
                fused_global_candidates,
                panorama_road_candidate_filter,
            ) = filter_world_candidates_by_panorama_road_mask(
                fused_global_candidates,
                panorama_road_mask,
                global_meta,
                required=bool(
                    getattr(
                        self.args,
                        "panorama_road_segmentation",
                        False,
                    )
                ),
            )
            frontier_candidates = build_geometric_frontier_candidates(
                masks,
                layout,
                semantic_objects,
                min_range_m=self.args.hsgm_candidate_min_range_m,
                max_range_m=self.args.hsgm_candidate_max_range_m,
                max_candidates=self.args.hsgm_max_candidates,
                semantic_clearance_m=self.args.hsgm_semantic_clearance_m,
            )
            navigation_frontier_filter = {
                "checked_count": len(frontier_candidates),
                "kept_count": len(frontier_candidates),
                "rejected_count": 0,
                "rejected_candidates": [],
                "reason": "not_checked",
            }
            robot_pose = (
                float(global_meta.get("robot_x", 0.0)),
                float(global_meta.get("robot_y", 0.0)),
                float(global_meta.get("robot_yaw", 0.0)),
            )
            if frontier_candidates:
                navigation_reachable, reachable_error = (
                    global_bev_reachable_mask(
                        masks,
                        layout,
                        robot_radius_m=float(
                            getattr(
                                self.args,
                                "global_plan_robot_radius_m",
                                0.12,
                            )
                        ),
                    )
                )
                if navigation_reachable is not None:
                    (
                        frontier_candidates,
                        navigation_frontier_filter,
                    ) = (
                        filter_candidates_by_global_navigation_reachability(
                            frontier_candidates,
                            navigation_reachable,
                            layout,
                            robot_pose,
                        )
                    )
                else:
                    navigation_frontier_filter = {
                        "checked_count": len(frontier_candidates),
                        "kept_count": len(frontier_candidates),
                        "rejected_count": 0,
                        "rejected_candidates": [],
                        "reason": str(reachable_error),
                    }
            target_is_detected = (
                detected_target is not None
                and display_target_world is not None
            )
            geometric_target_world = (
                None
                if display_target_world is None
                else list(display_target_world)
            )
            geometric_target_label = (
                "OBSERVE"
                if target_is_detected
                else (
                    "VLM POINT"
                    if geometric_target_world is not None
                    else "TARGET"
                )
            )
            geometry_image, geometry_meta, _ = render_hsgm_bev(
                global_image,
                global_meta,
                output_size=self.args.hsgm_output_size,
                candidates=fused_global_candidates,
                frontier_candidates=frontier_candidates,
                build_candidates=False,
                title_text="GEOMETRIC GLOBAL BEV",
                trajectory=odometry_trajectory,
                target_world=geometric_target_world,
                detected_target=detected_target,
                target_label=geometric_target_label,
                panorama_road_mask=panorama_road_mask,
                panorama_road_opacity=float(
                    getattr(
                        self.args,
                        "panorama_road_map_opacity",
                        0.38,
                    )
                ),
            )
            if geometry_image is None or geometry_meta is None:
                return
            stamp = (
                global_header.stamp
                if global_header is not None
                else self.get_clock().now().to_msg()
            )
            image_header = (
                global_header
                if global_header is not None
                else stamp
            )
            geometry_meta["stamp"] = float(
                stamp.sec
            ) + float(stamp.nanosec) * 1e-9
            geometry_meta["coordinate_space"] = (
                "world_aligned_global_bev_geometry"
            )
            geometry_meta["candidate_source"] = (
                "local_fused_bev"
            )
            geometry_meta["frontier_source"] = (
                "geometric_global_unknown_frontier"
            )
            geometry_meta["candidate_stability"] = dict(
                fused_candidate_stability
            )
            geometry_meta["trajectory_source"] = (
                "odometry_actual_path"
            )
            geometry_meta["trajectory_session_only"] = True
            for metadata_key in (
                "map_source",
                "incremental_global",
                "corridor_focus",
                "geometry_cleanup",
            ):
                if metadata_key in global_meta:
                    value = global_meta[metadata_key]
                    geometry_meta[metadata_key] = (
                        dict(value)
                        if isinstance(value, dict)
                        else value
                    )
            geometry_meta["spatial_memory"] = {
                "session_only": True,
                "source": "approved_navigation_goals",
            }
            geometry_meta["panorama_road_mapping"] = dict(
                panorama_road_projection
            )
            geometry_meta["panorama_road_candidate_filter"] = dict(
                panorama_road_candidate_filter
            )
            geometry_meta[
                "global_navigation_frontier_filter"
            ] = dict(navigation_frontier_filter)

            def with_canvas(items):
                result = []
                for item in items or []:
                    candidate = dict(item)
                    try:
                        pixel = world_to_hsgm_pixel(
                            float(candidate["world_x"]),
                            float(candidate["world_y"]),
                            geometry_meta,
                        )
                    except (KeyError, TypeError, ValueError):
                        pixel = None
                    if pixel is not None:
                        candidate["canvas_u"] = int(round(pixel[0]))
                        candidate["canvas_v"] = int(round(pixel[1]))
                    result.append(candidate)
                return result

            geometry_candidates = with_canvas(
                geometry_meta.get("candidates") or []
            )
            frontier_candidates = with_canvas(
                geometry_meta.get("frontier_candidates") or []
            )
            geometry_meta["candidates"] = geometry_candidates
            geometry_meta["frontier_candidates"] = (
                frontier_candidates
            )
            with self.lock:
                self.latest_geometric_global_bev_image = (
                    geometry_image.copy()
                )
                self.latest_geometric_global_bev_header = image_header
                self.latest_geometric_global_bev_meta = dict(
                    geometry_meta
                )
                self.latest_geometric_global_bev_candidates = [
                    dict(item) for item in geometry_candidates
                ]
                self.latest_geometric_global_bev_frontiers = [
                    dict(item) for item in frontier_candidates
                ]
                self.latest_panorama_road_geometric_mask = (
                    None
                    if panorama_road_mask is None
                    else panorama_road_mask.copy()
                )
                self.latest_panorama_road_geometric_projection = dict(
                    panorama_road_projection
                )
            self.hsgm_geometry_image_pub.publish(
                bgr_to_image_message(
                    geometry_image,
                    image_header,
                )
            )
            self.hsgm_geometry_meta_pub.publish(
                String(
                    data=json.dumps(
                        geometry_meta,
                        ensure_ascii=False,
                    )
                )
            )
        finally:
            self.hsgm_render_lock.release()

    def bev_image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning(
                "BEV image rejected: %s" % exc
            )
            return
        with self.lock:
            self.latest_bev_image = image
            self.latest_bev_header = message.header

    def odom_callback(self, message):
        now = time.monotonic()
        sample_time = odometry_sample_time_s(message, now)
        position = message.pose.pose.position
        world_x = float(position.x)
        world_y = float(position.y)
        world_z = float(position.z)
        world_yaw = yaw_from_quaternion(
            message.pose.pose.orientation
        )
        sample = (
            sample_time,
            world_x,
            world_y,
            world_yaw,
        )
        trajectory_entry = None
        with self.lock:
            self.latest_odom = message
            if (
                getattr(self, "session_start_pose", None) is None
                and math.isfinite(world_x)
                and math.isfinite(world_y)
                and math.isfinite(world_yaw)
            ):
                self.session_start_pose = (
                    world_x,
                    world_y,
                    world_yaw,
                )
            trajectory_entry = append_odometry_trajectory(
                self.odometry_trajectory,
                world_x,
                world_y,
                world_z,
                stamp_ns(message.header.stamp),
            )
            previous_sample_time = getattr(
                self,
                "last_odom_stamp",
                0.0,
            )
            if previous_sample_time > 0.0 and (
                sample_time + 1e-6 < previous_sample_time
                or sample_time - previous_sample_time > 1.0
            ):
                self.motion_samples.clear()
                self.motion_ready = False
                self.stable_since = 0.0
                self.stable_since_monotonic = 0.0
            self.last_odom_stamp = sample_time
            self.last_odom_monotonic = now
            self.motion_samples.append(sample)
            while (
                self.motion_samples
                and sample_time - self.motion_samples[0][0] > 1.0
            ):
                self.motion_samples.popleft()
            if len(self.motion_samples) < 2:
                self.motion_ready = False
            else:
                oldest = self.motion_samples[0]
                span = sample_time - oldest[0]
                if span < 0.7:
                    self.motion_ready = False
                else:
                    distance = math.hypot(
                        sample[1] - oldest[1],
                        sample[2] - oldest[2],
                    )
                    yaw_change = abs(
                        wrap_angle(sample[3] - oldest[3])
                    )
                    self.is_moving = odometry_motion_active(
                        distance,
                        yaw_change,
                        span,
                        self.is_moving,
                    )
                    self.motion_ready = True
                    if self.is_moving:
                        self.stable_since = 0.0
                        self.stable_since_monotonic = 0.0
                    elif self.stable_since <= 0.0:
                        self.stable_since = sample_time
                        self.stable_since_monotonic = now
            mission_completed = bool(
                getattr(self, "mission_completed", False)
            )
            stale_panorama_target = bool(
                self.is_moving
                and not mission_completed
                and (
                    getattr(self, "detected_target", None) is not None
                    or getattr(
                        self,
                        "panorama_detected_box",
                        None,
                    )
                    is not None
                )
            )
        if stale_panorama_target:
            self.clear_detected_target()
            self.get_logger().info(
                "Robot motion started; cleared stale panorama target box"
            )
        if trajectory_entry is not None:
            self.render_hsgm_view()

    def imu_yaw_callback(self, message):
        with self.lock:
            self.latest_imu_yaw = float(message.data)
            self.last_imu_yaw_monotonic = time.monotonic()

    def rear_clearance(self):
        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            return None
        frame = cloud_header.frame_id or self.args.distance_frame
        if frame not in ("body", "base", self.args.distance_frame):
            return None
        try:
            points = np.asarray(
                list(
                    point_cloud2.read_points(
                        cloud,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            self.get_logger().warning(
                "cannot inspect rear LiDAR clearance: %s" % exc
            )
            return None
        if points.ndim != 2 or points.shape[0] < 20:
            return None
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        ground_z = float(np.percentile(z, 5))
        cone = (
            (x < -0.45)
            & (x >= -self.args.rear_scan_range)
            & (np.abs(y) <= 0.16 + 0.12 * np.abs(x))
            & (z > ground_z + 0.15)
        )
        count = int(np.count_nonzero(cone))
        if count < 3:
            return {
                "distance_m": round(self.args.rear_scan_range, 3),
                "points": count,
                "frame": frame,
                "source": "clear",
            }
        distances = np.hypot(x[cone], y[cone])
        return {
            "distance_m": round(float(np.min(distances)), 3),
            "points": count,
            "frame": frame,
            "source": "lidar_rear_cone",
        }

    def front_clearance(self):
        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            return None
        frame = cloud_header.frame_id or self.args.distance_frame
        if frame not in ("body", "base", self.args.distance_frame):
            return None
        try:
            points = np.asarray(
                list(
                    point_cloud2.read_points(
                        cloud,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            self.get_logger().warning(
                "cannot inspect front LiDAR clearance: %s" % exc
            )
            return None
        if points.ndim != 2 or points.shape[0] < 20:
            return None
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        ground_z = float(np.percentile(z, 5))
        cone = (
            (x > 0.45)
            & (x <= self.args.front_scan_range)
            & (np.abs(y) <= 0.25 + 0.18 * x)
            & (z > ground_z + 0.15)
        )
        count = int(np.count_nonzero(cone))
        if count < 3:
            return {
                "distance_m": round(self.args.front_scan_range, 3),
                "points": count,
                "frame": frame,
                "source": "clear",
            }
        return {
            "distance_m": round(float(np.min(x[cone])), 3),
            "points": count,
            "frame": frame,
            "source": "lidar_front_cone",
        }

    def current_yaw(self):
        now = time.monotonic()
        with self.lock:
            imu_yaw = self.latest_imu_yaw
            imu_age = now - self.last_imu_yaw_monotonic
            odom = self.latest_odom
            odom_age = now - self.last_odom_monotonic
        if imu_yaw is not None and imu_age <= 0.3:
            return wrap_angle(imu_yaw)
        if odom is not None and odom_age <= 0.5:
            return yaw_from_quaternion(
                odom.pose.pose.orientation
            )
        try:
            transform, _ = self.lookup_transform(
                self.args.distance_frame, Time()
            )
            return yaw_from_quaternion(transform.transform.rotation)
        except Exception as exc:
            self.get_logger().warning(
                "cannot read base yaw for approved rotation: %s" % exc
            )
            return None

    def publish_rotation_command(self, angular_z):
        command = Twist()
        command.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(command)

    def publish_execution_pause(self, paused):
        publisher = getattr(self, "execution_pause_pub", None)
        if publisher is None:
            return
        message = Bool()
        message.data = bool(paused)
        publisher.publish(message)

    def scan_navigation_status_callback(self, message):
        try:
            payload = json.loads(str(getattr(message, "data", "")))
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        event = str(payload.get("event", "") or "").strip()
        now = time.monotonic()
        grace_seconds = max(
            0.0,
            float(
                getattr(
                    self.args,
                    "agent_recovery_grace_seconds",
                    12.0,
                )
            ),
        )
        with self.lock:
            self.scan_navigation_status = {
                "event": event,
                "detail": str(payload.get("detail", "") or ""),
                "goal_id": str(payload.get("goal_id", "") or ""),
                "received_at": now,
            }
            if event == "recovery_backup":
                self.scan_recovery_guard_until = max(
                    float(
                        getattr(
                            self,
                            "scan_recovery_guard_until",
                            0.0,
                        )
                    ),
                    now + grace_seconds,
                )

    def publish_navigation_cancel(self):
        """Stop SCAN without treating the node's own completion as a cancel."""
        publisher = getattr(self, "navigation_cancel_pub", None)
        if publisher is None:
            return False
        with self.lock:
            self._ignore_self_task_cancel_until = (
                time.monotonic() + 1.5
            )
        message = Bool()
        message.data = True
        publisher.publish(message)
        return True

    def start_rotation(self, angle_deg):
        if not self.args.drive:
            return False, "drive mode is disabled"
        with self.lock:
            if self.rotation_active or self.backup_active:
                return False, "another recovery motion is active"
        yaw = self.current_yaw()
        if yaw is None:
            return False, "base yaw is unavailable"
        try:
            requested = float(angle_deg)
        except (TypeError, ValueError):
            return False, "rotation angle is invalid"
        if not math.isfinite(requested) or abs(requested) < 1e-6:
            return False, "rotation angle is zero"
        requested = max(
            -self.args.max_rotate_deg,
            min(self.args.max_rotate_deg, requested),
        )
        if abs(requested) < self.args.min_rotate_deg:
            requested = math.copysign(
                self.args.min_rotate_deg, requested
            )
        control_requested = requested
        if requested > 0.0:
            control_requested += self.args.rotate_left_compensation_deg
        else:
            control_requested -= self.args.rotate_right_compensation_deg
        control_requested = max(
            -self.args.max_rotate_deg,
            min(self.args.max_rotate_deg, control_requested),
        )

        now = time.monotonic()
        self.publish_execution_pause(True)
        with self.lock:
            self.rotation_active = True
            self.rotation_start_yaw = yaw
            self.rotation_requested_rad = math.radians(
                control_requested
            )
            self.rotation_target_yaw = wrap_angle(
                yaw + math.radians(control_requested)
            )
            self.rotation_deadline = (
                now
                + abs(math.radians(control_requested))
                / max(self.args.rotate_rate, 0.05)
                + 3.0
            )
            self.rotation_resume_at = 0.0
            self.pending_rotation = None
        self.clear_detected_target()
        self.publish_rotation_command(0.0)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "rotate",
                        "rotation_started": True,
                        "rotate_deg": round(requested, 2),
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.get_logger().info(
            "Approved rotation started: %+.1f deg" % requested
        )
        return True, None

    def rotation_tick(self):
        with self.lock:
            active = self.rotation_active
            target = self.rotation_target_yaw
            deadline = self.rotation_deadline
            start_yaw = self.rotation_start_yaw
            requested_rad = self.rotation_requested_rad
        if not active or target is None:
            return
        now = time.monotonic()
        yaw = self.current_yaw()
        if yaw is None:
            self.finish_rotation(False, "base yaw became unavailable")
            return

        error = wrap_angle(target - yaw)
        tolerance = math.radians(self.args.rotate_tolerance_deg)
        if abs(error) <= tolerance:
            actual = math.degrees(wrap_angle(yaw - start_yaw))
            self.finish_rotation(
                True,
                "rotation target reached at %.1f deg" % actual,
            )
            return
        if now >= deadline:
            actual_rad = wrap_angle(yaw - start_yaw)
            moved_enough = (
                actual_rad * requested_rad > 0.0
                and abs(actual_rad) >= 0.5 * abs(requested_rad)
            )
            self.finish_rotation(
                moved_enough,
                "rotation deadline at %.1f deg"
                % math.degrees(actual_rad),
            )
            return
        slow_window = math.radians(self.args.rotate_slow_window_deg)
        slow_phase = abs(error) <= slow_window
        rate_limit = (
            self.args.rotate_slow_rate
            if slow_phase
            else self.args.rotate_rate
        )
        command = max(
            -rate_limit,
            min(
                rate_limit,
                self.args.rotate_position_gain * error,
            ),
        )
        min_command = (
            self.args.rotate_slow_min_command
            if slow_phase
            else self.args.rotate_min_command
        )
        if abs(command) < min_command:
            command = math.copysign(
                min_command, error
            )
        self.publish_rotation_command(command)

    def finish_rotation(self, completed, reason):
        with self.lock:
            if not self.rotation_active:
                return
            self.rotation_active = False
            self.rotation_start_yaw = 0.0
            self.rotation_requested_rad = 0.0
            self.rotation_target_yaw = None
            self.rotation_resume_at = (
                time.monotonic() + self.args.rotation_settle
            )
            self.last_query_at = 0.0
            self.pending_rotation = None
        for _ in range(3):
            self.publish_rotation_command(0.0)
        self.publish_execution_pause(False)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "rotate_done"
                        if completed
                        else "rotate_failed",
                        "rotation_complete": bool(completed),
                        "rotation_reason": reason,
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.get_logger().info(
            "Approved rotation finished: %s; re-querying VLM" % reason
        )

    def publish_backup_command(self, linear_x, angular_z=0.0):
        command = Twist()
        command.linear.x = float(linear_x)
        command.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(command)

    def propose_backup(
        self, distance=None, source="manual", reason="", announce=True
    ):
        if not self.args.drive:
            return False, "drive mode is disabled"
        with self.lock:
            if self.backup_active:
                return False, "a backup is already active"
            if self.rotation_active:
                return False, "wait for the current rotation"
            odom = self.latest_odom
        if odom is None:
            return False, "odometry is unavailable"
        yaw = self.current_yaw()
        if yaw is None:
            return False, "base yaw is unavailable"
        rear = self.rear_clearance()
        if rear is None:
            return False, "rear LiDAR clearance is unavailable"
        rear_distance = float(rear["distance_m"])
        usable = max(
            0.0, rear_distance - self.args.backup_rear_margin
        )
        raw_requested = (
            self.args.backup_distance
            if distance is None
            else float(distance)
        )
        requested = min(raw_requested, usable)
        if requested < self.args.backup_min_distance:
            return False, "后面的空间太小，无法计算出有效后退距离"
        with self.lock:
            self.pending_backup = {
                "backup_distance_m": round(requested, 3),
                "backup_requested_m": round(raw_requested, 3),
                "backup_rear_clearance_m": round(rear_distance, 3),
                "backup_source": source,
                "reason": reason,
            }
            self.locked_result = None
            self.pending_rotation = None
            self.goal_published = False
            self.last_query_at = 0.0
        self.publish_rotation_command(0.0)
        self.publish_backup_command(0.0)
        if announce:
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "walkable": False,
                            "action": "backup",
                            "backup_approval_required": True,
                            "backup_distance_m": round(requested, 3),
                            "backup_requested_m": round(raw_requested, 3),
                            "backup_rear_clearance_m": round(
                                rear_distance, 3
                            ),
                            "backup_source": source,
                            "reason": reason,
                            "approval_required": True,
                        },
                        ensure_ascii=False,
                    )
                )
            )
        self.get_logger().info(
            "Backup proposal from %s: requested %.2f m, %.2f m available "
            "(rear clearance %.2f m); waiting for approval"
            % (source, raw_requested, requested, rear_distance)
        )
        return True, None

    def start_backup(self, distance=None, source="manual", reason=""):
        if not self.args.drive:
            return False, "drive mode is disabled"
        with self.lock:
            if self.backup_active:
                return False, "a backup is already active"
            if self.rotation_active:
                return False, "wait for the current rotation"
            odom = self.latest_odom
        if odom is None:
            return False, "odometry is unavailable"
        yaw = self.current_yaw()
        if yaw is None:
            return False, "base yaw is unavailable"
        rear = self.rear_clearance()
        if rear is None:
            return False, "rear LiDAR clearance is unavailable"
        rear_distance = float(rear["distance_m"])
        usable = rear_distance - self.args.backup_rear_margin
        raw_requested = (
            self.args.backup_distance
            if distance is None
            else float(distance)
        )
        requested = min(raw_requested, usable)
        if requested < self.args.backup_min_distance:
            return False, "not enough clear space behind the robot"

        self.publish_execution_pause(True)
        position = odom.pose.pose.position
        now = time.monotonic()
        with self.lock:
            self.backup_active = True
            self.backup_start_x = float(position.x)
            self.backup_start_y = float(position.y)
            self.backup_start_yaw = yaw
            self.backup_target_distance = requested
            self.backup_travel = 0.0
            self.backup_deadline = (
                now
                + requested / max(self.args.backup_speed, 0.03)
                + 3.0
            )
            self.locked_result = None
            self.pending_rotation = None
            self.pending_backup = None
            self.goal_published = False
            self.last_query_at = 0.0
        self.clear_detected_target()
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        self.marker_pub.publish(markers)
        self.publish_rotation_command(0.0)
        self.publish_backup_command(0.0)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "backup",
                        "backup_started": True,
                        "backup_distance_m": round(requested, 3),
                        "backup_requested_m": round(raw_requested, 3),
                        "backup_rear_clearance_m": round(
                            rear_distance, 3
                        ),
                        "backup_source": source,
                        "reason": reason,
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.get_logger().info(
            "Recovery backup started from %s: requested %.2f m, executing "
            "%.2f m (rear clearance %.2f m)"
            % (source, raw_requested, requested, rear_distance)
        )
        return True, None

    def backup_tick(self):
        with self.lock:
            active = self.backup_active
            start_x = self.backup_start_x
            start_y = self.backup_start_y
            start_yaw = self.backup_start_yaw
            target_distance = self.backup_target_distance
            deadline = self.backup_deadline
            odom = self.latest_odom
        if not active:
            return
        if odom is None:
            self.finish_backup(False, "odometry unavailable")
            return
        yaw = self.current_yaw()
        if yaw is None:
            self.finish_backup(False, "base yaw unavailable")
            return
        position = odom.pose.pose.position
        travel = (
            (float(position.x) - start_x) * math.cos(start_yaw)
            + (float(position.y) - start_y) * math.sin(start_yaw)
        )
        travel = max(0.0, -travel)
        with self.lock:
            self.backup_travel = travel
        stop_lead = min(
            self.args.backup_stop_lead,
            0.5 * target_distance,
        )
        if travel >= max(0.0, target_distance - stop_lead):
            self.finish_backup(True, "target distance reached")
            return
        if time.monotonic() >= deadline:
            self.finish_backup(
                False,
                "backup timeout after %.3f m" % travel,
            )
            return
        rear = self.rear_clearance()
        if (
            rear is not None
            and float(rear["distance_m"])
            <= self.args.backup_rear_margin
        ):
            self.finish_backup(False, "rear obstacle too close")
            return
        yaw_error = wrap_angle(start_yaw - yaw)
        yaw_command = 0.0
        if abs(yaw_error) > math.radians(2.0):
            yaw_command = max(-0.08, min(0.08, 1.2 * yaw_error))
        self.publish_backup_command(
            -self.args.backup_speed, yaw_command
        )

    def finish_backup(self, completed, reason):
        with self.lock:
            if not self.backup_active:
                return
            traveled = self.backup_travel
            self.backup_active = False
            self.backup_target_distance = 0.0
            self.backup_travel = 0.0
            self.backup_deadline = 0.0
            self.rotation_resume_at = (
                time.monotonic() + self.args.rotation_settle
            )
            self.last_query_at = 0.0
        for _ in range(3):
            self.publish_backup_command(0.0)
        self.publish_execution_pause(False)
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "action": "backup_done"
                        if completed
                        else "backup_failed",
                        "backup_complete": bool(completed),
                        "backup_result": reason,
                        "backup_travel_m": round(traveled, 3),
                        "approval_required": False,
                    },
                    ensure_ascii=False,
                )
            )
        )
        if completed:
            self.get_logger().info(
                "Manual recovery backup complete: %.3f m; re-querying VLM"
                % traveled
            )
        else:
            self.get_logger().warning(
                "Manual recovery backup stopped after %.3f m: %s"
                % (traveled, reason)
            )

    def motion_state(self):
        now = time.monotonic()
        with self.lock:
            if (
                self.last_odom_monotonic <= 0.0
                or now - self.last_odom_monotonic > 1.0
            ):
                return "unknown", 0.0
            if not self.motion_ready:
                return "settling", 0.0
            if self.is_moving:
                return "moving", 0.0
            latest_stamp = float(
                getattr(self, "last_odom_stamp", 0.0)
            )
            if latest_stamp > 0.0 and self.stable_since > 0.0:
                stable_for = max(
                    0.0,
                    latest_stamp - self.stable_since,
                )
            else:
                stable_for = (
                    0.0
                    if self.stable_since <= 0.0
                    else now - self.stable_since
                )
            return "stationary", stable_for

    def publish_auto_status(self, force=False):
        motion, stable_for = self.motion_state()
        now = time.monotonic()
        agent_args = getattr(self, "args", None)
        rotation_count = int(
            getattr(self, "auto_rotation_count", 0)
        )
        rotation_total_deg = float(
            getattr(self, "auto_rotation_total_deg", 0.0)
        )
        max_rotations = max(
            1,
            int(
                getattr(
                    agent_args,
                    "agent_max_consecutive_rotations",
                    1,
                )
            ),
        )
        max_rotation_deg = max(
            1.0,
            float(
                getattr(
                    agent_args,
                    "agent_max_consecutive_rotation_deg",
                    120.0,
                )
            ),
        )
        with self.lock:
            if not force and now - self.auto_last_publish < 0.5:
                return
            self.auto_last_publish = now
            mission_distance = 0.0
            mission_yaw_deg = 0.0
            if (
                self.mission_start_pose is not None
                and self.latest_odom is not None
            ):
                position = self.latest_odom.pose.pose.position
                current_yaw = yaw_from_quaternion(
                    self.latest_odom.pose.pose.orientation
                )
                mission_distance = math.hypot(
                    float(position.x) - self.mission_start_pose[0],
                    float(position.y) - self.mission_start_pose[1],
                )
                mission_yaw_deg = math.degrees(
                    wrap_angle(
                        current_yaw - self.mission_start_pose[2]
                    )
                )
            current_subtask = (
                self.instruction_tasks[self.subtask_index]
                if 0 <= self.subtask_index < len(self.instruction_tasks)
                else None
            )
            return_origin_status = (
                return_to_origin_completion_status(
                    self._current_pose_locked(),
                    current_subtask,
                    self.navigation_instruction,
                    previous_mission_start_pose=getattr(
                        self,
                        "previous_mission_start_pose",
                        None,
                    ),
                    session_start_pose=getattr(
                        self,
                        "session_start_pose",
                        None,
                    ),
                    accept_radius_m=float(
                        getattr(
                            agent_args,
                            "agent_return_start_accept_radius_m",
                            RETURN_TO_ORIGIN_ACCEPT_RADIUS_M,
                        )
                    ),
                )
            )
            data = {
                "ok": True,
                "auto_active": self.auto_active,
                "auto_phase": self.auto_phase,
                "auto_cycle": self.auto_cycle,
                "auto_action": self.auto_action,
                "auto_message": self.auto_message,
                "agent_stall_replan_count": int(
                    getattr(
                        self,
                        "auto_stall_replan_count",
                        0,
                    )
                ),
                "agent_stall_replan_seconds": float(
                    getattr(
                        agent_args,
                        "agent_stall_replan_seconds",
                        12.0,
                    )
                ),
                "agent_rotation_count": rotation_count,
                "agent_rotation_max_count": max_rotations,
                "agent_rotation_total_deg": round(
                    rotation_total_deg,
                    2,
                ),
                "agent_rotation_max_deg": max_rotation_deg,
                "agent_rotation_exhausted": (
                    rotation_count >= max_rotations
                    or rotation_total_deg
                    >= max_rotation_deg - 1e-6
                ),
                "motion_state": motion,
                "motion_stable_s": round(stable_for, 2),
                "navigation_instruction": self.navigation_instruction,
                "navigation_guided": bool(self.navigation_instruction),
                "mission_complete": self.mission_completed,
                "mission_distance_m": round(mission_distance, 3),
                "mission_yaw_deg": round(mission_yaw_deg, 2),
                "subtask_index": self.subtask_index,
                "subtask_count": len(self.instruction_tasks),
                "current_subtask": (
                    "" if current_subtask is None
                    else current_subtask.get("task", "")
                ),
                "current_subtask_success": (
                    "" if current_subtask is None
                    else current_subtask.get("success", "")
                ),
                "subtask_verification_busy": (
                    self.subtask_verification_busy
                ),
                "last_subtask_result": self.last_subtask_result,
                "return_to_origin": return_origin_status,
                "front_clearance_m": (
                    None
                    if self.last_subtask_front_clearance is None
                    else round(self.last_subtask_front_clearance, 3)
                ),
                "front_wall_stop_distance_m": (
                    self.args.front_wall_stop_distance
                ),
                "front_min_safe_distance_m": (
                    self.args.front_min_safe_distance
                ),
                "front_too_close": (
                    self.last_subtask_front_clearance is not None
                    and self.last_subtask_front_clearance
                    < self.args.front_min_safe_distance
                ),
                "selection_mode": self.selection_mode,
                "candidate_history_filter": dict(
                    getattr(
                        self,
                        "last_candidate_history_filter",
                        {},
                    )
                ),
            }
        self.auto_status_pub.publish(
            String(data=json.dumps(data, ensure_ascii=False))
        )

    def clear_selection_state(self, resume_execution=True):
        with self.lock:
            had_candidate = self.locked_result is not None
            self.locked_result = None
            self.pending_rotation = None
            self.pending_backup = None
            self.goal_published = False
            self.last_query_at = 0.0
            self.rotation_active = False
            self.rotation_start_yaw = 0.0
            self.rotation_requested_rad = 0.0
            self.rotation_target_yaw = None
            self.backup_active = False
            self._reset_bev_global_route_locked()
            self.mission_completed = False
            self.hsgm_display_target = None
            self.selected_panorama_target = None
        self.publish_rotation_command(0.0)
        self.publish_backup_command(0.0)
        if resume_execution:
            self.publish_execution_pause(False)
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        self.marker_pub.publish(markers)
        return had_candidate

    def _reset_bev_global_route_locked(self):
        route = getattr(
            self,
            "bev_global_route_queue",
            None,
        )
        if route is not None:
            route.clear()
        self.bev_global_route_total = 0
        self.bev_global_route_index = 0
        self.bev_global_route_active_waypoint = None

    def start_auto_mode(self, instruction, subtasks=None):
        if not self.args.drive:
            self.get_logger().warning(
                "Autonomous navigation ignored: drive mode is disabled"
            )
            return
        instruction = " ".join(str(instruction or "").split())[:240]
        if not instruction:
            self.get_logger().warning(
                "Autonomous navigation ignored: instruction is empty"
            )
            return
        subtasks = [
            dict(task) for task in (subtasks or [])
        ]
        started_new_mission = False
        with self.lock:
            if self.auto_active:
                self.auto_message = "自动执行已在运行"
            else:
                started_new_mission = True
                if (
                    getattr(
                        self,
                        "navigation_instruction",
                        "",
                    )
                    and getattr(
                        self,
                        "mission_start_pose",
                        None,
                    )
                    is not None
                ):
                    self.previous_mission_start_pose = tuple(
                        self.mission_start_pose
                    )
                self.navigation_instruction = instruction
                self.mission_completed = False
                self.instruction_tasks = subtasks
                self.subtask_index = 0 if subtasks else -1
                self.subtask_verification_busy = False
                self.last_subtask_result = ""
                self.last_subtask_front_clearance = None
                if self.latest_odom is not None:
                    position = self.latest_odom.pose.pose.position
                    self.mission_start_pose = (
                        float(position.x),
                        float(position.y),
                        yaw_from_quaternion(
                            self.latest_odom.pose.pose.orientation
                        ),
                    )
                else:
                    self.mission_start_pose = None
                self.auto_rotation_count = 0
                self.auto_rotation_total_deg = 0.0
                self.auto_rotation_anchor = (
                    (
                        self.mission_start_pose[0],
                        self.mission_start_pose[1],
                    )
                    if self.mission_start_pose is not None
                    else None
                )
                self.subtask_start_pose = self.mission_start_pose
                self.auto_active = True
                self.auto_phase = "waiting_still"
                self.auto_action_started_at = 0.0
                self.auto_action = "none"
                self.auto_cycle = 0
                self.auto_stall_replan_count = 0
                self._reset_bev_global_route_locked()
                self.auto_message = (
                    "自主导航已启动：子任务 1/%d，等待机械狗停稳"
                    % len(subtasks)
                    if subtasks
                    else (
                        "无需拆分子任务，"
                        "将直接按完整指令自主导航，等待机械狗停稳"
                    )
                )
        if started_new_mission:
            # A completed target box remains visible until the user starts
            # another task.  Starting the next autonomous mission replaces
            # that evidence with a fresh observation cycle.
            self.clear_detected_target()
            self.publish_decision_event(
                "mission_start",
                message=(
                    "自主导航任务已启动；已拆分为 %d 个子任务"
                    % len(subtasks)
                    if subtasks
                    else "自主导航任务已启动；按完整指令直接探索"
                ),
                severity="info",
                status="started",
                details={
                    "subtasks": subtasks,
                    "decomposition_required": bool(subtasks),
                },
            )
        else:
            self.publish_decision_event(
                "mission_start",
                message="启动请求被忽略：自主导航已经在运行",
                severity="warning",
                accepted=False,
                status="already_running",
            )
        self.publish_auto_status(force=True)
        self.get_logger().info(
            "Natural-language navigation started: %s" % instruction
        )

    def _reset_agent_rotation_budget_locked(self, anchor=None):
        self.auto_rotation_count = 0
        self.auto_rotation_total_deg = 0.0
        self.auto_rotation_anchor = anchor

    @staticmethod
    def _odom_xy(odom):
        try:
            position = odom.pose.pose.position
            return float(position.x), float(position.y)
        except (AttributeError, TypeError, ValueError):
            return None

    def agent_rotation_policy(self, odom=None):
        """Return consecutive-rotation state used by prompt and hard guard."""
        odom = (
            getattr(self, "latest_odom", None)
            if odom is None
            else odom
        )
        position = self._odom_xy(odom)
        with self.lock:
            anchor = getattr(self, "auto_rotation_anchor", None)
            if (
                anchor is not None
                and position is not None
                and math.hypot(
                    position[0] - float(anchor[0]),
                    position[1] - float(anchor[1]),
                )
                > 0.35
            ):
                self._reset_agent_rotation_budget_locked(position)
            count = int(
                getattr(self, "auto_rotation_count", 0)
            )
            total_deg = float(
                getattr(self, "auto_rotation_total_deg", 0.0)
            )
        max_rotations = max(
            1,
            int(
                getattr(
                    self.args,
                    "agent_max_consecutive_rotations",
                    1,
                )
            ),
        )
        max_degrees = max(
            1.0,
            float(
                getattr(
                    self.args,
                    "agent_max_consecutive_rotation_deg",
                    120.0,
                )
            ),
        )
        exhausted = (
            count >= max_rotations
            or total_deg >= max_degrees - 1e-6
        )
        return {
            "consecutive_rotations": count,
            "max_consecutive_rotations": max_rotations,
            "consecutive_rotation_deg": round(total_deg, 2),
            "max_consecutive_rotation_deg": max_degrees,
            "rotation_exhausted": exhausted,
            "remaining_rotations": max(
                0,
                max_rotations - count,
            ),
        }

    def task_cancel_callback(self, message):
        if message and message.data:
            with self.lock:
                ignore_until = float(
                    getattr(
                        self,
                        "_ignore_self_task_cancel_until",
                        0.0,
                    )
                )
                if time.monotonic() <= ignore_until:
                    self._ignore_self_task_cancel_until = 0.0
                    return
            self.cancel_all_tasks()

    def cancel_all_tasks(self, reason="用户结束当前任务"):
        """Invalidate every current VLM task and issue an immediate stop."""
        previous_instruction = str(
            getattr(self, "navigation_instruction", "") or ""
        )
        with self.lock:
            self.task_generation = int(
                getattr(self, "task_generation", 0)
            ) + 1
            self.busy = False
            self.selection_requested = False
            self.locked_result = None
            self.pending_rotation = None
            self.pending_backup = None
            self.goal_published = False
            self.rotation_active = False
            self.rotation_target_yaw = None
            self.backup_active = False
            self.rotation_resume_at = 0.0
            self._reset_bev_global_route_locked()
            self.auto_active = False
            self.auto_phase = "idle"
            self.auto_action_started_at = 0.0
            self.auto_action = "none"
            self.auto_stall_replan_count = 0
            self.auto_message = "当前任务已结束"
            if getattr(self, "mission_start_pose", None) is not None:
                self.previous_mission_start_pose = tuple(
                    self.mission_start_pose
                )
            self.navigation_instruction = ""
            self.mission_completed = False
            self.mission_start_pose = None
            self._reset_agent_rotation_budget_locked()
            self.instruction_tasks = []
            self.instruction_decomposition_required = None
            self.instruction_decomposition_instruction = ""
            self.decomposition_busy = False
            self.subtask_index = -1
            self.subtask_start_pose = None
            self.subtask_verification_busy = False
            self.last_subtask_result = ""
            self.last_subtask_front_clearance = None
            self.auto_last_publish = 0.0
            generation = self.task_generation

        # Existing recovery actions publish directly to /cmd_vel.  Clear both
        # execution paths, release the closed-loop controller pause, and send
        # repeated zero commands through the normal safety bridge.
        self.clear_selection_state()
        self.clear_detected_target()
        for _ in range(3):
            self.publish_rotation_command(0.0)
            self.publish_backup_command(0.0)
        self.publish_execution_pause(False)

        self.publish_auto_status(force=True)
        self.publish_instruction_tasks(
            {
                "ok": True,
                "cancelled": True,
                "busy": False,
                "instruction": "",
                "subtasks": [],
            }
        )
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ok": True,
                        "walkable": False,
                        "goal_publishing": False,
                        "approval_required": False,
                        "task_cancelled": True,
                        "message": reason,
                        "task_generation": generation,
                    },
                    ensure_ascii=False,
                )
            )
        )
        self.publish_decision_event(
            "cancelled",
            message=reason,
            severity="info",
            status="cancelled",
            instruction=previous_instruction,
            details={"task_generation": generation},
        )
        self.get_logger().info(
            "All VLM tasks cancelled: %s (generation %d)"
            % (reason, generation)
        )

    def start_auto_selection(self, pause_execution=False):
        had_candidate = self.clear_selection_state(
            resume_execution=not pause_execution
        )
        if pause_execution:
            self.publish_execution_pause(True)
        with self.lock:
            self.auto_cycle += 1
            self.auto_phase = "selecting"
            self.auto_action = "none"
            self.auto_action_started_at = 0.0
            current_subtask = (
                self.instruction_tasks[self.subtask_index]
                if 0 <= self.subtask_index < len(self.instruction_tasks)
                else None
            )
            self.auto_message = (
                "子任务 %d/%d：正在规划下一步"
                % (
                    self.subtask_index + 1,
                    len(self.instruction_tasks),
                )
                if current_subtask is not None
                else (
                    (
                        "第 %d 轮：正在按指令规划下一中间点"
                        if self.navigation_instruction
                        else "第 %d 轮：正在让 VLM 重新选点"
                    )
                    % self.auto_cycle
                )
            )
            self.last_query_at = 0.0
            self.selection_requested = True
            cycle = self.auto_cycle
            message = self.auto_message
        self.publish_auto_status(force=True)
        self.publish_decision_event(
            "planning_cycle_started",
            message=message,
            severity="info",
            status="selecting",
            cycle=cycle,
        )
        self.get_logger().info(
            "Auto cycle %d: requesting a new VLM target "
            "(previous candidate=%s)"
            % (self.auto_cycle, had_candidate)
        )

    def finish_auto(self, message, failed=False, completed=False):
        instruction = str(
            getattr(self, "navigation_instruction", "") or ""
        )
        cycle = getattr(self, "auto_cycle", None)
        with self.lock:
            self.auto_active = False
            self.auto_phase = "idle"
            self.auto_action_started_at = 0.0
            self.auto_action = "none"
            self.auto_message = message
            self.mission_completed = bool(completed)
            self._reset_agent_rotation_budget_locked()
            self._reset_bev_global_route_locked()
        if completed:
            self.publish_navigation_cancel()
        self.publish_auto_status(force=True)
        self.publish_decision_event(
            "mission_finished",
            message=message,
            severity=(
                "error"
                if failed
                else ("success" if completed else "info")
            ),
            accepted=(
                True
                if completed
                else (False if failed else None)
            ),
            status=(
                "failed"
                if failed
                else ("completed" if completed else "finished")
            ),
            instruction=instruction,
            cycle=cycle,
        )
        if failed:
            self.get_logger().warning(
                "Autonomous navigation stopped: %s" % message
            )
        else:
            self.get_logger().info(
                "Autonomous navigation finished: %s" % message
            )

    def return_origin_status_snapshot(
        self,
        subtask=None,
        subtask_index=None,
    ):
        with self.lock:
            instruction = getattr(
                self,
                "navigation_instruction",
                "",
            )
            task_count = len(
                getattr(self, "instruction_tasks", [])
            )
            current_pose = self._current_pose_locked()
            previous_mission_start_pose = getattr(
                self,
                "previous_mission_start_pose",
                None,
            )
            session_start_pose = getattr(
                self,
                "session_start_pose",
                None,
            )
        context = subtask
        if subtask is not None and subtask_index is not None:
            context = return_to_origin_subtask_context(
                subtask,
                instruction,
                int(subtask_index),
                task_count,
            )
        return return_to_origin_completion_status(
            current_pose,
            context,
            instruction,
            previous_mission_start_pose=(
                previous_mission_start_pose
            ),
            session_start_pose=session_start_pose,
            accept_radius_m=float(
                getattr(
                    self.args,
                    "agent_return_start_accept_radius_m",
                    RETURN_TO_ORIGIN_ACCEPT_RADIUS_M,
                )
            ),
        )

    def complete_return_origin_mission_if_ready(
        self,
        motion,
        stable_for,
    ):
        """Finish a direct return instruction before sensor-gated VLM calls."""
        if motion != "stationary" or stable_for < 0.8:
            return False
        with self.lock:
            instruction_tasks = getattr(
                self,
                "instruction_tasks",
                [],
            )
            subtask_index = int(
                getattr(self, "subtask_index", -1)
            )
            if (
                not self.auto_active
                or self.busy
                or getattr(self, "rotation_active", False)
                or getattr(self, "backup_active", False)
                or getattr(self, "pending_rotation", None) is not None
                or getattr(self, "pending_backup", None) is not None
                or 0 <= subtask_index < len(instruction_tasks)
                or getattr(self, "auto_action", "none")
                not in ("none", "goal")
            ):
                return False
        status = self.return_origin_status_snapshot()
        if not (
            status["applicable"]
            and status["within_tolerance"]
            and status.get("distance_m") is not None
        ):
            return False
        message = (
            "已进入出发区域附近：距参考起点 %.2f 米，"
            "在 %.2f 米容差内且已停稳"
            % (
                float(status["distance_m"]),
                float(status["accept_radius_m"]),
            )
        )
        self.get_logger().info(
            "Return-to-origin mission completed before VLM gate: %s"
            % message
        )
        self.finish_auto(message, completed=True)
        return True

    def programmatic_return_subtask_verification(
        self,
        index,
        subtask,
    ):
        status = self.return_origin_status_snapshot(
            subtask=subtask,
            subtask_index=index,
        )
        if not (
            status["applicable"]
            and status["within_tolerance"]
            and status.get("distance_m") is not None
        ):
            return None
        return {
            "completed": True,
            "confidence": 1.0,
            "reason": (
                "已进入出发区域附近：距起点 %.2f 米，"
                "在 %.2f 米容差内且停稳"
                % (
                    float(status["distance_m"]),
                    float(status["accept_radius_m"]),
                )
            ),
            "vlm_completed": None,
            "completion_override": "return_to_origin_tolerance",
            "return_to_origin": dict(status),
        }

    def auto_approve_result(self, result):
        with self.lock:
            if (
                not self.auto_active
                or self.auto_phase != "selecting"
            ):
                return False
            if (
                result.get("ok")
                and result.get("walkable")
                and result.get("target_xyz")
            ):
                # Autonomous goals bypass manual RViz approval, but still use
                # the same publish_goal path as an approved locked result.
                self.locked_result = dict(result)
                self.locked_result["approval_required"] = False
                self.locked_result["auto_approved"] = True
        action = str(result.get("action", "none")).strip().lower()
        self.approval_callback(String(data="approve"))
        with self.lock:
            started = (
                self.goal_published
                or self.rotation_active
                or self.backup_active
            )
            if started:
                self.auto_action = (
                    action
                    if action in ("rotate", "backup")
                    else "goal"
                )
                if self.auto_action == "rotate":
                    try:
                        angle = abs(
                            float(
                                result.get("rotate_deg", 0.0)
                            )
                        )
                    except (TypeError, ValueError):
                        angle = 0.0
                    if getattr(
                        self,
                        "auto_rotation_anchor",
                        None,
                    ) is None:
                        position = self._odom_xy(
                            getattr(self, "latest_odom", None)
                        )
                        self.auto_rotation_anchor = position
                    self.auto_rotation_count = int(
                        getattr(self, "auto_rotation_count", 0)
                    ) + 1
                    self.auto_rotation_total_deg = float(
                        getattr(
                            self,
                            "auto_rotation_total_deg",
                            0.0,
                        )
                    ) + angle
                else:
                    position = self._odom_xy(
                        getattr(self, "latest_odom", None)
                    )
                    self._reset_agent_rotation_budget_locked(
                        position
                    )
                self.auto_action_started_at = time.monotonic()
                self.auto_phase = "waiting_motion"
                self.auto_message = {
                    "rotate": "自动执行：正在旋转",
                    "backup": "自动执行：正在后退",
                    "goal": "自动执行：目标已发送，等待机械狗移动",
                }[self.auto_action]
        self.publish_auto_status(force=True)
        return started

    def mark_latest_goal_reached(self):
        """Mark the latest approved goal once the dog actually stopped near it."""
        with self.lock:
            memory = getattr(self, "spatial_memory", [])
            if not memory:
                return None
            entry = dict(memory[-1])
            if entry.get("reached") is True:
                return entry
            odom = self.latest_odom
        if odom is None:
            return None
        position = odom.pose.pose.position
        try:
            distance = math.hypot(
                float(position.x) - float(entry["world_x"]),
                float(position.y) - float(entry["world_y"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        radius = float(
            getattr(
                self.args,
                "agent_goal_reached_radius_m",
                0.75,
            )
        )
        if distance > radius:
            return None
        with self.lock:
            if not self.spatial_memory:
                return None
            current = self.spatial_memory[-1]
            if int(current.get("sequence", 0)) != int(
                entry.get("sequence", 0)
            ):
                return current
            current["reached"] = True
            current["reached_at"] = round(time.time(), 6)
            current["reached_distance_m"] = round(distance, 3)
            reached = dict(current)
        self.get_logger().info(
            "Spatial-memory goal #%s reached within %.3f m"
            % (
                reached.get("sequence", "?"),
                distance,
            )
        )
        return reached

    def mark_latest_goal_stalled(self, stalled_after_s):
        """Remember a goal that produced no motion so it is not repeated."""
        with self.lock:
            memory = getattr(self, "spatial_memory", [])
            if not memory:
                return None
            entry = memory[-1]
            if entry.get("reached") is True:
                return dict(entry)
            entry["stalled"] = True
            entry["stalled_at"] = round(time.time(), 6)
            entry["stalled_after_seconds"] = round(
                max(0.0, float(stalled_after_s)),
                2,
            )
            stalled_times = entry.setdefault("stalled_count", 0)
            entry["stalled_count"] = int(stalled_times) + 1
            return dict(entry)

    def auto_tick(self):
        now = time.monotonic()
        with self.lock:
            if not self.auto_active:
                return
            phase = self.auto_phase
            busy = self.busy
            action = self.auto_action
            started_at = self.auto_action_started_at
            rotation_active = self.rotation_active
            backup_active = self.backup_active
            active_waypoint = getattr(
                self,
                "bev_global_route_active_waypoint",
                None,
            )
            latest_odom = getattr(self, "latest_odom", None)
            recovery_guard_until = float(
                getattr(
                    self,
                    "scan_recovery_guard_until",
                    0.0,
                )
            )
        motion, stable_for = self.motion_state()
        recovery_guard_active = now < recovery_guard_until
        if self.complete_return_origin_mission_if_ready(
            motion,
            stable_for,
        ):
            return

        if phase == "waiting_still":
            if (
                motion == "stationary"
                and stable_for >= 0.8
                and not busy
            ):
                self.start_auto_selection()
                return
        elif phase == "waiting_motion":
            if motion == "moving":
                with self.lock:
                    self.auto_phase = "waiting_stop"
                    self.auto_message = (
                        "自动执行：动作进行中，等待机械狗停稳"
                    )
                self.publish_auto_status(force=True)
            else:
                route_waypoint_reached = False
                if (
                    action == "goal"
                    and motion == "stationary"
                    and stable_for >= 0.8
                    and now - started_at >= 0.8
                    and active_waypoint is not None
                    and latest_odom is not None
                ):
                    position = latest_odom.pose.pose.position
                    waypoint_distance = math.hypot(
                        float(position.x) - float(active_waypoint[0]),
                        float(position.y) - float(active_waypoint[1]),
                    )
                    route_waypoint_reached = waypoint_distance <= 0.45
                if route_waypoint_reached:
                    if self.continue_bev_global_route():
                        return
                    with self.lock:
                        self.auto_phase = "waiting_stop"
                        self.auto_message = (
                            "自动执行：已到达当前航点，确认最终目标"
                        )
                    self.publish_auto_status(force=True)
                    return
                action_finished = (
                    now - started_at >= 0.5
                    and (
                        (action == "rotate" and not rotation_active)
                        or (action == "backup" and not backup_active)
                    )
                )
                if action_finished:
                    with self.lock:
                        self.auto_phase = "waiting_still"
                        self.auto_message = (
                            "自动执行：动作完成，等待重新选点"
                        )
                    self.publish_auto_status(force=True)
                elif action == "goal":
                    stall_seconds = max(
                        5.0,
                        float(
                            getattr(
                                self.args,
                                "agent_stall_replan_seconds",
                                12.0,
                            )
                        ),
                    )
                    if (
                        motion == "stationary"
                        and stable_for >= stall_seconds
                        and now - started_at >= stall_seconds
                        and not recovery_guard_active
                    ):
                        reached = self.mark_latest_goal_reached()
                        if reached is not None:
                            with self.lock:
                                self.auto_phase = "waiting_still"
                                self.auto_message = (
                                    "自动执行：已到达目标，准备下一轮选点"
                                )
                        else:
                            stalled = self.mark_latest_goal_stalled(
                                now - started_at
                            )
                            with self.lock:
                                self.auto_stall_replan_count += 1
                            self.get_logger().warning(
                                "Agent goal stayed stationary for %.1fs; "
                                "replanning%s"
                                % (
                                    stable_for,
                                    (
                                        " away from goal #%s"
                                        % stalled.get(
                                            "sequence",
                                            "?",
                                        )
                                        if isinstance(stalled, dict)
                                        else ""
                                    ),
                                )
                            )
                            self.start_auto_selection(
                                pause_execution=True
                            )
                            with self.lock:
                                self.auto_message = (
                                    "自动执行：长时间未检测到运动，"
                                    "VLM 正在重新选点"
                                )
                        self.publish_auto_status(force=True)
                        return
                    if (
                        now - started_at > max(
                            45.0,
                            stall_seconds + 30.0,
                        )
                        and not recovery_guard_active
                    ):
                        self.finish_auto(
                            "动作启动超时，自动执行已停止",
                            failed=True,
                        )
                        return
                elif now - started_at > 20.0:
                    self.finish_auto(
                        "动作启动超时，自动执行已停止",
                        failed=True,
                    )
                    return
        elif phase == "waiting_stop":
            if motion == "stationary" and stable_for >= 1.2:
                if (
                    action == "goal"
                    and self.continue_bev_global_route()
                ):
                    return
                if action == "goal":
                    self.mark_latest_goal_reached()
                with self.lock:
                    has_subtask = (
                        0 <= self.subtask_index
                        < len(self.instruction_tasks)
                    )
                if has_subtask:
                    self.start_subtask_verification()
                    return
                with self.lock:
                    self.auto_phase = "waiting_still"
                    self.auto_message = (
                        "自动执行：已停稳，准备下一轮选点"
                    )
                self.publish_auto_status(force=True)

        self.publish_auto_status()

    def start_subtask_verification(self):
        with self.lock:
            if not self.auto_active or self.subtask_verification_busy:
                return
            if not 0 <= self.subtask_index < len(self.instruction_tasks):
                return
            subtask = dict(
                self.instruction_tasks[self.subtask_index]
            )
            index = self.subtask_index
            count = len(self.instruction_tasks)
            generation = self.task_generation
        precomputed_verification = (
            self.programmatic_return_subtask_verification(
                index,
                subtask,
            )
        )
        minimum_panorama_stamp_ns = None
        if precomputed_verification is None:
            panorama_gate = self.settled_panorama_status()
            if not panorama_gate["ready"]:
                with self.lock:
                    if (
                        self.auto_active
                        and 0 <= self.subtask_index
                        < len(self.instruction_tasks)
                    ):
                        self.auto_message = (
                            "子任务 %d/%d：已停稳，等待全景刷新到"
                            "停稳后的画面"
                            % (
                                self.subtask_index + 1,
                                len(self.instruction_tasks),
                            )
                        )
                self.publish_auto_status(force=True)
                return
            minimum_panorama_stamp_ns = int(
                panorama_gate["required_stamp_ns"]
            )
        with self.lock:
            if (
                not self.auto_active
                or self.subtask_verification_busy
                or self.subtask_index != index
            ):
                return
            self.subtask_verification_busy = True
            self.busy = True
            self.auto_phase = "verifying_subtask"
            self.auto_message = (
                (
                    "子任务 %d/%d：已进入起点区域，确认完成"
                    if precomputed_verification is not None
                    else "子任务 %d/%d：停稳后正在判定是否完成"
                )
                % (index + 1, count)
            )
        self.publish_auto_status(force=True)
        self.publish_decision_event(
            "subtask_verification_requested",
            message=(
                "正在验证子任务 %d/%d：%s"
                % (index + 1, count, subtask.get("task", ""))
            ),
            severity="info",
            status="verifying",
            details={
                "subtask_index": index,
                "subtask_count": count,
                "precomputed": precomputed_verification is not None,
                "minimum_panorama_stamp_ns": minimum_panorama_stamp_ns,
            },
        )
        self.get_logger().info(
            "%s subtask %d/%d: %s"
            % (
                (
                    "Programmatically completing"
                    if precomputed_verification is not None
                    else "Verifying"
                ),
                index + 1,
                count,
                subtask.get("task", ""),
            )
        )
        threading.Thread(
            target=self.subtask_verification_worker,
            args=(
                index,
                subtask,
                generation,
                minimum_panorama_stamp_ns,
                precomputed_verification,
            ),
            name="vlm-subtask-verification",
            daemon=True,
        ).start()

    def subtask_verification_worker(
        self,
        index,
        subtask,
        generation,
        minimum_panorama_stamp_ns=None,
        precomputed_verification=None,
    ):
        verification = None
        error = None
        if precomputed_verification is not None:
            verification = dict(precomputed_verification)
        else:
            try:
                verification = self.verify_subtask_completion(
                    index,
                    subtask,
                    minimum_panorama_stamp_ns=(
                        minimum_panorama_stamp_ns
                    ),
                )
            except Exception as exc:
                error = str(exc)
                verification = {
                    "completed": False,
                    "confidence": 0.0,
                    "reason": "判定失败：%s" % error,
                }
                self.get_logger().warning(
                    "Subtask verification failed: %s" % error
                )

        action = "continue"
        with self.lock:
            if generation != self.task_generation:
                return
            front_clearance = verification.get("front_clearance")
            self.last_subtask_front_clearance = (
                float(front_clearance["distance_m"])
                if isinstance(front_clearance, dict)
                and "distance_m" in front_clearance
                else None
            )
            active = (
                self.auto_active
                and self.subtask_index == index
            )
            count = len(self.instruction_tasks)
            if active and verification.get("completed"):
                if 0 <= index < len(self.instruction_tasks):
                    self.instruction_tasks[index]["completed"] = True
                self.last_subtask_result = (
                    "已完成：" + verification.get("reason", "")
                )
                if index + 1 >= count:
                    action = "all_complete"
                else:
                    action = "advance"
                    self.subtask_index = index + 1
                    self.subtask_start_pose = (
                        self._current_pose_locked()
                    )
                    self.last_subtask_result = ""
                    self.last_subtask_front_clearance = None
                    self.auto_phase = "waiting_still"
                    self.auto_message = (
                        "子任务 %d/%d 已完成，开始子任务 %d/%d"
                        % (
                            index + 1,
                            count,
                            index + 2,
                            count,
                        )
                    )
                    self.last_query_at = 0.0
            elif active:
                action = "continue"
                self.last_subtask_result = (
                    "未完成：" + verification.get("reason", "")
                )
                self.auto_phase = "waiting_still"
                self.auto_message = (
                    "子任务 %d/%d 未完成，继续规划"
                    % (index + 1, count)
                )
                self.last_query_at = 0.0
            self.subtask_verification_busy = False
            self.busy = False

        self.publish_decision_event(
            "subtask_verification_result",
            message=(
                "子任务验证完成：%s"
                % verification.get("reason", action)
            ),
            severity=(
                "success"
                if verification.get("completed")
                else "warning"
            ),
            accepted=bool(verification.get("completed")),
            status=action,
            details={
                "subtask_index": index,
                "verification": verification,
            },
        )
        if action == "all_complete":
            self.finish_auto(
                "所有子任务已完成",
                completed=True,
            )
        elif action == "advance":
            self.publish_auto_status(force=True)
        elif action == "continue":
            self.publish_auto_status(force=True)

    def _current_pose_locked(self):
        odom = getattr(self, "latest_odom", None)
        if odom is None:
            return None
        position = odom.pose.pose.position
        return (
            float(position.x),
            float(position.y),
            yaw_from_quaternion(
                odom.pose.pose.orientation
            ),
        )

    def verify_subtask_completion(
        self,
        index,
        subtask,
        minimum_panorama_stamp_ns=None,
    ):
        if minimum_panorama_stamp_ns is not None:
            panorama_gate = self.settled_panorama_status()
            if not panorama_gate["ready"]:
                raise ObservationUnavailableError(
                    "子任务判定前停稳全景已失效：%s"
                    % panorama_gate["reason"]
                )
            minimum_panorama_stamp_ns = max(
                int(minimum_panorama_stamp_ns),
                int(panorama_gate["required_stamp_ns"]),
            )
        bev_snapshot = self.snapshot_vlm_bev()
        with self.lock:
            image = (
                None
                if self.latest_image is None
                else self.latest_image.copy()
            )
            header = self.latest_image_header
            instruction = self.navigation_instruction
            instruction_task_count = len(
                self.instruction_tasks
            )
            subtask_start_pose = self.subtask_start_pose
            previous_mission_start_pose = getattr(
                self,
                "previous_mission_start_pose",
                None,
            )
            session_start_pose = getattr(
                self,
                "session_start_pose",
                None,
            )
            latest_odom = self.latest_odom
        if image is None or header is None:
            raise RuntimeError("front camera image is unavailable")

        distance = 0.0
        yaw_deg = 0.0
        robot_pose = None
        if latest_odom is not None:
            position = latest_odom.pose.pose.position
            current_yaw = yaw_from_quaternion(
                latest_odom.pose.pose.orientation
            )
            robot_pose = (
                float(position.x),
                float(position.y),
                float(current_yaw),
            )
        if subtask_start_pose is not None and latest_odom is not None:
            distance = math.hypot(
                float(position.x) - subtask_start_pose[0],
                float(position.y) - subtask_start_pose[1],
            )
            yaw_deg = math.degrees(
                wrap_angle(current_yaw - subtask_start_pose[2])
            )
        return_origin_context = return_to_origin_subtask_context(
            subtask,
            instruction,
            index,
            instruction_task_count,
        )
        return_origin_status = return_to_origin_completion_status(
            robot_pose,
            return_origin_context,
            instruction,
            previous_mission_start_pose=(
                previous_mission_start_pose
            ),
            session_start_pose=session_start_pose,
            accept_radius_m=float(
                getattr(
                    self.args,
                    "agent_return_start_accept_radius_m",
                    RETURN_TO_ORIGIN_ACCEPT_RADIUS_M,
                )
            ),
        )
        front_clearance = self.front_clearance()
        if front_clearance is None:
            front_distance_text = "不可用"
            front_wall_near = False
            front_too_close = False
        else:
            front_distance_text = "%.2f" % float(
                front_clearance["distance_m"]
            )
            front_wall_near = (
                float(front_clearance["distance_m"])
                <= self.args.front_wall_stop_distance
            )
            front_too_close = (
                float(front_clearance["distance_m"])
                < self.args.front_min_safe_distance
            )

        front = image
        if (
            self.args.vlm_image_width > 0
            and front.shape[1] > self.args.vlm_image_width
        ):
            scale = self.args.vlm_image_width / front.shape[1]
            front = cv2.resize(
                front,
                (
                    self.args.vlm_image_width,
                    max(1, int(round(front.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        front = annotate_temporal_image(
            front,
            "CURRENT_FRONT",
            header.stamp,
            0.0,
        )
        query_images = [
            {
                "label": (
                    "IMAGE 1 CURRENT_FRONT timestamp=%s "
                    "front fisheye camera"
                )
                % format_stamp(header.stamp),
                "jpeg": self._encode_vlm_image(
                    front, self.args.vlm_image_width
                ),
            }
        ]
        global_observations = (
            self.append_autonomous_global_bev_observations(
                query_images,
                bev_snapshot,
                header.stamp,
                panorama_candidates=[],
                robot_pose=robot_pose,
            )
        )
        panorama_snapshot = None
        if minimum_panorama_stamp_ns is not None:
            panorama_gate = self.settled_panorama_status()
            if not panorama_gate["ready"]:
                raise ObservationUnavailableError(
                    "发送子任务判定前停稳全景已失效：%s"
                    % panorama_gate["reason"]
                )
            minimum_panorama_stamp_ns = max(
                int(minimum_panorama_stamp_ns),
                int(panorama_gate["required_stamp_ns"]),
            )
            panorama_snapshot = self.snapshot_vlm_panorama(
                self.get_clock().now().to_msg(),
                minimum_stamp_ns=minimum_panorama_stamp_ns,
            )
            if panorama_snapshot is None:
                raise ObservationUnavailableError(
                    "子任务判定前没有新的停稳后全景帧"
                )
        panorama_rule, _ = self.append_vlm_panorama(
            query_images,
            header.stamp,
            panorama_snapshot=panorama_snapshot,
            selection_view=False,
        )
        panorama_rule = (
            "当前实时全景是 IMAGE %d，用于核验当前实际可见目标、"
            "方向、绿色道路区域与近景遮挡；IMAGE 2 几何全局 BEV "
            "用于核验固定世界位置、道路连通和停靠空间。涉及物体或"
            "场景结构的完成条件应由相应图像支持；返回历史固定位置时，"
            "起点距离容差、停稳状态和几何图位置可以独立证明完成。"
            "当前可见目标只依据当前全景和前置相机，不用未提供的"
            "独立物体类别地图补全。\n"
            % global_observations["panorama_number"]
        )
        bev_rule = (
            "判定分工：路口、拐角、走廊尽头、分叉和可停靠空间必须"
            "依据几何全局 BEV；目标类别、当前外观、朝向和最近距离"
            "必须由当前全景与前置近景确认。几何图提供历史道路结构，"
            "但若与当前全景中明确可见的遮挡冲突，不得忽略当前实际障碍。"
            + panorama_rule
        )
        return_start_rule = ""
        if return_origin_status["applicable"]:
            distance_value = return_origin_status.get("distance_m")
            if distance_value is None:
                return_start_rule = (
                    "返回起点判定：本子任务要求回到较早一次行程的"
                    "出发区域，但当前缺少可靠的历史起点坐标；不要虚构"
                    "精确坐标，可结合历史轨迹和几何全局 BEV 判断。\n"
                )
            else:
                return_start_rule = (
                    "返回起点判定：参考%s的平面距离为 %.2f 米，"
                    "允许进入其 %.2f 米范围内即视为回到出发区域。"
                    "当前 within_start_tolerance=%s。回到起点附近不要求"
                    "厘米级坐标重合，也不要求朝向与最初完全相同；"
                    "只要距离在容差内、已停稳且 front_too_close=false，"
                    "必须判定 completed=true。不得因 target_object_visible="
                    "false、没有物体可供识别或 bev_structure_matches 未"
                    "完全一致而拒绝这个到达结果。\n"
                    % (
                        (
                            "上一次任务的起点"
                            if return_origin_status[
                                "reference_source"
                            ]
                            == "previous_mission_start"
                            else "本次启动时的起点"
                        ),
                        float(distance_value),
                        float(
                            return_origin_status[
                                "accept_radius_m"
                            ]
                        ),
                        (
                            "true"
                            if return_origin_status[
                                "within_tolerance"
                            ]
                            else "false"
                        ),
                    )
                )
        count = len(self.instruction_tasks)
        prompt = (
            "下面按顺序附上图像：CURRENT_FRONT 是机械狗当前前置相机画面，"
            "随后依次是 IMAGE 2 几何全局 BEV 和 IMAGE 3 实时 360 度"
            "全景。\n%s\n"
            "用户完整导航指令：%s\n"
            "当前子任务 %d/%d：%s\n"
            "本子任务完成条件：%s\n"
            "自本子任务开始已移动 %.2f 米，净旋转 %+.1f 度。\n"
            "机器人当前已停稳：true（只有停稳后才会进入本判定）。\n"
            "前方雷达最近正面障碍/墙壁距离：%s 米；"
            "室内近墙阈值：%.2f 米；front_wall_near=%s；"
            "最小安全距离：%.2f 米；front_too_close=%s。\n"
            "距离语义：front_wall_near 表示已经接近障碍物，是停靠完成的"
            "正向证据，不是失败原因。距离在%.2f到%.2f米之间表示已经靠近"
            "但仍保持安全距离。只有 front_too_close=true 才表示过近危险；"
            "若 front_too_close=true，不应判定为安全停靠完成。"
            "%s"
            "当完成条件包含“接近墙壁、走到尽头、在墙前停下”时，"
            "若 front_wall_near=true、front_too_close=false 且机器人已"
            "停稳，应判定为已完成，可结合 BEV 的断头或端点结构确认；"
            "如果完成条件只是“走到路口后停下”，BEV 已清楚"
            "显示交汇、分叉或转向结构且机器人已停稳，即使没有近墙也可以"
            "判定完成。不得把下一子任务是否完成作为当前条件。"
            "请判断当前子任务是否已经完成；不确定时返回 false。"
            "严格只输出JSON："
            '{"completed":false,"front_wall_near":false,'
            '"front_too_close":false,"robot_stopped":true,'
            '"bev_structure_matches":false,"target_object_visible":false,'
            '"confidence":0.8,'
            '"reason":"20字内中文原因"}'
            % (
                global_observations["prompt_block"],
                instruction[:240],
                index + 1,
                count,
                subtask.get("task", ""),
                subtask.get("success", ""),
                distance,
                yaw_deg,
                front_distance_text,
                self.args.front_wall_stop_distance,
                "true" if front_wall_near else "false",
                self.args.front_min_safe_distance,
                "true" if front_too_close else "false",
                self.args.front_min_safe_distance,
                self.args.front_wall_stop_distance,
                return_start_rule + bev_rule,
            )
        )
        decision = query_json(
            self.args,
            prompt,
            query_images,
            max_tokens=256,
        )
        completed_value = decision.get("completed", False)
        if isinstance(completed_value, str):
            completed = completed_value.strip().lower() in (
                "1",
                "true",
                "yes",
            )
        else:
            completed = bool(completed_value)
        vlm_completed = bool(completed)
        completion_override = None
        completion_reason = str(decision.get("reason", ""))[:100]
        if (
            return_origin_status["applicable"]
            and return_origin_status["within_tolerance"]
            and not front_too_close
            and not completed
        ):
            completed = True
            completion_override = "return_to_origin_tolerance"
            completion_reason = (
                "已进入出发区域附近：距起点 %.2f 米，"
                "在 %.2f 米容差内且停稳"
                % (
                    float(return_origin_status["distance_m"]),
                    float(return_origin_status["accept_radius_m"]),
                )
            )
        def decision_bool(name):
            value = decision.get(name, False)
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes")
            return bool(value)

        result = {
            "completed": completed,
            "front_wall_near": front_wall_near,
            "front_too_close": front_too_close,
            "robot_stopped": True,
            "bev_structure_matches": decision_bool(
                "bev_structure_matches"
            ),
            "target_object_visible": decision_bool(
                "target_object_visible"
            ),
            "confidence": max(
                0.0,
                min(1.0, float(decision.get("confidence", 0.0))),
            ),
            "reason": completion_reason,
            "vlm_completed": vlm_completed,
            "completion_override": completion_override,
            "return_to_origin": dict(return_origin_status),
            "front_clearance": front_clearance,
        }
        self.get_logger().info(
            "Subtask %d verification: completed=%s front=%.2fm "
            "front_near=%s too_close=%s stopped=%s "
            "bev_match=%s object_visible=%s return_distance=%s "
            "return_within=%s override=%s"
            % (
                index + 1,
                result["completed"],
                (
                    -1.0
                    if front_clearance is None
                    else float(front_clearance["distance_m"])
                ),
                result["front_wall_near"],
                result["front_too_close"],
                result["robot_stopped"],
                result["bev_structure_matches"],
                result["target_object_visible"],
                (
                    "n/a"
                    if return_origin_status.get("distance_m")
                    is None
                    else "%.2f"
                    % float(return_origin_status["distance_m"])
                ),
                return_origin_status["within_tolerance"],
                result["completion_override"] or "none",
            )
        )
        return result

    def _encode_vlm_image(self, image, width, quality=None):
        encoded = image
        if width > 0 and encoded.shape[1] > width:
            scale = width / encoded.shape[1]
            encoded = cv2.resize(
                encoded,
                (
                    width,
                    max(1, int(round(encoded.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        jpeg_quality = (
            int(self.args.vlm_jpeg_quality)
            if quality is None
            else int(quality)
        )
        ok, buffer = cv2.imencode(
            ".jpg",
            encoded,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                jpeg_quality,
            ],
        )
        if not ok:
            raise RuntimeError("failed to encode VLM image")
        return buffer.tobytes()

    def publish_instruction_tasks(self, payload):
        self.instruction_tasks_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def start_instruction_decomposition(
        self,
        instruction,
        then_start_navigation=False,
    ):
        instruction = " ".join(str(instruction or "").split())[:240]
        if not instruction:
            self.publish_decision_event(
                "decomposition_failed",
                message="自然语言导航指令为空",
                severity="warning",
                accepted=False,
                status="empty_instruction",
                error_code="empty_instruction",
                instruction="",
            )
            self.publish_instruction_tasks(
                {
                    "ok": False,
                    "error": "自然语言导航指令为空",
                    "instruction": "",
                    "subtasks": [],
                }
            )
            return
        with self.lock:
            if self.decomposition_busy or self.busy:
                error = "VLM 正在处理其他请求"
            elif self.auto_active:
                error = "请先结束当前任务再分析指令"
            else:
                error = None
                generation = self.task_generation
                self.decomposition_busy = True
                self.busy = True
                self.instruction_tasks = []
                self.instruction_decomposition_required = None
                self.instruction_decomposition_instruction = instruction
        if error is not None:
            self.publish_decision_event(
                "decomposition_failed",
                message="指令拆解请求被拒绝：%s" % error,
                severity="warning",
                accepted=False,
                status="rejected",
                error_code="decomposition_rejected",
                instruction=instruction,
            )
            self.publish_instruction_tasks(
                {
                    "ok": False,
                    "error": error,
                    "instruction": instruction,
                    "subtasks": [],
                }
            )
            self.get_logger().warning(
                "Instruction decomposition ignored: %s" % error
            )
            return
        self.publish_decision_event(
            "decomposition_requested",
            message="正在判断自然语言指令是否需要拆分为子任务",
            severity="info",
            status="requested",
            instruction=instruction,
            details={"generation": generation},
        )
        self.publish_instruction_tasks(
            {
                "ok": True,
                "busy": True,
                "instruction": instruction,
                "subtasks": [],
            }
        )
        self.get_logger().info(
            "Judging whether navigation instruction needs decomposition: %s"
            % instruction
        )
        threading.Thread(
            target=self.instruction_decomposition_worker,
            args=(instruction, then_start_navigation, generation),
            name="vlm-instruction-decomposition",
            daemon=True,
        ).start()

    def instruction_decomposition_worker(
        self,
        instruction,
        then_start_navigation,
        generation,
    ):
        try:
            decomposition = self.decompose_instruction(instruction)
            with self.lock:
                if generation != self.task_generation:
                    return
            decomposed = bool(decomposition.get("decompose"))
            tasks = (
                list(decomposition.get("subtasks") or [])
                if decomposed
                else []
            )
            elapsed_ms = decomposition.get("elapsed_ms", 0.0)
            reason = str(decomposition.get("reason", "")).strip()
            with self.lock:
                self.instruction_tasks = tasks
                self.instruction_decomposition_required = decomposed
                self.instruction_decomposition_instruction = instruction
            self.publish_decision_event(
                "instruction_decomposed",
                message=(
                    "指令已拆分为 %d 个子任务" % len(tasks)
                    if decomposed
                    else "指令无需拆分，将交给自主 Agent 直接执行"
                ),
                severity="success",
                accepted=True,
                status="decomposed" if decomposed else "direct",
                instruction=instruction,
                details={
                    "decompose": decomposed,
                    "subtasks": tasks,
                    "reason": reason,
                    "elapsed_ms": elapsed_ms,
                },
            )
            self.publish_instruction_tasks(
                {
                    "ok": True,
                    "busy": False,
                    "decompose": decomposed,
                    "instruction": instruction,
                    "subtasks": tasks,
                    "elapsed_ms": elapsed_ms,
                    "reason": reason,
                }
            )
            if decomposed:
                self.get_logger().info(
                    "Instruction decomposed into %d subtasks"
                    % len(tasks)
                )
            else:
                self.get_logger().info(
                    "Instruction needs no decomposition; the Agent will "
                    "use the complete instruction directly"
                )
            if then_start_navigation:
                self.start_auto_mode(
                    instruction=instruction,
                    subtasks=tasks,
                )
        except Exception as exc:
            with self.lock:
                cancelled = generation != self.task_generation
            if cancelled:
                return
            self.publish_decision_event(
                "decomposition_failed",
                message="指令拆解失败：%s" % exc,
                severity="error",
                accepted=False,
                status="failed",
                error_code="decomposition_error",
                instruction=instruction,
                details={
                    "exception_type": type(exc).__name__,
                },
            )
            self.publish_instruction_tasks(
                {
                    "ok": False,
                    "busy": False,
                    "instruction": instruction,
                    "subtasks": [],
                    "error": str(exc),
                }
            )
            self.get_logger().warning(
                "Instruction decomposition failed: %s" % exc
            )
        finally:
            with self.lock:
                if generation == self.task_generation:
                    self.decomposition_busy = False
                    self.busy = False

    def decompose_instruction(self, instruction):
        bev_snapshot = self.snapshot_vlm_bev()
        with self.lock:
            image = (
                None
                if self.latest_image is None
                else self.latest_image.copy()
            )
            header = self.latest_image_header
            odom = self.latest_odom
        if image is None or header is None:
            raise RuntimeError("front camera image is unavailable")
        robot_pose = None
        if odom is not None:
            position = odom.pose.pose.position
            robot_pose = (
                float(position.x),
                float(position.y),
                yaw_from_quaternion(odom.pose.pose.orientation),
            )

        front = annotate_temporal_image(
            cv2.resize(
                image,
                (
                    self.args.vlm_image_width,
                    max(
                        1,
                        int(
                            round(
                                image.shape[0]
                                * self.args.vlm_image_width
                                / image.shape[1]
                            )
                        ),
                    ),
                ),
                interpolation=cv2.INTER_AREA,
            )
            if image.shape[1] > self.args.vlm_image_width
            else image,
            "CURRENT_FRONT",
            header.stamp,
            0.0,
        )
        query_images = [
            {
                "label": (
                    "IMAGE 1 CURRENT_FRONT timestamp=%s "
                    "front fisheye camera"
                )
                % format_stamp(header.stamp),
                "jpeg": self._encode_vlm_image(
                    front, self.args.vlm_image_width
                ),
            }
        ]
        global_observations = (
            self.append_autonomous_global_bev_observations(
                query_images,
                bev_snapshot,
                header.stamp,
                panorama_candidates=[],
                robot_pose=robot_pose,
            )
        )
        panorama_rule, _ = self.append_vlm_panorama(
            query_images,
            header.stamp,
            selection_view=False,
        )
        panorama_rule = (
            "\n当前实时全景是 IMAGE %d，与 IMAGE %d 是同一世界时刻下"
            "的真实 360 度视觉观测；它用于核对目标外观、当前朝向和"
            "近距离遮挡。\n"
            % (
                global_observations["panorama_number"],
                global_observations["geometry_number"],
            )
        )
        map_roles = (
            "自主导航输入定义：前置相机只覆盖前方近景；全景相机是当前"
            "时刻的 360 度真实视觉，绿色表示当前视觉可见道路；"
            "几何全局 BEV 是跨帧维护的世界坐标几何图，主要由时间对齐"
            "的 Mid-360 与 L1 双雷达证据构建；孤立毛刺和零碎噪点已清理，"
            "连续的墙面、成片障碍和主要道路结构保留。当前局部走廊"
            "过滤后会增量合并到持久全局图中，全局范围随探索逐步扩大；"
            "每次局部更新中的左右侧门、玻璃穿透和远处房间不会横向"
            "扩张全局图，已经积累的旧通道和历史不会因离开当前区域而"
            "消失；尚未观测区域显示为未知，不应被当成障碍。它显示可通行、"
            "障碍、未知与历史轨迹，浅灰表示确认可通行、黑色表示确认"
            "障碍、白斜纹表示未知。同一编号的青绿色 P# 是相同地面物理点在这三个"
            "视角中的对应投影；橙色 F# 是可通行区与未知区边界的前沿"
            "探索点。本轮不提供独立物体类别地图，目标存在性只能"
            "依据当前全景和前置相机，不得虚构历史物体位置。"
        )
        prompt = (
            "下面按顺序附上图像：CURRENT_FRONT 是机械狗当前前置相机画面，"
            "随后依次提供 IMAGE 2 几何全局 BEV 和 IMAGE 3 当前全景。\n"
            "%s\n%s\n%s\n"
            "用户的长指令是：%s\n"
            "请先判断这条指令是否真的需要分解成多个阶段；本阶段不要"
            "选择运动目标，也不要执行导航。\n"
            "以下情况不要分解：查找、前往或靠近一个具体目标等单一目标，"
            "例如“找到白色的大门”“靠近饮水机”“走到有编号的椅子旁边”；"
            "“回到一开始出发的地方”“返回起点附近”也是单一返回目标，"
            "不得人为拆成“先寻找起点、再到达起点”两个阶段。"
            "这类指令应直接由 Agent 根据每一轮的当前画面决定下一步怎么走，"
            "不要为了凑子任务而拆开。\n"
            "只有指令明确包含两个以上不同阶段、目标或空间顺序时才分解，"
            "例如“先去某处，再转弯进入另一区域”“经过门口后继续到走廊"
            "尽头”。分解后保留最少必要步骤，通常为2到6个，每个步骤都必须"
            "是短距离可执行动作或明确中间目标，并给出可观察的完成条件。"
            "必须保持原指令的空间关系、转向关系和最终目的，不得增加用户"
            "没有要求的新目的地。\n"
            "严格只输出JSON。无需分解时："
            '{"decompose":false,"reason":"单一目标，不需要拆分",'
            '"subtasks":[]}。需要分解时：'
            '{"decompose":true,"reason":"包含多个可验证阶段",'
            '"subtasks":[{"id":1,"task":"子任务描述",'
            '"success":"完成条件"}]}'
            % (
                map_roles,
                global_observations["prompt_block"],
                panorama_rule,
                instruction[:240],
            )
        )
        started = time.monotonic()
        decision = query_json(
            self.args,
            prompt,
            query_images,
            max_tokens=640,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        result = parse_instruction_decomposition(decision)
        result["elapsed_ms"] = round(elapsed_ms, 1)
        return result

    def maybe_query(self):
        with self.lock:
            if (
                not self.args.auto_select
                and not self.selection_requested
            ):
                return
            if self.decomposition_busy:
                return
            if self.mission_completed and not self.auto_active:
                return
            if self.args.lock_target and self.locked_result is not None:
                return
            if self.pending_rotation is not None:
                return
            if self.pending_backup is not None:
                return
        now = time.monotonic()
        with self.lock:
            if (
                self.rotation_active
                or self.backup_active
                or now < self.rotation_resume_at
            ):
                return
        if now - self.last_query_at < self.args.interval:
            return
        panorama_gate = self.settled_panorama_status()
        if not panorama_gate["ready"]:
            reason = panorama_gate["reason"]
            if reason == "robot_moving":
                wait_message = (
                    "机械狗仍在运动，等待停稳并刷新全景"
                )
            elif reason in (
                "motion_settling",
                "odom_unavailable",
                "waiting_stable_window",
            ):
                wait_message = (
                    "正在确认机械狗已停稳，等待全景刷新"
                )
            else:
                wait_message = (
                    "已停稳，等待全景相机刷新到停稳后的画面"
                )
            with self.lock:
                if (
                    getattr(self, "auto_active", False)
                    and getattr(self, "auto_phase", "") == "selecting"
                ):
                    self.auto_message = wait_message
                last_gate_log = float(
                    getattr(
                        self,
                        "last_panorama_gate_log_monotonic",
                        0.0,
                    )
                )
                should_log = now - last_gate_log >= 2.0
                if should_log:
                    self.last_panorama_gate_log_monotonic = now
            if should_log:
                self.get_logger().info(
                    "VLM query held until panorama is post-settle: "
                    "reason=%s required_stamp_ns=%d "
                    "latest_stamp_ns=%d post_settle_frames=%d/%d"
                    % (
                        reason,
                        panorama_gate["required_stamp_ns"],
                        panorama_gate["latest_stamp_ns"],
                        panorama_gate[
                            "post_settle_frame_count"
                        ],
                        panorama_gate[
                            "required_frame_count"
                        ],
                    )
                )
            return
        candidate_gate = self.settled_candidate_status(
            panorama_gate
        )
        if not candidate_gate["ready"]:
            waiting_frames = (
                "%d/%d"
                % (
                    candidate_gate["completed_frames"],
                    candidate_gate["required_frames"],
                )
            )
            with self.lock:
                if (
                    getattr(self, "auto_active", False)
                    and getattr(self, "auto_phase", "") == "selecting"
                ):
                    self.auto_message = (
                        "已停稳，等待候选点完成稳定预热（%s）"
                        % waiting_frames
                    )
                last_gate_log = float(
                    getattr(
                        self,
                        "last_candidate_gate_log_monotonic",
                        0.0,
                    )
                )
                should_log_candidate_gate = (
                    now - last_gate_log >= 2.0
                )
                if should_log_candidate_gate:
                    self.last_candidate_gate_log_monotonic = now
            if should_log_candidate_gate:
                self.get_logger().info(
                    "VLM query held until candidates are post-settle: "
                    "reason=%s stable_frames=%s stable_for=%.2fs"
                    % (
                        candidate_gate["reason"],
                        waiting_frames,
                        candidate_gate["stable_for_s"],
                    )
                )
            return
        minimum_panorama_stamp_ns = int(
            panorama_gate["required_stamp_ns"]
        )
        with self.lock:
            if (
                self.busy
                or self.latest_image is None
                or self.latest_global_bev_image is None
                or self.latest_global_bev_meta is None
                or (
                    self.latest_panorama_compressed is None
                    and self.latest_panorama_image is None
                )
                or self.latest_odom is None
                or self.latest_camera_info is None
                or self.latest_cloud is None
            ):
                return
            image = self.latest_image.copy()
            header = self.latest_image_header
            camera_info = self.latest_camera_info
            generation = self.task_generation
            self.busy = True
            self.last_query_at = now
            self.selection_requested = False
        threading.Thread(
            target=self.query_worker,
            args=(
                image,
                header,
                camera_info,
                generation,
                minimum_panorama_stamp_ns,
            ),
            name="vlm-pixel-query",
            daemon=True,
        ).start()

    def query_worker(
        self,
        image,
        header,
        camera_info,
        generation,
        minimum_panorama_stamp_ns=None,
    ):
        query_phase = "vlm_request"
        try:
            self.publish_decision_event(
                "vlm_request",
                message="已通过停稳与候选预热门控，正在请求 VLM 决策",
                severity="info",
                status="requesting",
                details={
                    "task_generation": generation,
                    "minimum_panorama_stamp_ns": minimum_panorama_stamp_ns,
                },
            )
            query_kwargs = {
                "task_generation": generation,
            }
            if minimum_panorama_stamp_ns is not None:
                query_kwargs[
                    "minimum_panorama_stamp_ns"
                ] = minimum_panorama_stamp_ns
            result = self.query(
                image,
                header,
                camera_info,
                **query_kwargs
            )
            query_phase = "postprocessing"
            result = self.prepare_autonomous_safe_observation(
                result
            )
            with self.lock:
                cancelled = generation != self.task_generation
            if cancelled:
                return
            action = str(result.get("action", "none")).strip().lower()
            executable_result = bool(
                result.get("ok")
                and (
                    result.get("mission_complete")
                    or (
                        result.get("walkable")
                        and result.get("target_xyz")
                    )
                    or action in ("rotate", "look_around", "backup")
                )
            )
            result_message = str(
                result.get("reason")
                or result.get("error")
                or (
                    "本轮决策已通过校验并准备执行"
                    if executable_result
                    else "本轮决策未产生可执行动作"
                )
            ).strip()
            self.publish_decision_event(
                "decision_result",
                message=result_message,
                severity=(
                    "error"
                    if result.get("ok") is False
                    else ("success" if executable_result else "warning")
                ),
                accepted=executable_result,
                status=(
                    "executable"
                    if executable_result
                    else "not_executable"
                ),
                error_code=str(result.get("error_type") or ""),
                decision=result,
                details={
                    "route_source": result.get("route_source"),
                    "candidate_id": result.get("candidate_id"),
                    "target_source": result.get("target_source"),
                    "target_xyz": result.get("target_xyz"),
                },
            )
            with self.lock:
                guided_mission = bool(self.navigation_instruction)
                auto_selecting = (
                    self.auto_active
                    and self.auto_phase == "selecting"
                )
            if guided_mission and result.get("mission_complete"):
                if auto_selecting:
                    self.finish_auto(
                        "自主导航任务完成",
                        completed=True,
                    )
                else:
                    with self.lock:
                        self.mission_completed = True
                        self.auto_message = "自主导航任务完成"
                    self.publish_auto_status(force=True)
                self.get_logger().info(
                    "Natural-language navigation instruction completed: %s"
                    % result.get("reason", "")
                )
                result["approval_required"] = False
                self.publish_result(result, image, header)
                return
            if (
                self.args.lock_target
                and result.get("ok")
                and result.get("walkable")
                and result.get("target_xyz")
            ):
                result["locked"] = True
                with self.lock:
                    self.locked_result = result
                self.get_logger().info(
                    "VLM floor target locked at %s; waiting for "
                    "the next VLM decision or approval"
                    % format_locked_target_description(result)
                )
                if self.goal_pub is not None:
                    result["approval_required"] = True
                    self.get_logger().info(
                        "Waiting for RViz approval before publishing the goal"
                    )
            elif (
                result.get("action") == "backup"
                and self.goal_pub is not None
            ):
                started, error = self.propose_backup(
                    distance=result.get("backup_requested_m"),
                    source="vlm",
                    reason=result.get("reason", ""),
                    announce=False,
                )
                if started:
                    with self.lock:
                        pending = dict(self.pending_backup)
                    result.update(
                        {
                            "approval_required": True,
                            "backup_approval_required": True,
                            "backup_distance_m": pending[
                                "backup_distance_m"
                            ],
                            "backup_rear_clearance_m": pending[
                                "backup_rear_clearance_m"
                            ],
                            "backup_source": "vlm",
                        }
                    )
                    self.get_logger().info(
                        "VLM requested backup: %.2f m available "
                        "(rear clearance %.2f m); waiting for approval"
                        % (
                            pending["backup_distance_m"],
                            pending["backup_rear_clearance_m"],
                        )
                    )
                else:
                    result.update(
                        {
                            "ok": False,
                            "error": error,
                            "approval_required": False,
                            "backup_started": False,
                        }
                    )
                    self.get_logger().warning(
                        "VLM backup request ignored: %s" % error
                    )
            elif (
                result.get("action") == "rotate"
                and self.goal_pub is not None
            ):
                with self.lock:
                    self.locked_result = None
                    self.pending_rotation = dict(result)
                result["approval_required"] = True
                self.get_logger().info(
                    "No candidate in current view; VLM suggests %+.1f deg. "
                    "Click approval to rotate." % result["rotate_deg"]
                )
            auto_approved = False
            with self.lock:
                auto_selecting = (
                    self.auto_active
                    and self.auto_phase == "selecting"
                )
            auto_goal_ready = bool(
                result.get("ok")
                and result.get("walkable")
                and result.get("target_xyz")
            )
            if auto_selecting and (
                result.get("approval_required") or auto_goal_ready
            ):
                auto_approved = self.auto_approve_result(result)
                if not auto_approved:
                    self.finish_auto(
                        "自动批准失败，自动执行已停止",
                        failed=True,
                    )
            elif auto_selecting and not result.get("ok"):
                self.finish_auto(
                    "VLM 选点失败，自动执行已停止",
                    failed=True,
                )
            elif (
                auto_selecting
                and not result.get("walkable")
                and result.get("action") == "none"
            ):
                now = time.monotonic()
                interval = float(
                    getattr(self.args, "interval", 8.0)
                )
                retry_delay = min(2.0, max(0.0, interval))
                with self.lock:
                    self.selection_requested = True
                    self.last_query_at = (
                        now - max(0.0, interval - retry_delay)
                    )
                    self.auto_message = (
                        "本轮没有可执行选点，任务保持有效；"
                        "%.1f 秒后自动重试" % retry_delay
                    )
                self.get_logger().warning(
                    "Keeping autonomous task active instead of "
                    "invalidating it: %s"
                    % str(
                        result.get("reason", "unknown")
                    )[:120]
                )
                self.publish_auto_status(force=True)
            self.publish_result(
                result, image, header, republish=auto_approved
            )
        except ObservationUnavailableError as exc:
            with self.lock:
                cancelled = generation != self.task_generation
                auto_selecting = (
                    self.auto_active
                    and self.auto_phase == "selecting"
                )
            if cancelled:
                return
            result = {
                "ok": False,
                "error": str(exc),
                "error_type": "observation_unavailable",
                "retryable": True,
                "goal_publishing": False,
                "unix_time": time.time(),
            }
            self.status_pub.publish(
                String(data=json.dumps(result, ensure_ascii=False))
            )
            self.publish_decision_event(
                "observation_unavailable",
                message="观测数据暂时不可用，本轮未发送 VLM 请求：%s" % exc,
                severity="warning",
                accepted=False,
                status="retryable",
                error_code="observation_unavailable",
                details={
                    "retryable": True,
                    "task_generation": generation,
                },
            )
            self.get_logger().warning(
                "VLM observation is temporarily unavailable; "
                "the model request was not sent: %s" % exc
            )
            if auto_selecting:
                now = time.monotonic()
                interval = float(
                    getattr(self.args, "interval", 8.0)
                )
                retry_delay = min(2.0, max(0.0, interval))
                with self.lock:
                    # Keep the autonomous task alive.  Re-arm the query
                    # and allow maybe_query() to retry the fresh sensor
                    # snapshot shortly instead of reporting a VLM outage.
                    self.selection_requested = True
                    self.last_query_at = (
                        now - max(0.0, interval - retry_delay)
                    )
                    self.auto_message = (
                        "观测数据短暂未就绪，%.1f 秒后自动重试"
                        % retry_delay
                    )
                self.get_logger().info(
                    "Keeping autonomous task active; retrying the "
                    "observation in %.1f s" % retry_delay
                )
                self.publish_auto_status(force=True)
        except Exception as exc:
            with self.lock:
                cancelled = generation != self.task_generation
            if cancelled:
                return
            is_request_error = (
                query_phase == "vlm_request"
            )
            error_type = (
                "vlm_request_error"
                if is_request_error
                else "postprocessing_error"
            )
            result = {
                "ok": False,
                "error": str(exc),
                "error_type": error_type,
                "error_phase": query_phase,
                "goal_publishing": False,
                "unix_time": time.time(),
            }
            self.status_pub.publish(
                String(data=json.dumps(result, ensure_ascii=False))
            )
            self.publish_decision_event(
                error_type,
                message=(
                    "VLM 请求失败：%s" % exc
                    if is_request_error
                    else "收到模型结果后的本地后处理失败：%s" % exc
                ),
                severity="error",
                accepted=False,
                status="failed",
                error_code=error_type,
                details={
                    "error_phase": query_phase,
                    "exception_type": type(exc).__name__,
                    "task_generation": generation,
                },
            )
            if is_request_error:
                self.get_logger().warning(
                    "VLM request failed before a model response "
                    "was available: %s" % exc
                )
            else:
                self.get_logger().warning(
                    "VLM local post-processing failed after "
                    "receiving a model response: %s" % exc
                )
            with self.lock:
                auto_selecting = (
                    self.auto_active
                    and self.auto_phase == "selecting"
                )
            if auto_selecting:
                self.finish_auto(
                    (
                        "VLM 查询异常，自动执行已停止"
                        if is_request_error
                        else "本地后处理异常，自动执行已停止"
                    ),
                    failed=True,
                )
        finally:
            with self.lock:
                if generation == self.task_generation:
                    self.busy = False

    def publish_scan_waypoint(self, world_x, world_y):
        goal = PoseStamped()
        goal.header.frame_id = self.args.frame_id
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = float(world_x)
        goal.pose.position.y = float(world_y)
        goal.pose.position.z = 0.0
        goal.pose.orientation.w = 1.0
        self.goal_pub.publish(goal)
        return goal

    def continue_bev_global_route(self):
        """Publish the next waypoint from the current BEV A* route."""
        with self.lock:
            if not self.bev_global_route_queue:
                return False
            self.scan_recovery_guard_until = 0.0
            world_x, world_y = self.bev_global_route_queue.popleft()
            self.bev_global_route_index += 1
            self.bev_global_route_active_waypoint = (
                world_x,
                world_y,
            )
            index = self.bev_global_route_index
            total = self.bev_global_route_total
            self.auto_action = "goal"
            self.auto_action_started_at = time.monotonic()
            self.auto_phase = "waiting_motion"
            self.auto_message = (
                "BEV 全局 A* 路径航点 %d/%d：等待机械狗移动"
                % (index, total)
            )
        self.publish_scan_waypoint(world_x, world_y)
        self.publish_decision_event(
            "route_waypoint_published",
            message=(
                "已发送 BEV 全局 A* 航点 %d/%d [%.3f, %.3f]"
                % (index, total, world_x, world_y)
            ),
            severity="info",
            accepted=True,
            status="published",
            details={
                "waypoint_index": index,
                "waypoint_total": total,
                "waypoint_xy": [float(world_x), float(world_y)],
            },
        )
        self.get_logger().info(
            "Published BEV global A* route waypoint %d/%d: "
            "[%.3f, %.3f]"
            % (index, total, world_x, world_y)
        )
        self.publish_auto_status(force=True)
        return True

    def publish_goal(self, result):
        target = result["target_xyz"]
        publish_x = float(target[0])
        publish_y = float(target[1])
        route_total = 0
        route_index = 0
        with self.lock:
            auto_active = bool(
                getattr(self, "auto_active", False)
            )
            odom = getattr(self, "latest_odom", None)
            route_state = getattr(
                self,
                "bev_global_route_queue",
                None,
            )
            if route_state is not None:
                route_state.clear()
            self.bev_global_route_total = 0
            self.bev_global_route_index = 0
            self.bev_global_route_active_waypoint = None
        global_plan = result.get("global_plan")
        route_queue = []
        if (
            auto_active
            and isinstance(global_plan, dict)
            and global_plan.get("waypoint_xy")
            and odom is not None
        ):
            position = odom.pose.pose.position
            route_queue = build_bev_global_route_queue(
                global_plan.get("waypoint_xy") or [],
                (float(position.x), float(position.y)),
                (publish_x, publish_y),
            )
        if route_queue:
            publish_x, publish_y = route_queue.pop(0)
            route_total = len(route_queue) + 1
            route_index = 1
            with self.lock:
                self.bev_global_route_queue = deque(route_queue)
                self.bev_global_route_total = route_total
                self.bev_global_route_index = route_index
        with self.lock:
            self.bev_global_route_active_waypoint = (
                publish_x,
                publish_y,
            )
        # A stalled-goal replan pauses the previous SCAN execution.  Release
        # that pause only when a fresh, validated goal is ready to publish.
        self.publish_execution_pause(False)
        with self.lock:
            self.scan_recovery_guard_until = 0.0
        goal = self.publish_scan_waypoint(publish_x, publish_y)
        with self.lock:
            self.goal_published = True
        # Once an approved SCAN goal is emitted, the current panorama frame
        # will soon be replaced as the robot moves.  Do not carry the old
        # bounding box onto the new view.
        self.clear_detected_target()
        result["goal_publishing"] = True
        result["goal_topic"] = self.args.goal_topic
        with self.lock:
            memory_entry = append_spatial_goal(
                self.spatial_memory,
                result,
                goal.header.stamp,
                self.args.goal_topic,
            )
        if memory_entry is not None:
            self.get_logger().info(
                "Recorded spatial-memory goal #%d at [%.3f, %.3f] "
                "(distance from previous %.3f m)"
                % (
                    memory_entry["sequence"],
                    memory_entry["world_x"],
                    memory_entry["world_y"],
                    memory_entry["distance_from_previous_m"],
                )
            )
        wake_event = getattr(
            self,
            "panorama_overlay_wake_event",
            None,
        )
        if wake_event is not None:
            wake_event.set()
        self.get_logger().info(
            "Published VLM goal to %s: [%.3f, %.3f, 0.000]"
            % (
                self.args.goal_topic,
                goal.pose.position.x,
                goal.pose.position.y,
            )
        )
        if route_total > 1:
            self.get_logger().info(
                "Using BEV Geometric Global A* route: published 1/%d "
                "waypoints; final target=[%.3f, %.3f]"
                % (route_total, float(target[0]), float(target[1]))
            )
        self.publish_decision_event(
            "goal_published",
            message=(
                "已向 SCAN 发布导航目标 [%.3f, %.3f]%s"
                % (
                    goal.pose.position.x,
                    goal.pose.position.y,
                    (
                        "；全局 A* 路线共 %d 个航点" % route_total
                        if route_total > 1
                        else ""
                    ),
                )
            ),
            severity="success",
            accepted=True,
            status="published",
            decision=result,
            details={
                "goal_topic": self.args.goal_topic,
                "published_waypoint_xy": [
                    float(goal.pose.position.x),
                    float(goal.pose.position.y),
                ],
                "final_target_xyz": [
                    result["target_xyz"][0],
                    result["target_xyz"][1],
                ],
                "route_index": route_index,
                "route_total": route_total,
                "memory_entry": memory_entry,
            },
        )

    def approval_callback(self, message):
        raw = message.data.strip()
        command = raw.lower()
        instruction = ""
        payload = {}
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
                command = str(payload.get("command", "")).strip().lower()
                instruction = str(
                    payload.get("instruction", "")
                ).strip()
            except (ValueError, TypeError) as exc:
                self.get_logger().warning(
                    "Invalid VLM command JSON: %s" % exc
                )
                return
        if command == "mission_start":
            if not instruction:
                self.get_logger().warning(
                    "Navigation instruction is empty"
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "error": "自然语言导航指令为空",
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
                return
            self.clear_detected_target()
            with self.lock:
                # Autonomous navigation is the only navigation mode.
                # Keep the compatibility status field fixed for old
                # subscribers while using all core observations.
                self.selection_mode = "agent"
                decomposition_known = (
                    self.instruction_decomposition_instruction
                    == instruction
                    and self.instruction_decomposition_required
                    is not None
                )
                cached_tasks = (
                    [dict(task) for task in self.instruction_tasks]
                    if (
                        decomposition_known
                        and self.instruction_decomposition_required
                    )
                    else []
                )
            if decomposition_known:
                self.start_auto_mode(
                    instruction=instruction,
                    subtasks=cached_tasks,
                )
            else:
                self.start_instruction_decomposition(
                    instruction,
                    then_start_navigation=True,
                )
            return
        if command == "task_stop":
            self.cancel_all_tasks()
            return
        if command in ("rotate_left_30", "rotate_right_30"):
            angle = 30.0 if command == "rotate_left_30" else -30.0
            started, error = self.start_rotation(angle)
            if not started:
                self.get_logger().warning(
                    "Direct 30-degree rotation ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "rotate",
                                "rotation_started": False,
                                "rotate_deg": angle,
                                "error": error,
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            else:
                self.get_logger().info(
                    "Direct %s 30-degree rotation started"
                    % ("left" if angle > 0.0 else "right")
                )
            return
        if command == "backup":
            started, error = self.propose_backup()
            if not started:
                self.get_logger().warning(
                    "Backup proposal ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "backup",
                                "backup_started": False,
                                "error": error,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            return

        if command != "approve":
            self.get_logger().warning(
                "Ignoring unknown VLM approval command: %s" % command
            )
            return

        with self.lock:
            pending_backup = (
                None
                if self.pending_backup is None
                else dict(self.pending_backup)
            )
            pending_rotation = (
                None
                if self.pending_rotation is None
                else dict(self.pending_rotation)
            )
        if pending_backup is not None:
            started, error = self.start_backup(
                pending_backup.get("backup_distance_m"),
                source=pending_backup.get("backup_source", "manual"),
                reason=pending_backup.get("reason", ""),
            )
            if not started:
                with self.lock:
                    self.pending_backup = None
                self.get_logger().warning(
                    "Approved backup ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "backup",
                                "backup_started": False,
                                "error": error,
                                "approval_required": False,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            return
        if pending_rotation is not None:
            started, error = self.start_rotation(
                pending_rotation.get("rotate_deg", 0.0)
            )
            if started:
                self.get_logger().info(
                    "Approved VLM rotation request executed"
                )
            else:
                self.get_logger().warning(
                    "Approved rotation ignored: %s" % error
                )
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "ok": False,
                                "walkable": False,
                                "action": "rotate",
                                "rotation_started": False,
                                "error": error,
                                "approval_required": True,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            return

        with self.lock:
            if self.locked_result is None:
                self.get_logger().warning(
                    "Approval ignored: no VLM candidate is locked"
                )
                return
            if self.goal_published:
                self.get_logger().warning(
                    "Approval ignored: this VLM candidate was already sent"
                )
                return
            self.locked_result = dict(self.locked_result)
            self.locked_result["approval_required"] = False
            self.locked_result["approved"] = True
            approved_result = dict(self.locked_result)
        self.publish_goal(approved_result)
        self.status_pub.publish(
            String(data=json.dumps(approved_result, ensure_ascii=False))
        )

    def query(
        self,
        image,
        header,
        camera_info,
        task_generation=None,
        minimum_panorama_stamp_ns=None,
    ):
        panorama_settle_frames = None
        def cancelled():
            if task_generation is None:
                return False
            with self.lock:
                return task_generation != self.task_generation

        def cancelled_result():
            return {
                "ok": True,
                "walkable": False,
                "action": "none",
                "goal_publishing": False,
                "approval_required": False,
                "task_cancelled": True,
                "reason": "当前任务已结束",
            }

        if minimum_panorama_stamp_ns is not None:
            panorama_gate = self.settled_panorama_status()
            if not panorama_gate["ready"]:
                raise ObservationUnavailableError(
                    "VLM 决策前机械狗状态或全景画面不再满足"
                    "停稳后观测条件：%s" % panorama_gate["reason"]
                )
            minimum_panorama_stamp_ns = max(
                int(minimum_panorama_stamp_ns),
                int(panorama_gate["required_stamp_ns"]),
            )
            panorama_settle_frames = int(
                panorama_gate.get(
                    "post_settle_frame_count",
                    0,
                )
            )

        query_images = []
        frame_lines = []
        camera_image = image
        if (
            self.args.vlm_image_width > 0
            and camera_image.shape[1] > self.args.vlm_image_width
        ):
            scale = self.args.vlm_image_width / camera_image.shape[1]
            camera_image = cv2.resize(
                camera_image,
                (
                    self.args.vlm_image_width,
                    max(
                        1,
                        int(round(camera_image.shape[0] * scale)),
                    ),
                ),
                interpolation=cv2.INTER_AREA,
            )
        query_image = annotate_temporal_image(
            camera_image,
            "CURRENT_FRONT",
            header.stamp,
            0.0,
        )
        encoded_camera = cv2.imencode(
            ".jpg",
            query_image,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                self.args.vlm_jpeg_quality,
            ],
        )[1].tobytes()
        query_images.append(
            {
                "label": (
                    "IMAGE 1 CURRENT_FRONT timestamp=%s "
                    "front fisheye camera; normalized pixel coordinates"
                )
                % format_stamp(header.stamp),
                "jpeg": encoded_camera,
            }
        )
        frame_lines.append(
            "CURRENT_FRONT: %s" % format_stamp(header.stamp)
        )

        bev_snapshot = self.snapshot_vlm_bev()
        # The standalone semantic-geometric map is no longer supplied to
        # the VLM.  Internal object geometry remains for collision clearance.
        with self.lock:
            navigation_instruction = self.navigation_instruction.strip()
            mission_start_pose = self.mission_start_pose
            previous_mission_start_pose = getattr(
                self,
                "previous_mission_start_pose",
                None,
            )
            session_start_pose = getattr(
                self,
                "session_start_pose",
                None,
            )
            instruction_tasks = [
                dict(task) for task in self.instruction_tasks
            ]
            subtask_index = self.subtask_index
            last_subtask_result = self.last_subtask_result
            # Autonomous navigation is the only exposed navigation mode.
            # Keep the label at the reasoning/status protocol boundary.
            selection_mode = "agent"
            latest_odom = self.latest_odom
            auto_active = bool(
                getattr(self, "auto_active", False)
            )
            semantic_objects = bev_snapshot["semantic_objects"]
            spatial_memory = [
                dict(item)
                for item in getattr(
                    self,
                    "spatial_memory",
                    [],
                )
            ]
        robot_pose = None
        if latest_odom is not None:
            position = latest_odom.pose.pose.position
            robot_pose = (
                float(position.x),
                float(position.y),
                yaw_from_quaternion(
                    latest_odom.pose.pose.orientation
                ),
            )
        rotation_policy_active = auto_active
        rotation_policy = (
            self.agent_rotation_policy(latest_odom)
            if rotation_policy_active
            else {
                "consecutive_rotations": 0,
                "max_consecutive_rotations": max(
                    1,
                    int(
                        getattr(
                            self.args,
                            "agent_max_consecutive_rotations",
                            1,
                        )
                    ),
                ),
                "consecutive_rotation_deg": 0.0,
                "max_consecutive_rotation_deg": max(
                    1.0,
                    float(
                        getattr(
                            self.args,
                            "agent_max_consecutive_rotation_deg",
                            120.0,
                        )
                    ),
                ),
                "rotation_exhausted": False,
                "remaining_rotations": max(
                    1,
                    int(
                        getattr(
                            self.args,
                            "agent_max_consecutive_rotations",
                            1,
                        )
                    ),
                ),
            }
        )
        rotation_policy_block = (
            format_agent_rotation_policy_prompt(rotation_policy)
            if rotation_policy_active
            else ""
        )
        history_filter_summary = {}
        history_filter_block = ""
        agent_panorama_selection = None
        agent_global_observations = None
        agent_frontier_candidates = []
        if selection_mode == "agent":
            # Build one current P-candidate set and share exactly those IDs
            # across the front camera, geometric BEV and panorama.
            agent_panorama_selection = (
                self.snapshot_live_fused_selection()
            )
            panorama_agent_candidates = []
            if isinstance(agent_panorama_selection, dict):
                panorama_agent_candidates = [
                    dict(item)
                    for item in agent_panorama_selection.get(
                        "candidates",
                        [],
                    )
                ]
            (
                _,
                panorama_agent_candidates,
                history_filter_summary,
            ) = filter_agent_candidates_with_spatial_memory(
                [],
                panorama_agent_candidates,
                spatial_memory,
                robot_pose if robot_pose is not None else None,
                recent_count=int(
                    getattr(
                        self.args,
                        "agent_history_window",
                        8,
                    )
                ),
                repeat_radius_m=float(
                    getattr(
                        self.args,
                        "agent_history_repeat_radius_m",
                        1.0,
                    )
                ),
            )
            if isinstance(agent_panorama_selection, dict):
                agent_panorama_selection = dict(
                    agent_panorama_selection
                )
                agent_panorama_selection["candidates"] = [
                    dict(item)
                    for item in panorama_agent_candidates
                ]
            agent_global_observations = (
                self.append_autonomous_global_bev_observations(
                    query_images,
                    bev_snapshot,
                    header.stamp,
                    panorama_candidates=panorama_agent_candidates,
                    robot_pose=robot_pose,
                )
            )
            agent_frontier_candidates = [
                dict(item)
                for item in (
                    agent_global_observations.get(
                        "frontier_candidates"
                    )
                    or []
                )
                if isinstance(item, dict)
            ]
            (
                agent_frontier_candidates,
                _,
                frontier_history_summary,
            ) = filter_agent_candidates_with_spatial_memory(
                agent_frontier_candidates,
                [],
                spatial_memory,
                robot_pose,
                recent_count=int(
                    getattr(
                        self.args,
                        "agent_history_window",
                        8,
                    )
                ),
                repeat_radius_m=float(
                    getattr(
                        self.args,
                        "agent_history_repeat_radius_m",
                        1.0,
                    )
                ),
            )
            history_filter_summary["removed_frontier_ids"] = list(
                frontier_history_summary.get(
                    "removed_frontier_ids",
                    [],
                )
            )
            history_filter_summary["remaining_frontier_count"] = (
                frontier_history_summary.get(
                    "remaining_frontier_count",
                    0,
                )
            )
            if frontier_history_summary.get("filter_active"):
                history_filter_summary["filter_active"] = True
            if (
                frontier_history_summary.get(
                    "all_candidates_overlap_visited"
                )
                and not history_filter_summary.get(
                    "remaining_panorama_count",
                    0,
                )
            ):
                history_filter_summary[
                    "all_candidates_overlap_visited"
                ] = True
            front_annotated, visible_front_candidates = (
                self.annotate_front_camera_candidates(
                    query_image,
                    header,
                    camera_info,
                    agent_global_observations.get(
                        "geometric_candidates"
                    ),
                )
            )
            query_images[0] = {
                "label": (
                    "IMAGE 1 CURRENT_FRONT timestamp=%s "
                    "front fisheye camera; cyan P# markers are only the "
                    "shared candidates visible inside the front field of "
                    "view (%d visible); absent off-view P# still exist "
                    "in IMAGE %d and the panorama"
                )
                % (
                    format_stamp(header.stamp),
                    int(visible_front_candidates),
                    int(agent_global_observations["geometry_number"]),
                ),
                "jpeg": self._encode_vlm_image(
                    front_annotated,
                    self.args.vlm_image_width,
                ),
            }
            frame_lines[0] = (
                "CURRENT_FRONT image 1 (%d visible P#): %s"
                % (
                    int(visible_front_candidates),
                    format_stamp(header.stamp),
                )
            )
            global_panorama_candidates = (
                agent_global_observations.get(
                    "geometric_candidates"
                )
            )
            if isinstance(global_panorama_candidates, list):
                world_by_candidate_id = {
                    int(item["id"]): dict(item)
                    for item in global_panorama_candidates
                    if item.get("id") is not None
                }
                merged_panorama_candidates = []
                for item in panorama_agent_candidates:
                    candidate_id = item.get("id")
                    if candidate_id is None:
                        continue
                    world_candidate = world_by_candidate_id.get(
                        int(candidate_id)
                    )
                    if world_candidate is None:
                        continue
                    merged = dict(world_candidate)
                    merged.update(item)
                    merged_panorama_candidates.append(merged)
                panorama_agent_candidates = (
                    merged_panorama_candidates
                )
                agent_panorama_selection["candidates"] = [
                    dict(item) for item in panorama_agent_candidates
                ]
            self.get_logger().info(
                "Autonomous observations: front_visible_P=%d, "
                "geometry_P=%d, geometry_F=%d, robot_radius=%.2fm"
                % (
                    int(visible_front_candidates),
                    len(
                        agent_global_observations.get(
                            "geometric_candidates"
                        )
                        or []
                    ),
                    len(agent_frontier_candidates),
                    float(
                        getattr(
                            self.args,
                            "global_plan_robot_radius_m",
                            0.12,
                        )
                    ),
                )
            )
            frame_lines.append(
                "GEOMETRIC GLOBAL BEV image %d"
                % agent_global_observations["geometry_number"]
            )
            with self.lock:
                self.last_candidate_history_filter = dict(
                    history_filter_summary
                )
            if history_filter_summary.get("filter_active"):
                history_filter_block = (
                    "\n历史闭环抑制已启用：以下候选与最近已到达目标重合，"
                    "程序已将它们从可选集合中删除。全景移除编号=%s，"
                    "前沿点移除编号=%s。"
                    "不得猜选已删除编号，必须从剩余候选、全景绿色道路"
                    "或几何地图未访问区域继续推进。\n"
                    % (
                        history_filter_summary.get(
                            "removed_panorama_ids"
                        ),
                        history_filter_summary.get(
                            "removed_frontier_ids"
                        ),
                    )
                )
                if history_filter_summary.get(
                    "all_candidates_overlap_visited"
                ):
                    history_filter_block += (
                        "当前全部候选都已删除，画面中没有可执行的前进"
                        "目标。不得继续前往旧位置，也不得用反复旋转代替"
                        "探索；应在几何全局 BEV 的未访问连通路面上选择"
                        "探索点，或选择下一个未被历史抑制的方向。只有"
                        "旋转预算尚未用完且确实需要调整朝向时才旋转。\n"
                    )
            elif history_filter_summary.get(
                "all_candidates_overlap_visited"
            ):
                history_filter_block = (
                    "\n注意：当前全部候选都与最近已到达目标区域重合。"
                    "不得在两个历史位置之间直接往返，也不得靠连续旋转"
                    "等待已访问目标重新出现。应优先在几何全局 BEV 选择"
                    "能通向未访问区域的连通路面点；已经走过的路只能"
                    "作为转移路线，不能再次作为最终探索目标。\n"
                )
        if selection_mode == "agent":
            self.get_logger().info(
                "Autonomous panorama candidates ready: P=%d, F=%d"
                % (
                    len(
                        agent_global_observations[
                            "geometric_candidates"
                        ]
                    ),
                    len(agent_frontier_candidates),
                )
            )
        panorama_input_candidates = []
        panorama_snapshot = None
        if (
            agent_panorama_selection is not None
            and agent_panorama_selection.get(
                "panorama_snapshot"
            )
            is not None
        ):
            panorama_input_candidates = [
                dict(item)
                for item in agent_panorama_selection[
                    "candidates"
                ]
            ]
            panorama_snapshot = (
                agent_panorama_selection[
                    "panorama_snapshot"
                ]
            )
        panorama_rule = ""
        panorama_candidates = []
        panorama_road_mask_capture = {}
        if minimum_panorama_stamp_ns is not None:
            # Candidate geometry remains anchored to the fusion snapshot,
            # while the image actually sent to the VLM is captured as late
            # as possible after the robot has settled.  The robot is
            # stationary, so shared world/P# positions do not change.
            panorama_gate = self.settled_panorama_status()
            if not panorama_gate["ready"]:
                raise ObservationUnavailableError(
                    "机械狗开始运动或停稳观测已失效，取消本次 VLM "
                    "决策：%s" % panorama_gate["reason"]
                )
            minimum_panorama_stamp_ns = max(
                int(minimum_panorama_stamp_ns),
                int(panorama_gate["required_stamp_ns"]),
            )
            reference_stamp = self.get_clock().now().to_msg()
            fresh_panorama = self.snapshot_vlm_panorama(
                reference_stamp,
                minimum_stamp_ns=minimum_panorama_stamp_ns,
            )
            if fresh_panorama is None:
                raise ObservationUnavailableError(
                    "尚未收到足够新的停稳后全景帧，未发送 VLM 请求"
                )
            panorama_snapshot = fresh_panorama
        elif panorama_snapshot is None:
            panorama_snapshot = self.snapshot_vlm_panorama(
                header.stamp
            )
        if panorama_snapshot is not None:
            frame_lines.append(
                "PANORAMA: %s age=%.2fs post_settle_frames=%s"
                % (
                    format_stamp(
                        panorama_snapshot["header"].stamp
                    ),
                    float(
                        panorama_snapshot.get("age_s", 0.0)
                    ),
                    panorama_settle_frames,
                )
            )
        panorama_rule, panorama_candidates = (
            self.append_vlm_panorama(
                query_images,
                header.stamp,
                panorama_input_candidates,
                panorama_snapshot=panorama_snapshot,
                preserve_candidate_ids=True,
                selection_view=False,
                candidate_label_prefix="P",
                road_mask_sink=panorama_road_mask_capture,
            )
        )
        if panorama_rule:
            panorama_rule = (
                "\n当前实时全景是 IMAGE %d。它是三路输入中的 360 度"
                "视觉证据；绿色标记当前可见道路。青色 P# 与 IMAGE 1 "
                "前置相机和 IMAGE %d 几何全局 BEV 上的 P# 具有相同"
                "编号，代表同一个物理地面点。\n"
                % (
                    agent_global_observations[
                        "panorama_number"
                    ],
                    agent_global_observations["geometry_number"],
                )
            )
            if isinstance(panorama_road_mask_capture.get("mask"), np.ndarray):
                panorama_rule += (
                    "本轮所用绿色道路掩膜已经随 VLM 图像保存；若你选择 "
                    "panorama_road，后端会使用同一份掩膜和同一张全景帧"
                    "进行射线-地面投影，不会用后续时刻的新画面替换。\n"
                )
            else:
                panorama_rule += (
                    "本轮没有获得与当前全景严格同步的绿色道路掩膜，"
                    "因此本次禁止返回 panorama_road；请直接在几何全局 "
                    "BEV 的浅灰色连通道路内部选择 geometric 点。\n"
                )
        if panorama_rule:
            frame_lines.append("PANORAMA image")
        if len(query_images) != 3:
            raise ObservationUnavailableError(
                "autonomous navigation requires CURRENT_FRONT plus "
                "geometric global BEV and panorama observations"
            )

        mission_distance = 0.0
        mission_yaw_deg = 0.0
        if mission_start_pose is not None and latest_odom is not None:
            position = latest_odom.pose.pose.position
            current_yaw = yaw_from_quaternion(
                latest_odom.pose.pose.orientation
            )
            mission_distance = math.hypot(
                float(position.x) - mission_start_pose[0],
                float(position.y) - mission_start_pose[1],
            )
            mission_yaw_deg = math.degrees(
                wrap_angle(current_yaw - mission_start_pose[2])
            )
        current_subtask = (
            instruction_tasks[subtask_index]
            if 0 <= subtask_index < len(instruction_tasks)
            else None
        )
        return_origin_status = return_to_origin_completion_status(
            robot_pose,
            current_subtask,
            navigation_instruction,
            previous_mission_start_pose=(
                previous_mission_start_pose
            ),
            session_start_pose=session_start_pose,
            accept_radius_m=float(
                getattr(
                    self.args,
                    "agent_return_start_accept_radius_m",
                    RETURN_TO_ORIGIN_ACCEPT_RADIUS_M,
                )
            ),
        )
        semantic_block = ""
        spatial_memory_block = format_spatial_memory_prompt(
            spatial_memory,
            robot_pose,
        )
        subtask_active = current_subtask is not None
        if subtask_active:
            instruction_block = (
                "用户完整导航指令：%s\n"
                "当前执行子任务 %d/%d：%s\n"
                "本子任务完成条件：%s\n"
                "上一次子任务判定：%s\n"
                "现在只围绕当前子任务选择一个能推进它的短程中间点，"
                "不得提前执行后续子任务。当前选点环节 mission_complete "
                "必须返回 false；子任务是否完成由机械狗停稳后的独立判定"
                "环节决定。如果当前全景没有发现目标，不要停在原地反复"
                "旋转；应优先根据几何全局 BEV 选择能进入未探索区域的"
            "安全道路点，必要时才后退或使用有限的朝向校正旋转。\n"
                % (
                    navigation_instruction[:240],
                    subtask_index + 1,
                    len(instruction_tasks),
                    current_subtask.get("task", ""),
                    current_subtask.get("success", ""),
                    last_subtask_result or "无",
                )
            )
        elif navigation_instruction:
            instruction_block = (
                "用户自然语言导航指令：%s\n"
                "自指令开始已移动 %.2f 米，净旋转 %+.1f 度。\n"
                "这条指令没有拆分为固定子任务，由你结合本轮实时全景、"
                "几何全局 BEV 和前置近景画面，"
                "自行判断下一步该朝哪里走。每轮"
                "只选择一个朝完整指令目标推进的短程中间点，持续朝正确"
                "区域、方向或物体前进，不要偏离指令，也不要自行增加用户"
                "没有要求的目的地。只有当全景中的当前外观、几何地图中的"
                "可通行与停靠空间共同支持已经到达目标且距离足以安全停靠，"
                "或指令要求立即"
                "停止时，才返回 mission_complete=true、action=stop。仅仅暂时"
                "看不到目标或候选点不算完成，也不表示应当反复原地旋转；"
                "此时应先在几何全局 BEV 选择能离开当前区域的安全探索点，"
                "只有在旋转预算未用完且角度确实有助于对准道路时才旋转，"
                "空间不足时可后退。\n"
                % (
                    navigation_instruction[:240],
                    mission_distance,
                    mission_yaw_deg,
                )
            )
        else:
            instruction_block = (
                "当前没有用户自然语言导航指令，请选择安全的可通行方向；"
                "mission_complete 必须返回 false。\n"
            )
        if (
            not subtask_active
            and return_origin_status["applicable"]
        ):
            if return_origin_status.get("distance_m") is None:
                instruction_block += (
                    "本指令要求返回较早行程的出发区域，但当前缺少可靠"
                    "起点坐标；请继续根据历史轨迹和几何全局 BEV 导航，"
                    "不要虚构精确起点。\n"
                )
            else:
                instruction_block += (
                    "返回起点判定基准：当前距参考起点 %.2f 米，"
                    "可接受范围 %.2f 米，within_start_tolerance=%s。"
                    "回到起点附近不要求厘米级重合或相同朝向；只要已在"
                    "容差范围内且机械狗停稳，就应返回 "
                    "mission_complete=true、action=stop，不要为了寻找"
                    "精确原坐标继续绕行或反复选点。\n"
                    % (
                        float(return_origin_status["distance_m"]),
                        float(
                            return_origin_status[
                                "accept_radius_m"
                            ]
                        ),
                        (
                            "true"
                            if return_origin_status[
                                "within_tolerance"
                            ]
                            else "false"
                        ),
                    )
                )
        autonomous_observation_block = (
            agent_global_observations["prompt_block"]
        )
        if selection_mode == "agent":
            panorama_ids = [
                int(item["id"])
                for item in panorama_candidates
            ]
            if panorama_ids:
                panorama_availability = (
                    "当前用于跨图核对的共享候选编号是 %s：P# 在前置"
                    "相机可见范围内、全景和几何全局 BEV 中使用同一编号"
                    "并对应同一物理点；它们只用于辅助核对，不是常规"
                    "选点目标。"
                    % ", ".join(
                        "P%d" % value for value in panorama_ids
                    )
                )
            elif panorama_snapshot is not None:
                panorama_availability = (
                    "当前全景画面没有满足连通性、净空和间隔要求的 "
                    "P 候选点，但仍应进行几何地图选点。"
                )
            else:
                panorama_availability = (
                    "当前帧全景候选不可用；不得声称画面中存在 P#，"
                    "应优先选择几何地图中的安全连通路面点。"
                )
            (
                strategy_rule,
                candidate_json,
                output_note,
            ) = format_agent_geometric_selection_rules()
            selection_rule = (
                "你是机械狗的自主导航 Agent。用户自然语言指令是最高层"
                "任务目标。每轮恰好输入三张图：IMAGE 1 前置相机、"
                "IMAGE 2 几何全局 BEV、IMAGE 3 完整 360 度全景。"
                "本轮输入不含物体类别地图，因此不得声称某个物体"
                "曾出现在未在当前全景或前置相机看到的历史位置。\n"
                "三张图的定义：前置相机只覆盖前方近景；几何全局 BEV "
                "使用固定世界坐标，显示可通行、障碍、未知、机器人箭头、"
                "历史轨迹和全局 A* 可达空间；全景以中心为前方、25% 为"
                "左侧、75% 为右侧，左右边缘在后方相接，用来观察全部方向"
                "和当前真实外观。半透明绿色是全景当前视觉可见路面区域，"
                "几何图中的绿色是同一绿色路面经相机标定、机器人和 TF "
                "投影后的对应区域。\n"
                "候选对应关系：同一个青色 P# 在三张图中表示同一时刻、"
                "同一个物理地面点，编号完全相同；前置相机只画出落入其"
                "前视视场的那部分 P#。不能把同一 P# 当成不同方向，也不能"
                "把全景屏幕左右直接当成固定世界方向；应结合蓝色机器人"
                "箭头和 P# 的跨图位置判断对应关系。\n"
                "自主决策顺序：1) 先判断完整目标或当前子任务基于当前"
                "三张图是否完成；2) 未完成时，优先在全景绿色道路内部"
                "选择清晰路面点并返回 panorama_road 与 panorama_x/y，"
                "后端会按标定把像素精确映射到机器人坐标、世界坐标和"
                "几何 BEV；3) 如果全景绿色区域没有适合推进目标的点，"
                "直接在几何 BEV 方形图框的浅灰连通道路内部选择 geometric "
                "点。P# 只用于跨图核对，不能作为常规选点目标。"
            "所有选点最终都由后端映射到几何 BEV 并执行连通性、"
            "障碍净空和距离检查；全局 A* 优先给路线建议，其历史地图"
            "暂时不完整时交给 SCAN 局部规划器完成最终碰撞检查。"
            "不能绕过程序自行输出"
                "世界坐标。\n"
                "选点检查：点必须位于道路内部或中线，避开黑色障碍、"
                "白色斜纹未知区、墙、家具腿、目标本体、图例、标题和地图"
                "边框；优先约 1.8 到 5.0 米、最好 2.0 到 4.0 米的推进点。"
                "如果局部只有更近的安全路面，也不得停在原地；位置不重复"
                "且道路和 A* 有效时仍可执行。历史轨迹用于避免在同一位置"
                "往返，已走过的道路只能作为通过路线，不能再次成为最终"
                "探索目标。\n"
                "当前全景已经覆盖 360 度，旋转只改变机械狗朝向，不能"
                "扩大全景范围。只有旋转预算未用完且角度用于对准下一段"
                "已确认道路时才允许一次 rotate；禁止连续原地转圈。"
                "只有后方空间不足时才 backup。只有当前三张图和当前位置"
                "共同证明目标已到达且可安全停靠时，才返回 mission_complete。\n"
            ) + strategy_rule
            selection_rule += panorama_availability + "\n"
            output_note = output_note + (
                "你的动作不会等待人工批准：选点、rotate 和 backup 都会"
                "在自主导航中连续执行。"
            )
        cv2.imwrite(
            self.args.query_image_path,
            query_image,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        geometry_number = agent_global_observations[
            "geometry_number"
        ]
        panorama_number = agent_global_observations[
            "panorama_number"
        ]
        bev_intro = (
            "图1 CURRENT_FRONT 是前置相机近景，图%d GEOMETRIC "
            "GLOBAL BEV 是固定世界坐标几何地图，图%d PANORAMA 是"
            "当前完整 360 度全景。三张图共同描述当前环境，职责不同。"
            % (
                geometry_number,
                panorama_number,
            )
        )
        bev_scene_explanation = (
            "\n最终强调的对应关系：全景回答“现在实际看到什么”并提供"
            "绿色可见路面；前置相机确认前方近景；几何全局图回答“该"
            "物体或路面在固定世界中哪里、是否与机器人连通、沿路是否"
            "有障碍”。相同 P# 在三张图中编号相同且表示同一个物理点。"
            "panorama_road 的 panorama_x/y 是全景像素位置，不是世界"
            "坐标；P# 仅用于跨图核对，不是常规选点格式；geometric_x/y "
            "是几何图方形边框内的坐标。后端会拒绝不在绿色路面、不能"
            "映射到几何道路或没有净空的点；全局 A* 只作优先路线建议，"
            "历史全局图暂时缺少连接时仍由 SCAN 对已通过当前场景检查的点"
            "做最终规划。全景已经覆盖 360 度，"
            "视角不足时应选择安全移动点，不能把旋转当作扩大视野的手段。"
        )
        panorama_target_rule = ""
        if panorama_rule:
            near_target_distance_m = float(
                getattr(
                    self.args,
                    "panorama_target_near_distance_m",
                    4.0,
                )
            )
            panorama_target_rule = (
                "\n目标检测输出（仅针对附带的 PANORAMA 图像）：如果用户指令"
                "要求寻找、前往或靠近某个具体物体，并且该物体清晰出现在"
                "当前全景中，必须在 JSON 顶层返回 detected_target："
                '{"label":"目标类别","confidence":0.95,'
                '"bbox_norm":[left,top,right,bottom]}。'
                "bbox_norm 使用该张全景图自身的归一化坐标，左上角为(0,0)，"
                "右下角为(1,1)，left/top/right/bottom 必须紧贴目标的可见"
                "范围，底部中心尽量落在物体与地面的接触位置；只允许填写"
                "全景框，不能把前置相机或 BEV 的坐标填进来。目标类别使用"
                "与用户指令一致、简短的中文名称。若目标被完全遮挡、当前"
                "不可见，或用户只是在要求普通道路导航，则返回 "
                "detected_target=null，绝不能猜测。正常选路 JSON 的"
                " route_source/action 等字段必须保留；选全景绿色道路点时"
                "保留 panorama_x/"
                "panorama_y，选几何地图点时保留 geometric_x/"
                "geometric_y。只在顶层追加目标字段，例如加入 "
                ',"detected_target":{"label":"饮水机",'
                '"confidence":0.95,"bbox_norm":[0.62,0.32,0.66,0.65],'
                '"estimated_distance_m":1.2}。'
                "图中已有的绿色框是系统"
                "上一帧跟踪到的目标，只能用来辅助确认，不能复制旧框；请按"
                "当前全景重新定位。该框只用于把物体映射到雷达地图并选择"
                "带安全距离的观察位置，不是候选编号，也不代替 route_source。"
                "全局 BEV 若出现红色 OBJECT，表示该"
                "目标的世界坐标；若同时出现绿色 OBSERVE，表示程序选定的"
                "安全观察终点，二者之间的连线表示保留的观察距离。"
                "选择几何地图自由点时要避开目标本体及其语义净空区；程序"
                "会再次验证该点属于机器人连通的可行路面。\n"
            ) + self.target_detection_prompt_block()
            search_object_for_prompt = (
                extract_autonomous_search_object(
                    navigation_instruction
                )
            )
            if search_object_for_prompt:
                panorama_target_rule += (
                    "\n目标“%s”的类别判别规则：%s\n"
                    % (
                        search_object_for_prompt,
                        semantic_object_guidance(
                            search_object_for_prompt
                        ),
                    )
                )
            panorama_target_rule += (
                "\n如果当前全景已经清晰确认目标，并且目标估算距离不超过"
                "当前安全观察距离 %.2f 米，说明机械狗已经位于附近观察"
                "位置：必须返回 mission_complete=true、action=stop，并"
                "保留 detected_target 和 estimated_distance_m，"
                "不要再选择更近的道路点或继续寻找其他方向。\n"
                % near_target_distance_m
            )
        no_candidate_rule = (
            "如果存在 F# 前沿点、全景绿色道路点或几何地图自由点，"
            "action 返回 none，"
            "backup_required 返回 false。如果没有任何可靠候选点，"
            "不要猜测坐标；先在几何全局 BEV 寻找并选择能离开当前"
            "位置的安全连通路面点。只有当前全景、前置相机和几何图都无法"
            "给出移动点时，才允许在旋转预算尚未耗尽的情况下用一次"
            "旋转对准道路：action=rotate，direction 只能为 left 或 "
            "right，rotate_deg 为正数幅值（0到90度）。旋转预算耗尽后"
            "禁止 action=rotate、turn 或 look_around，绝不能只因为"
            "当前全景没看到目标而反复原地旋转。若正前方被墙、门框、"
            "家具等近距离封死，且地图也显示周围没有可走方向或空间"
            "不足以转身，才建议后退：action=backup，backup_required "
            "返回 true，backup_distance_m 为0.1到0.3米；机器人后方"
            "净空仍会由雷达再次限制。"
        )
        prompt = (
            "下面按顺序附上图像：\n%s\n"
            "图1 CURRENT_FRONT 是机械狗前置鱼眼相机当前画面；"
            "%s\n"
            % ("\n".join(frame_lines), bev_intro)
        ) + autonomous_observation_block + panorama_rule + (
            instruction_block
        ) + semantic_block + (
            spatial_memory_block
        ) + rotation_policy_block + history_filter_block + selection_rule + panorama_target_rule + (
            no_candidate_rule
            + "有多个合法候选时，优先选择当前朝向可平滑延续的短程候选；"
            "只有用户任务、唯一可通道路或通道拓扑确实要求时，才选择"
            "后方候选或建议大幅掉头。"
            + output_note
            + "导航选点只接受 panorama_road 的 panorama_x/y、"
            "geometric 的 geometric_x/y、frontier 的 candidate_id=\"F#\"；"
            "检测目标时才额外返回 detected_target.bbox_norm。"
            + "严格只输出JSON："
            + candidate_json
            + "无候选点时："
            '{"walkable":false,"action":"rotate","backup_required":false,'
            '"direction":"left","rotate_deg":30,"mission_complete":false,'
            '"confidence":0.8,"reason":"正前方无可用地面通道"}'
            "需要后退时："
            '{"walkable":false,"action":"backup","backup_required":true,'
            '"backup_distance_m":0.3,"mission_complete":false,'
            '"confidence":0.8,'
            '"reason":"前方通道封死，需要后退恢复通行空间"}'
            "已完成指令时："
            '{"walkable":false,"action":"stop","backup_required":false,'
            '"mission_complete":true,"confidence":0.9,'
            '"reason":"已到达指令目标"}'
            + (
                "旋转预算已经耗尽；上面的 rotate JSON 只用于展示字段格式，"
                "本次严禁照抄，必须返回安全探索点或 backup。"
                if rotation_policy.get("rotation_exhausted")
                else ""
            )
            + bev_scene_explanation
            + output_note
        )
        self.get_logger().info(
            "VLM %d-image input: %s"
            % (len(query_images), " | ".join(frame_lines))
        )

        def enforce_agent_rotation_limit(candidate_decision):
            if (
                not rotation_policy_active
                or not rotation_policy.get("rotation_exhausted")
                or not decision_requests_rotation(candidate_decision)
            ):
                return candidate_decision

            fallback = None
            if agent_global_observations is not None:
                geometric_exploration = (
                    build_agent_exploration_candidates(
                        agent_global_observations.get(
                            "geometric_masks"
                        ),
                        agent_global_observations.get(
                            "geometric_meta"
                        ),
                        semantic_objects,
                        spatial_memory,
                        min_range_m=max(
                            0.75,
                            getattr(
                                self.args,
                                "geometric_click_min_range_m",
                                0.35,
                            ),
                        ),
                        max_range_m=getattr(
                            self.args,
                            "geometric_click_max_range_m",
                            5.5,
                        ),
                        repeat_radius_m=getattr(
                            self.args,
                            "agent_history_repeat_radius_m",
                            1.0,
                        ),
                    )
                )
                navigation_reachable, _ = (
                    global_bev_reachable_mask(
                        agent_global_observations.get(
                            "geometric_masks"
                        ),
                        agent_global_observations.get(
                            "geometric_meta"
                        ),
                        robot_radius_m=getattr(
                            self.args,
                            "global_plan_robot_radius_m",
                            0.12,
                        ),
                    )
                )
                if navigation_reachable is not None:
                    (
                        geometric_exploration,
                        _,
                    ) = (
                        filter_candidates_by_global_navigation_reachability(
                            geometric_exploration,
                            navigation_reachable,
                            agent_global_observations.get(
                                "geometric_meta"
                            ),
                            robot_pose,
                        )
                    )
                fallback = select_exploration_route_decision(
                    agent_frontier_candidates,
                    [],
                    robot_pose,
                    geometric_candidates=geometric_exploration,
                )
            if fallback is None:
                raise RuntimeError(
                    "旋转预算已耗尽，且几何地图没有可安全离开当前"
                    "位置的连通探索点；拒绝继续原地旋转"
                )
            route_text = (
                "geometric=(%.3f, %.3f)"
                % (
                    fallback["geometric_x"],
                    fallback["geometric_y"],
                )
                if fallback.get("route_source") == "geometric"
                else "%s candidate_id=%s"
                % (
                    fallback.get("route_source", "unknown"),
                    fallback.get("candidate_id"),
                )
            )
            self.get_logger().warning(
                "VLM rotation budget exhausted at the same position "
                "(%d rotation(s), %.1f deg); forcing safe exploration "
                "route %s"
                % (
                    rotation_policy.get(
                        "consecutive_rotations",
                        0,
                    ),
                    rotation_policy.get(
                        "consecutive_rotation_deg",
                        0.0,
                    ),
                    route_text,
                )
            )
            return fallback

        def validate_agent_decision(
            candidate_decision,
            allow_candidate_fallback=False,
        ):
            return validate_agent_selection_decision(
                candidate_decision,
                agent_frontier_candidates,
                panorama_candidates,
                agent_global_observations.get("geometric_masks"),
                agent_global_observations.get("geometric_meta"),
                agent_global_observations.get("semantic_objects")
                or semantic_objects,
                min_geometric_range_m=getattr(
                    self.args,
                    "geometric_click_min_range_m",
                    0.35,
                ),
                max_geometric_range_m=getattr(
                    self.args,
                    "geometric_click_max_range_m",
                    5.5,
                ),
                geometric_clearance_m=getattr(
                    self.args,
                    "geometric_click_clearance_m",
                    0.28,
                ),
                geometric_semantic_clearance_m=getattr(
                    self.args,
                    "geometric_click_semantic_clearance_m",
                    0.5,
                ),
                geometric_snap_max_m=getattr(
                    self.args,
                    "geometric_click_snap_max_m",
                    1.25,
                ),
                global_robot_radius_m=getattr(
                    self.args,
                    "global_plan_robot_radius_m",
                    0.12,
                ),
                allow_global_route_fallback=bool(
                    getattr(
                        self.args,
                        "agent_allow_global_route_fallback",
                        False,
                    )
                ),
                allow_validated_candidate=allow_candidate_fallback,
                panorama_road_resolver=lambda candidate_decision: (
                    self.resolve_panorama_road_candidate(
                        candidate_decision,
                        panorama_snapshot,
                        agent_global_observations.get(
                            "geometric_masks"
                        ),
                        agent_global_observations.get(
                            "geometric_meta"
                        ),
                        agent_global_observations.get(
                            "semantic_objects"
                        )
                        or semantic_objects,
                        panorama_road_mask_capture.get("mask"),
                        alignment_candidates=panorama_candidates,
                    )
                ),
            )

        def request_agent_candidate_fallback(validation_error):
            panorama_ids = [
                int(item["id"])
                for item in panorama_candidates
                if item.get("id") is not None
            ]
            if not panorama_ids:
                return None, detected_target, 0.0
            fallback_started = time.monotonic()
            fallback_diagnostics = {}
            if cancelled():
                return cancelled_result(), detected_target, 0.0
            try:
                fallback_decision = query_json(
                    self.args,
                    build_agent_candidate_fallback_prompt(
                        prompt,
                        validation_error,
                        panorama_ids,
                    ),
                    query_images,
                    diagnostics=fallback_diagnostics,
                    max_tokens=384,
                )
            except Exception as exc:
                elapsed_ms = (
                    time.monotonic() - fallback_started
                ) * 1000.0
                self.get_logger().warning(
                    "VLM candidate recovery request failed (%s); "
                    "continuing with program-validated candidates"
                    % exc
                )
                return None, detected_target, elapsed_ms
            if cancelled():
                return cancelled_result(), detected_target, 0.0
            fallback_target = self.update_detected_target_from_decision(
                fallback_decision,
                panorama_snapshot if panorama_rule else None,
                accept_near_target=accept_autonomous_near_target,
            )
            fallback_decision = enforce_agent_rotation_limit(
                fallback_decision
            )
            elapsed_ms = (time.monotonic() - fallback_started) * 1000.0
            self.publish_vlm_reasoning(
                fallback_diagnostics,
                fallback_decision,
                selection_mode=selection_mode,
                attempt=3,
                elapsed_ms=elapsed_ms,
            )
            return fallback_decision, fallback_target, elapsed_ms

        def programmatic_candidate_fallback(validation_error):
            ordered = []
            recommended = select_exploration_route_decision(
                agent_frontier_candidates,
                panorama_candidates,
                robot_pose,
            )
            if isinstance(recommended, dict):
                ordered.append(recommended)
            for source, candidates in (
                ("frontier", agent_frontier_candidates),
                ("panorama", panorama_candidates),
            ):
                for item in candidates or []:
                    if item.get("id") is None:
                        continue
                    ordered.append(
                        {
                            "walkable": True,
                            "route_source": source,
                            "candidate_id": int(item["id"]),
                            "action": "none",
                            "backup_required": False,
                            "mission_complete": False,
                            "confidence": 0.60,
                            "reason": (
                                "几何选点连续失败，程序改用已验证"
                                "候选继续探索"
                            ),
                        }
                    )
            seen = set()
            for candidate_decision in ordered:
                source = str(candidate_decision.get("route_source", ""))
                candidate_id = candidate_decision.get("candidate_id")
                key = (source, candidate_id)
                if key in seen:
                    continue
                seen.add(key)
                validation = validate_agent_decision(
                    candidate_decision,
                    allow_candidate_fallback=True,
                )
                if validation["error"]:
                    self.get_logger().warning(
                        "Candidate fallback rejected %s candidate %s: %s"
                        % (
                            source,
                            candidate_id,
                            validation["error"],
                        )
                    )
                    continue
                candidate_decision = dict(candidate_decision)
                candidate_decision.pop("rotation_limit_fallback", None)
                candidate_decision["validated_candidate_fallback"] = True
                candidate_decision["fallback_reason"] = str(
                    validation_error
                )[:160]
                return candidate_decision, validation
            return None, None

        accept_autonomous_near_target = bool(
            selection_mode == "agent"
            and navigation_instruction
            and not subtask_active
        )
        autonomous_search_object = (
            extract_autonomous_search_object(
                navigation_instruction
            )
            if accept_autonomous_near_target
            else ""
        )

        def visual_mission_completion(
            detected_target_value,
            current_decision,
            elapsed_value_ms,
        ):
            if (
                not accept_autonomous_near_target
                or not isinstance(detected_target_value, dict)
            ):
                return None
            completion = autonomous_target_completion_status(
                detected_target_value,
                near_distance_m=float(
                    getattr(
                        self.args,
                        "panorama_target_near_distance_m",
                        4.0,
                    )
                ),
                min_confidence=float(
                    getattr(
                        self.args,
                        "panorama_target_min_confidence",
                        0.60,
                    )
                ),
            )
            if not completion["complete"]:
                return None
            label = str(completion["label"])
            if (
                autonomous_search_object
                and not semantic_target_matches_instruction(
                    label,
                    autonomous_search_object,
                )
            ):
                self.get_logger().warning(
                    "Ignoring near panorama target %s because the task "
                    "is searching for %s"
                    % (label, autonomous_search_object)
                )
                return None
            distance = float(completion["distance_m"])
            reason = (
                "已通过全景确认目标“%s”，距离约 %.2f 米，"
                "当前位置已处于安全观察范围"
                % (label, distance)
            )
            self.get_logger().info(
                "Autonomous mission completed from panorama target: "
                "%s distance=%.2fm confidence=%.2f source=%s"
                % (
                    label,
                    distance,
                    float(completion["confidence"]),
                    completion["distance_source"],
                )
            )
            try:
                decision_confidence = float(
                    current_decision.get("confidence", 0.0)
                )
            except (AttributeError, TypeError, ValueError):
                decision_confidence = 0.0
            return {
                "ok": True,
                "walkable": False,
                "action": "mission_complete",
                "mission_complete": True,
                "current_safe_observation": True,
                "navigation_instruction": navigation_instruction,
                "target_source": "near_target_already_observed",
                "detected_target": self.detected_target_payload(
                    detected_target_value
                ),
                "observation_goal": None,
                "target_distance_m": round(distance, 3),
                "distance_source": completion["distance_source"],
                "mission_completion_source": (
                    "panorama_target_observation"
                ),
                "goal_publishing": False,
                "approval_required": False,
                "confidence": max(
                    float(completion["confidence"]),
                    max(0.0, min(1.0, decision_confidence)),
                ),
                "reason": reason[:80],
                "elapsed_ms": round(float(elapsed_value_ms), 1),
            }

        started = time.monotonic()
        query_diagnostics = {}
        if cancelled():
            return cancelled_result()
        independent_target_confirmation = bool(
            getattr(
                self,
                "autonomous_target_confirmation_enabled",
                False,
            )
            and panorama_rule
            and panorama_snapshot is not None
            and autonomous_search_object
        )
        confirmed_detected_target = None
        if independent_target_confirmation:
            # The 3-image route decision is allowed to suggest where to go,
            # but its proposed object box is never trusted as semantic
            # evidence.  Check the native-resolution panorama first: if the
            # target is already visible, object observation planning can
            # replace the three-image route request and avoid a second model
            # call.  The service currently has only one inference slot, so
            # issuing both requests together would only queue in the server.
            self.clear_detected_target()
            detected_target = None
            if minimum_panorama_stamp_ns is not None:
                confirmation_gate = (
                    self.settled_panorama_status()
                )
                if not confirmation_gate.get("ready"):
                    raise ObservationUnavailableError(
                        "高分辨率目标复核前，停稳观测已失效：%s"
                        % confirmation_gate.get(
                            "reason",
                            "unknown",
                        )
                    )
            if cancelled():
                return cancelled_result()
            self.get_logger().info(
                "Running high-resolution panorama target check "
                "before route planning for: %s"
                % autonomous_search_object
            )
            try:
                (
                    confirmation,
                    confirmation_diagnostics,
                ) = (
                    self.request_autonomous_panorama_target_confirmation(
                        autonomous_search_object,
                        panorama_snapshot,
                    )
                )
            except Exception as exc:
                confirmation = None
                confirmation_diagnostics = {
                    "error": str(exc)[:200],
                }
                self.get_logger().warning(
                    "High-resolution panorama target confirmation "
                    "failed; continuing route planning without "
                    "accepting the unverified target: %s"
                    % exc
                )
            if cancelled():
                return cancelled_result()
            if isinstance(confirmation, dict):
                confirmed_target = (
                    self.update_detected_target_from_decision(
                        {
                            "detected_target": confirmation[
                                "detected_target"
                            ],
                            "confidence": confirmation.get(
                                "confidence",
                                0.0,
                            ),
                        },
                        panorama_snapshot,
                        accept_near_target=(
                            accept_autonomous_near_target
                        ),
                    )
                )
                if confirmed_target is not None:
                    confirmed_detected_target = (
                        confirmed_target
                    )
                    self.get_logger().info(
                        "High-resolution panorama target confirmation "
                        "found %s bbox=%s at %dx%d (confidence=%.2f)"
                        % (
                            confirmation.get(
                                "object_name",
                                autonomous_search_object,
                            ),
                            list(
                                confirmation.get(
                                    "detected_target",
                                    {},
                                ).get(
                                    "bbox_norm",
                                    [],
                                )
                                or []
                            ),
                            int(
                                confirmation_diagnostics.get(
                                    "image_width",
                                    0,
                                )
                            ),
                            int(
                                confirmation_diagnostics.get(
                                    "image_height",
                                    0,
                                )
                            ),
                            float(
                                confirmation.get(
                                    "confidence",
                                    0.0,
                                )
                            ),
                        )
                    )
            else:
                self.clear_detected_target()
                self.get_logger().info(
                    "High-resolution panorama target confirmation "
                    "did not find: %s (%s)"
                    % (
                        autonomous_search_object,
                        confirmation_diagnostics.get(
                            "error",
                            "not_found",
                        ),
                    )
                )
            elapsed_ms = (
                time.monotonic() - started
            ) * 1000.0
            if isinstance(confirmed_detected_target, dict):
                confirmation_decision = (
                    dict(confirmation)
                    if isinstance(confirmation, dict)
                    else {}
                )
                target_completion = visual_mission_completion(
                    confirmed_detected_target,
                    confirmation_decision,
                    elapsed_ms,
                )
                if target_completion is not None:
                    return target_completion
                target_world = list(
                    confirmed_detected_target.get(
                        "world_xyz"
                    )
                    or []
                )
                if len(target_world) >= 2:
                    self.get_logger().info(
                        "High-resolution target is outside the safe "
                        "observation range; skipping three-image "
                        "route planning and preparing a safe "
                        "observation waypoint"
                    )
                    return {
                        "ok": True,
                        "walkable": True,
                        "action": "none",
                        "goal_publishing": False,
                        "approval_required": False,
                        "agent_mode": True,
                        "route_source": (
                            "confirmed_object_observation"
                        ),
                        "target_source": (
                            "confirmed_object_observation"
                        ),
                        "navigation_instruction": (
                            navigation_instruction
                        ),
                        "target_xyz": [
                            round(float(value), 4)
                            for value in target_world[:3]
                        ],
                        "robot_origin": list(
                            confirmed_detected_target.get(
                                "robot_origin"
                            )
                            or []
                        ),
                        "detected_target": (
                            self.detected_target_payload(
                                confirmed_detected_target
                            )
                        ),
                        "observation_goal": None,
                        "target_distance_m": (
                            confirmed_detected_target.get(
                                "estimated_distance_m"
                            )
                        ),
                        "confidence": float(
                            confirmation.get(
                                "confidence",
                                confirmed_detected_target.get(
                                    "confidence",
                                    0.0,
                                ),
                            )
                        ),
                        "reason": str(
                            confirmation.get("reason", "")
                        )[:80],
                        "elapsed_ms": round(elapsed_ms, 1),
                    }
        decision = query_json(
            self.args,
            prompt,
            query_images,
            diagnostics=query_diagnostics,
            max_tokens=512,
        )
        if cancelled():
            return cancelled_result()
        if independent_target_confirmation:
            # Confirmation already found no target.  The primary route
            # decision may still select an exploration point, but its target
            # claim can never override the independent high-resolution check.
            detected_target = None
            decision = dict(decision)
            decision["mission_complete"] = False
            if (
                str(decision.get("action", "none"))
                .strip()
                .lower()
                in (
                    "stop",
                    "complete",
                    "arrived",
                    "mission_complete",
                )
            ):
                decision["action"] = "none"
        else:
            detected_target = (
                self.update_detected_target_from_decision(
                    decision,
                    panorama_snapshot if panorama_rule else None,
                    accept_near_target=(
                        accept_autonomous_near_target
                    ),
                )
            )
            if (
                isinstance(detected_target, dict)
                and autonomous_search_object
                and not semantic_target_matches_instruction(
                    detected_target.get("label", ""),
                    autonomous_search_object,
                )
            ):
                self.get_logger().warning(
                    "Ignoring panorama target %s because the task is "
                    "searching for %s"
                    % (
                        detected_target.get(
                            "label",
                            "object",
                        ),
                        autonomous_search_object,
                    )
                )
                self.clear_detected_target()
                detected_target = None
        elapsed_ms = (
            time.monotonic() - started
        ) * 1000.0
        self.publish_vlm_reasoning(
            query_diagnostics,
            decision,
            selection_mode=selection_mode,
            attempt=1,
            elapsed_ms=elapsed_ms,
        )
        target_completion = visual_mission_completion(
            detected_target,
            decision,
            elapsed_ms,
        )
        if (
            target_completion is not None
            and not independent_target_confirmation
        ):
            return target_completion
        decision = enforce_agent_rotation_limit(decision)
        candidate_selection = True
        agent_geometric_candidate = None
        agent_frontier_candidate = None
        agent_panorama_road_candidate = None
        agent_validated_candidate = None
        agent_selection_fallback = None
        if candidate_selection:
            exploration_distance_relaxed = False
            pre_action = str(decision.get("action", "none")).strip().lower()
            pre_walkable_value = decision.get("walkable", False)
            if isinstance(pre_walkable_value, str):
                pre_walkable = pre_walkable_value.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
            else:
                pre_walkable = bool(pre_walkable_value)
            retry_reason = None
            if pre_action in ("", "none") and pre_walkable:
                if selection_mode == "agent":
                    agent_validation = validate_agent_decision(
                        decision
                    )
                    route_source = agent_validation["route_source"]
                    candidate_id = agent_validation["candidate_id"]
                    if not agent_validation["error"]:
                        agent_validated_candidate = dict(
                            agent_validation["candidate"]
                        )
                    if (
                        route_source == "geometric"
                        and not agent_validation["error"]
                    ):
                        agent_geometric_candidate = dict(
                            agent_validation["candidate"]
                        )
                    if (
                        route_source == "frontier"
                        and not agent_validation["error"]
                    ):
                        agent_frontier_candidate = dict(
                            agent_validation["candidate"]
                        )
                    if (
                        route_source == "panorama_road"
                        and not agent_validation["error"]
                    ):
                        agent_panorama_road_candidate = dict(
                            agent_validation["candidate"]
                        )
                    retry_reason = (
                        agent_validation["error"] or None
                    )
                    if (
                        retry_reason is None
                        and (
                            agent_geometric_candidate is not None
                            or agent_frontier_candidate is not None
                            or agent_panorama_road_candidate is not None
                        )
                        and geometric_decision_indicates_exploration(
                            decision
                        )
                    ):
                        selected_range = geometric_candidate_range_m(
                            (
                                agent_panorama_road_candidate
                                if agent_panorama_road_candidate
                                is not None
                                else (
                                    agent_frontier_candidate
                                    if agent_frontier_candidate is not None
                                    else agent_geometric_candidate
                                )
                            ),
                            robot_pose,
                        )
                        if (
                            selected_range is not None
                            and selected_range
                            < EXPLORATION_PREFERRED_MIN_RANGE_M
                        ):
                            retry_reason = (
                                "当前全景未发现目标，探索点距离机械狗"
                                "只有 %.2f 米，小于 %.2f 米；请优先改选"
                                "更远的连通道路点，若确实没有更远安全点"
                                "才保留该点"
                                % (
                                    selected_range,
                                    EXPLORATION_PREFERRED_MIN_RANGE_M,
                                )
                            )
            if retry_reason is not None:
                self.publish_decision_event(
                    "selection_rejected",
                    message="选点未通过程序校验：%s" % retry_reason,
                    severity="warning",
                    accepted=False,
                    status="requesting_correction",
                    error_code="selection_validation_failed",
                    decision=decision,
                    details={
                        "retry_reason": retry_reason,
                        "robot_pose_xy_yaw": (
                            list(robot_pose)
                            if robot_pose is not None
                            else None
                        ),
                    },
                )
                self.get_logger().warning(
                    "Rejecting %s target: %s; requesting one correction"
                    % (selection_mode, retry_reason)
                )
                if selection_mode == "agent":
                    image_number = "IMAGE 3 全景绿色道路与 IMAGE 2 几何全局 BEV"
                    selection_clause = (
                        "当前固定使用几何地图选点，允许全景绿色道路映射点"
                        "或几何自由点。优先在全景绿色道路内部选择新点并返回 "
                        "route_source=panorama_road、panorama_x/y；若绿色"
                        "区域不可用，再返回几何图中浅灰连通道路内部的 "
                        "route_source=geometric、geometric_x/y。全景点必须"
                        "确实落在绿色层内部，几何点必须远离黑色障碍和道路"
                        "边缘；不得返回 P# 作为常规离散目标。"
                    )
                    correction_no_point_clause = (
                        "继续寻找能离开当前位置、通向未探索区域的绿色或"
                        "浅灰色连通路面点。即使全景暂时看不到目标，也不要"
                        "反复返回 rotate；只有几何地图确实没有可安全移动点"
                        "时，才返回必要的 backup。"
                    )
                correction_prompt = prompt + (
                    "\n上一次返回的选点无效：%s。请重新观察 "
                    "%s 的道路结构。%s不要照抄示例坐标或编号，也不要返回"
                    "世界坐标、道路边缘、障碍物或未知区域；只有 "
                    "panorama_road 才允许返回全景 panorama_x/y。"
                    "%s严格按原 JSON 格式输出。\n"
                    % (
                        retry_reason,
                        image_number,
                        selection_clause,
                        correction_no_point_clause,
                    )
                )
                retry_started = time.monotonic()
                retry_diagnostics = {}
                if cancelled():
                    return cancelled_result()
                decision = query_json(
                    self.args,
                    correction_prompt,
                    query_images,
                    diagnostics=retry_diagnostics,
                    max_tokens=512,
                )
                if cancelled():
                    return cancelled_result()
                detected_target = (
                    self.update_detected_target_from_decision(
                        decision,
                        panorama_snapshot
                        if panorama_rule
                        else None,
                        accept_near_target=(
                            accept_autonomous_near_target
                        ),
                    )
                )
                if (
                    isinstance(detected_target, dict)
                    and autonomous_search_object
                    and not semantic_target_matches_instruction(
                        detected_target.get("label", ""),
                        autonomous_search_object,
                    )
                ):
                    self.get_logger().warning(
                        "Ignoring corrected panorama target %s "
                        "because the task is searching for %s"
                        % (
                            detected_target.get(
                                "label",
                                "object",
                            ),
                            autonomous_search_object,
                        )
                    )
                    self.clear_detected_target()
                    detected_target = None
                retry_elapsed_ms = (
                    time.monotonic() - retry_started
                ) * 1000.0
                elapsed_ms += retry_elapsed_ms
                self.publish_vlm_reasoning(
                    retry_diagnostics,
                    decision,
                    selection_mode=selection_mode,
                    attempt=2,
                    elapsed_ms=retry_elapsed_ms,
                )
                target_completion = visual_mission_completion(
                    detected_target,
                    decision,
                    elapsed_ms,
                )
                if target_completion is not None:
                    return target_completion
                decision = enforce_agent_rotation_limit(decision)
                if selection_mode == "agent":
                    final_action = str(
                        decision.get("action", "none")
                    ).strip().lower()
                    final_walkable_value = decision.get(
                        "walkable", False
                    )
                    if isinstance(final_walkable_value, str):
                        final_walkable = (
                            final_walkable_value.strip().lower()
                            in ("1", "true", "yes")
                        )
                    else:
                        final_walkable = bool(final_walkable_value)
                    final_route_source, _ = (
                        parse_agent_candidate_choice(decision)
                    )
                    if final_action in ("", "none") and (
                        final_walkable
                        or final_route_source
                        in (
                            "geometric",
                            "panorama_road",
                            "frontier",
                        )
                    ):
                        final_validation = validate_agent_decision(
                            decision
                        )
                        agent_geometric_candidate = None
                        agent_frontier_candidate = None
                        agent_panorama_road_candidate = None
                        agent_validated_candidate = None
                        if final_validation["error"]:
                            validation_error = str(
                                final_validation["error"]
                            )
                            self.get_logger().warning(
                                "Agent selection remained invalid after "
                                "correction (%s); trying a validated "
                                "candidate for this cycle"
                                % validation_error
                            )
                            (
                                fallback_decision,
                                fallback_target,
                                fallback_elapsed_ms,
                            ) = request_agent_candidate_fallback(
                                validation_error
                            )
                            elapsed_ms += float(fallback_elapsed_ms)
                            target_completion = (
                                visual_mission_completion(
                                    fallback_target,
                                    fallback_decision,
                                    elapsed_ms,
                                )
                            )
                            if target_completion is not None:
                                return target_completion
                            fallback_action = False
                            candidate_resolved = False
                            if isinstance(fallback_decision, dict):
                                if fallback_decision.get(
                                    "task_cancelled"
                                ):
                                    return fallback_decision
                                detected_target = fallback_target
                                fallback_action_name = str(
                                    fallback_decision.get(
                                        "action", "none"
                                    )
                                ).strip().lower()
                                fallback_walkable_value = (
                                    fallback_decision.get(
                                        "walkable", False
                                    )
                                )
                                if isinstance(
                                    fallback_walkable_value, str
                                ):
                                    fallback_walkable = (
                                        fallback_walkable_value.strip()
                                        .lower()
                                        in ("1", "true", "yes")
                                    )
                                else:
                                    fallback_walkable = bool(
                                        fallback_walkable_value
                                    )
                                (
                                    fallback_route,
                                    _,
                                ) = parse_agent_candidate_choice(
                                    fallback_decision
                                )
                                if (
                                    fallback_action_name in ("", "none")
                                    and fallback_walkable
                                    and fallback_route
                                    in ("panorama", "frontier")
                                ):
                                    fallback_validation = (
                                        validate_agent_decision(
                                            fallback_decision,
                                            allow_candidate_fallback=True,
                                        )
                                    )
                                    if not fallback_validation["error"]:
                                        decision = fallback_decision
                                        final_validation = (
                                            fallback_validation
                                        )
                                        candidate_resolved = True
                                        resolution = "vlm_candidate"
                                elif (
                                    fallback_action_name
                                    in (
                                        "rotate",
                                        "turn",
                                        "look_around",
                                        "look-around",
                                        "backup",
                                        "reverse",
                                        "back",
                                    )
                                    or not fallback_walkable
                                ):
                                    decision = fallback_decision
                                    fallback_action = True
                                    resolution = "vlm_action"
                            if not candidate_resolved and not fallback_action:
                                (
                                    program_decision,
                                    program_validation,
                                ) = programmatic_candidate_fallback(
                                    validation_error
                                )
                                if program_decision is not None:
                                    decision = program_decision
                                    final_validation = program_validation
                                    candidate_resolved = True
                                    resolution = (
                                        "program_validated_candidate"
                                    )
                            if not candidate_resolved and not fallback_action:
                                return {
                                    "ok": True,
                                    "walkable": False,
                                    "action": "none",
                                    "agent_mode": True,
                                    "goal_publishing": False,
                                    "approval_required": False,
                                    "target_source": (
                                        "agent_fallback_unavailable"
                                    ),
                                    "selection_fallback": {
                                        "used": False,
                                        "trigger": validation_error,
                                        "reason": (
                                            "no_validated_candidate"
                                        ),
                                        "temporary": True,
                                    },
                                    "reason": (
                                        "选点连续无效，且当前没有通过"
                                        "安全校验的 F# 或 P# 候选"
                                    ),
                                    "elapsed_ms": round(elapsed_ms, 1),
                                }
                            if candidate_resolved:
                                agent_selection_fallback = {
                                    "used": True,
                                    "trigger": validation_error,
                                    "resolution": resolution,
                                    "route_source": (
                                        final_validation[
                                            "route_source"
                                        ]
                                    ),
                                    "candidate_id": (
                                        final_validation[
                                            "candidate_id"
                                        ]
                                    ),
                                    "temporary": True,
                                }
                                self.get_logger().info(
                                    "Using %s %s candidate #%s as a "
                                    "one-cycle fallback; next cycle returns "
                                    "to geometric map selection"
                                    % (
                                        resolution,
                                        agent_selection_fallback[
                                            "route_source"
                                        ],
                                        agent_selection_fallback[
                                            "candidate_id"
                                        ],
                                    )
                                )
                            else:
                                agent_selection_fallback = {
                                    "used": True,
                                    "trigger": validation_error,
                                    "resolution": resolution,
                                    "temporary": True,
                                }
                        if (
                            not final_validation["error"]
                            and final_validation["candidate"]
                            is not None
                        ):
                            agent_validated_candidate = dict(
                                final_validation["candidate"]
                            )
                        if (
                            not final_validation["error"]
                            and final_validation["route_source"]
                            == "geometric"
                        ):
                            agent_geometric_candidate = dict(
                                final_validation["candidate"]
                            )
                        if (
                            not final_validation["error"]
                            and final_validation["route_source"]
                            == "frontier"
                        ):
                            agent_frontier_candidate = dict(
                                final_validation["candidate"]
                            )
                        if (
                            not final_validation["error"]
                            and final_validation["route_source"]
                            == "panorama_road"
                        ):
                            agent_panorama_road_candidate = dict(
                                final_validation["candidate"]
                            )
        if selection_mode == "agent":
            selected_range = geometric_candidate_range_m(
                (
                    agent_panorama_road_candidate
                    if agent_panorama_road_candidate is not None
                    else (
                        agent_frontier_candidate
                        if agent_frontier_candidate is not None
                        else agent_geometric_candidate
                    )
                ),
                robot_pose,
            )
            exploration_distance_relaxed = bool(
                geometric_decision_indicates_exploration(decision)
                and selected_range is not None
                and selected_range
                < EXPLORATION_PREFERRED_MIN_RANGE_M
            )
            if exploration_distance_relaxed:
                self.get_logger().info(
                    "Accepting nearby exploration point %.2fm after "
                    "one VLM retry; the point remains road-valid and "
                    "globally reachable"
                    % selected_range
                )
        action = str(decision.get("action", "none")).strip().lower()
        mission_complete_value = decision.get(
            "mission_complete", False
        )
        if isinstance(mission_complete_value, str):
            mission_complete = (
                mission_complete_value.strip().lower()
                in ("1", "true", "yes")
            )
        else:
            mission_complete = bool(mission_complete_value)
        if action in ("stop", "complete", "arrived", "mission_complete"):
            mission_complete = True
        completion_source = (
            "vlm_decision" if mission_complete else ""
        )
        completion_reason = str(
            decision.get("reason", "已到达指令目标")
        )[:80]
        if (
            navigation_instruction
            and not subtask_active
            and return_origin_status["applicable"]
            and return_origin_status["within_tolerance"]
        ):
            mission_complete = True
            completion_source = "return_to_origin_tolerance"
            completion_reason = (
                "已进入出发区域附近：距参考起点 %.2f 米，"
                "在 %.2f 米容差内且已停稳"
                % (
                    float(return_origin_status["distance_m"]),
                    float(
                        return_origin_status["accept_radius_m"]
                    ),
                )
            )
        if (
            mission_complete
            and navigation_instruction
            and not subtask_active
        ):
            return {
                "ok": True,
                "walkable": False,
                "action": "mission_complete",
                "mission_complete": True,
                "navigation_instruction": navigation_instruction,
                "goal_publishing": False,
                "confidence": max(
                    0.0,
                    min(1.0, float(decision.get("confidence", 0.0))),
                ),
                "reason": completion_reason,
                "mission_completion_source": completion_source,
                "return_to_origin": dict(return_origin_status),
                "elapsed_ms": round(elapsed_ms, 1),
            }
        walkable_value = decision.get("walkable", False)
        if isinstance(walkable_value, str):
            walkable = walkable_value.strip().lower() in (
                "1",
                "true",
                "yes",
            )
        else:
            walkable = bool(walkable_value)
        if action in ("turn", "look_around", "look-around"):
            action = "rotate"
        backup_value = decision.get("backup_required", False)
        if isinstance(backup_value, str):
            backup_required = backup_value.strip().lower() in (
                "1",
                "true",
                "yes",
            )
        else:
            backup_required = bool(backup_value)
        if action in ("backup", "reverse", "back") or backup_required:
            with self.lock:
                self.hsgm_display_target = None
                self.selected_panorama_target = None
            requested = decision.get(
                "backup_distance_m",
                decision.get("distance_m", self.args.backup_distance),
            )
            try:
                requested = float(requested)
            except (TypeError, ValueError):
                requested = self.args.backup_distance
            if not math.isfinite(requested):
                requested = self.args.backup_distance
            requested = max(
                self.args.backup_min_distance,
                min(self.args.backup_distance, requested),
            )
            return {
                "ok": True,
                "walkable": False,
                "action": "backup",
                "backup_required": True,
                "backup_requested_by_vlm": True,
                "backup_requested_m": round(requested, 3),
                "backup_distance_m": round(requested, 3),
                "goal_publishing": False,
                "confidence": max(
                    0.0,
                    min(1.0, float(decision.get("confidence", 0.0))),
                ),
                "reason": str(decision.get("reason", ""))[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }
        if action == "rotate" or not walkable:
            with self.lock:
                self.hsgm_display_target = None
                self.selected_panorama_target = None
            angle = decision.get(
                "rotate_deg",
                decision.get("rotation_deg", 30.0),
            )
            try:
                angle = float(angle)
            except (TypeError, ValueError):
                angle = 30.0
            if not math.isfinite(angle) or abs(angle) < 1e-6:
                angle = 30.0
            direction = str(
                decision.get("direction", "")
            ).strip().lower()
            if direction in ("left", "ccw", "counterclockwise"):
                angle = abs(angle)
            elif direction in ("right", "cw", "clockwise"):
                angle = -abs(angle)
            angle = max(
                -self.args.max_rotate_deg,
                min(self.args.max_rotate_deg, angle),
            )
            if abs(angle) < self.args.min_rotate_deg:
                angle = math.copysign(self.args.min_rotate_deg, angle)
            return {
                "ok": True,
                "walkable": False,
                "action": "rotate",
                "rotate_deg": round(angle, 2),
                "rotation_started": False,
                "goal_publishing": False,
                "reason": str(decision.get("reason", ""))[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }

        agent_route_source = ""
        if selection_mode == "agent":
            agent_route_source, agent_candidate_id = (
                parse_agent_candidate_choice(decision)
            )
            if agent_route_source in ("geometric", "frontier"):
                if agent_route_source == "frontier":
                    selected_route_candidate = (
                        agent_frontier_candidate
                    )
                else:
                    selected_route_candidate = (
                        agent_geometric_candidate
                    )
                if selected_route_candidate is None:
                    raise RuntimeError(
                        "Agent selected route_source=%s without a "
                        "validated road point"
                        % agent_route_source
                    )
                selected_candidate = dict(
                    selected_route_candidate
                )
                target = np.array(
                    [
                        float(selected_candidate["world_x"]),
                        float(selected_candidate["world_y"]),
                        float(
                            selected_candidate.get(
                                "world_z", 0.0
                            )
                        ),
                    ],
                    dtype=np.float64,
                )
                try:
                    normal, offset, _ = self.ground_plane()
                    if abs(float(normal[2])) > 1e-4:
                        target[2] = -(
                            offset
                            + normal[0] * target[0]
                            + normal[1] * target[1]
                        ) / normal[2]
                except Exception:
                    pass
                if latest_odom is not None:
                    position = latest_odom.pose.pose.position
                    robot_origin = np.array(
                        [
                            float(position.x),
                            float(position.y),
                            float(position.z),
                        ],
                        dtype=np.float64,
                    )
                else:
                    robot_origin = np.array(
                        [
                            float(
                                agent_global_observations[
                                    "geometric_meta"
                                ].get("robot_x", 0.0)
                            ),
                            float(
                                agent_global_observations[
                                    "geometric_meta"
                                ].get("robot_y", 0.0)
                            ),
                            float(
                                agent_global_observations[
                                    "geometric_meta"
                                ].get("robot_z", 0.0)
                            ),
                        ],
                        dtype=np.float64,
                    )
                target_distance = math.hypot(
                    float(target[0] - robot_origin[0]),
                    float(target[1] - robot_origin[1]),
                )
                with self.lock:
                    self.hsgm_display_target = (
                        float(target[0]),
                        float(target[1]),
                    )
                    self.selected_panorama_target = None
                self.get_logger().info(
                    "Navigation agent selected route_source=%s "
                    "point=(%.3f, %.3f), world=[%.3f, %.3f], "
                    "clearance=%.2f m"
                    % (
                        agent_route_source,
                        selected_candidate["bev_x"],
                        selected_candidate["bev_y"],
                        target[0],
                        target[1],
                        selected_candidate.get("clearance_m", 0.0),
                    )
                )
                if selected_candidate.get("global_route_fallback"):
                    self.get_logger().warning(
                        "Global BEV A* had no route for the selected "
                        "geometric point (%s); keeping it for SCAN "
                        "local collision planning"
                        % selected_candidate.get(
                            "global_route_failure",
                            "unknown",
                        )
                    )
                return {
                    "ok": True,
                    "walkable": True,
                    "action": "none",
                    "goal_publishing": False,
                    "bev_pixel": [
                        int(selected_candidate["canvas_u"]),
                        int(selected_candidate["canvas_v"]),
                    ],
                    "bev_pixel_normalized": [
                        round(
                            float(selected_candidate["bev_x"]),
                            5,
                        ),
                        round(
                            float(selected_candidate["bev_y"]),
                            5,
                        ),
                    ],
                    "geometric_x": round(
                        float(selected_candidate["bev_x"]),
                        6,
                    ),
                    "geometric_y": round(
                        float(selected_candidate["bev_y"]),
                        6,
                    ),
                    "geometric_clicked": True,
                    "candidate_id": (
                        int(selected_candidate["id"])
                        if agent_route_source == "frontier"
                        and selected_candidate.get("id") is not None
                        else None
                    ),
                    "frontier": (
                        agent_route_source == "frontier"
                    ),
                    "agent_mode": True,
                    "selection_fallback": dict(
                        agent_selection_fallback or {}
                    ),
                    "rotation_limit_fallback": bool(
                        decision.get("rotation_limit_fallback")
                    ),
                    "route_source": agent_route_source,
                    "selected_map_source": "geometric_global_bev",
                    "coordinate_space": (
                        "geometric_global_bev_frontier"
                        if agent_route_source == "frontier"
                        else "geometric_global_bev_click"
                    ),
                    "target_xyz": [
                        round(float(value), 4) for value in target
                    ],
                    "robot_origin": [
                        round(float(value), 4)
                        for value in robot_origin
                    ],
                    "range_origin": self.args.distance_frame,
                    "target_source": (
                        "geometric_frontier"
                        if agent_route_source == "frontier"
                        else "geometric_global_click"
                    ),
                    "target_distance_m": round(
                        target_distance, 3
                    ),
                    "detected_target": self.detected_target_payload(
                        detected_target
                    ),
                    "observation_goal": None,
                    "observation_diagnostics": {},
                    "exploration_distance_relaxed": bool(
                        exploration_distance_relaxed
                    ),
                    "preferred_exploration_min_range_m": float(
                        EXPLORATION_PREFERRED_MIN_RANGE_M
                    ),
                    "target_slant_range_m": round(
                        target_distance, 3
                    ),
                    "bev_forward_m": selected_candidate.get(
                        "forward_m"
                    ),
                    "bev_left_m": selected_candidate.get("left_m"),
                    "geometric_clearance_m": (
                        selected_candidate.get("clearance_m")
                    ),
                    "global_plan": candidate_global_plan_payload(
                        selected_candidate
                    ),
                    "tf_latest": False,
                    "confidence": max(
                        0.0,
                        min(
                            1.0,
                            float(
                                decision.get("confidence", 0.0)
                            ),
                        ),
                    ),
                    "reason": str(
                        decision.get("reason", "")
                    )[:80],
                    "elapsed_ms": round(elapsed_ms, 1),
                }
            if agent_route_source not in ("panorama", "panorama_road"):
                raise RuntimeError(
                    "Agent returned invalid route_source; autonomous "
                    "selection supports geometric, frontier, panorama_road and "
                    "panorama"
                )

        if agent_route_source in ("panorama", "panorama_road"):
            panorama_road_selection = (
                agent_route_source == "panorama_road"
            )
            if panorama_road_selection:
                if agent_panorama_road_candidate is None:
                    raise RuntimeError(
                        "Agent selected a panorama road point without a "
                        "validated ground projection"
                    )
                selected_candidate = dict(
                    agent_panorama_road_candidate
                )
                active_candidates = [selected_candidate]
                candidate_id = None
                vlm_candidate_id = None
                observation_candidate = None
                observation_debug = {
                    "available": False,
                    "reason": "panorama_road_projection",
                }
                observation_goal = None
            else:
                active_candidates = panorama_candidates
                candidate_id = agent_candidate_id
                if candidate_id is None:
                    raise RuntimeError(
                        "Autonomous panorama selection requires candidate_id"
                    )
                try:
                    candidate_id = int(candidate_id)
                except (TypeError, ValueError):
                    candidate_id = -1
                selected_candidate = next(
                    (
                        item
                        for item in active_candidates
                        if int(item["id"]) == candidate_id
                    ),
                    None,
                )
                if selected_candidate is None:
                    raise RuntimeError(
                        "VLM selected nonexistent panorama candidate_id=%s"
                        % candidate_id
                    )
                if (
                    agent_validated_candidate is not None
                    and agent_validated_candidate.get("id") is not None
                    and int(agent_validated_candidate["id"])
                    == int(candidate_id)
                ):
                    selected_candidate = dict(
                        agent_validated_candidate
                    )
                vlm_candidate_id = candidate_id
                observation_candidate, observation_debug = (
                    self.select_target_observation_candidate(
                        active_candidates,
                        detected_target,
                        robot_pose,
                    )
                )
                if (
                    isinstance(detected_target, dict)
                    and detected_target.get("world_xyz") is not None
                    and observation_candidate is None
                ):
                    return self.observation_unavailable_result(
                        detected_target,
                        observation_debug,
                        elapsed_ms,
                        vlm_candidate_id,
                    )
                if observation_candidate is not None:
                    selected_candidate = observation_candidate
                    candidate_id = int(selected_candidate["id"])
                observation_goal = self.observation_goal_payload(
                    selected_candidate,
                    observation_debug,
                    detected_target or {},
                    vlm_candidate_id,
                )
            panorama_time = selected_candidate.get(
                "panorama_frame_stamp_ns"
            )
            target, debug = self.panorama_target_to_world(
                float(selected_candidate["forward_m"]),
                float(selected_candidate["left_m"]),
                panorama_time,
            )
            if (
                selected_candidate.get("world_x") is not None
                and selected_candidate.get("world_y") is not None
            ):
                target[0] = float(selected_candidate["world_x"])
                target[1] = float(selected_candidate["world_y"])
                debug["target_distance_m"] = math.hypot(
                    target[0] - float(debug["robot_origin"][0]),
                    target[1] - float(debug["robot_origin"][1]),
                )
            global_plan_payload = None
            if selected_candidate.get("global_plan_waypoints"):
                planned_candidate = dict(selected_candidate)
                plan_error = ""
            else:
                planned_candidate, plan_error = (
                    plan_agent_candidate_global_route(
                        {
                            "world_x": float(target[0]),
                            "world_y": float(target[1]),
                        },
                        agent_global_observations.get(
                            "geometric_masks"
                        ),
                        agent_global_observations.get(
                            "geometric_meta"
                        ),
                        robot_radius_m=getattr(
                            self.args,
                            "global_plan_robot_radius_m",
                            0.12,
                        ),
                        allow_fallback=True,
                    )
                )
                if plan_error:
                    raise RuntimeError(
                        "Agent panorama point validation failed: %s"
                        % plan_error
                    )
            global_plan_payload = candidate_global_plan_payload(
                planned_candidate
            )
            if selected_candidate.get("global_route_fallback"):
                self.get_logger().warning(
                    "Global BEV A* had no route for panorama point %s "
                    "(%s); using SCAN local planning"
                    % (
                        (
                            "ROAD"
                            if panorama_road_selection
                            else candidate_id
                        ),
                        selected_candidate.get(
                            "global_route_failure",
                            "unknown",
                        ),
                    )
                )
            target_slant_range = float(
                np.linalg.norm(target - np.asarray(debug["robot_origin"]))
            )
            panorama_pixel = selected_candidate["panorama_pixel"]
            panorama_normalized = [
                round(float(selected_candidate["panorama_x"]), 5),
                round(float(selected_candidate["panorama_y"]), 5),
            ]
            target_xyz = [
                round(float(value), 4) for value in target
            ]
            target_source = (
                "panorama_road_geometric_mapping"
                if panorama_road_selection
                else (
                    "safe_observation_waypoint"
                    if observation_goal is not None
                    else "agent_panorama_waypoint"
                )
            )
            selected_state = {
                "candidate_id": (
                    "ROAD" if panorama_road_selection else candidate_id
                ),
                "forward_m": float(selected_candidate["forward_m"]),
                "left_m": float(selected_candidate["left_m"]),
                "panorama_x": panorama_normalized[0],
                "panorama_y": panorama_normalized[1],
                "panorama_pixel": [
                    int(panorama_pixel[0]),
                    int(panorama_pixel[1]),
                ],
                "panorama_frame_stamp_ns": panorama_time,
                "fusion_source_stamps_ns": dict(
                    selected_candidate.get(
                        "fusion_source_stamps_ns",
                    )
                    or {}
                ),
                "fused_bev_pixel": list(
                    selected_candidate.get("fused_bev_pixel")
                    or []
                ),
                "target_xyz": list(target_xyz),
                "target_source": target_source,
            }
            with self.lock:
                self.hsgm_display_target = (
                    float(target[0]),
                    float(target[1]),
                )
                self.selected_panorama_target = dict(selected_state)
            wake_event = getattr(
                self,
                "panorama_overlay_wake_event",
                None,
            )
            if wake_event is not None:
                wake_event.set()
            if observation_goal is not None:
                self.get_logger().info(
                    "Target %s at %s: planner destination corrected from "
                    "VLM candidate #%s to safe observation candidate #%s "
                    "(target distance %.2fm, standoff %.2fm)"
                    % (
                        observation_goal["target_label"],
                        observation_goal["target_world_xyz"][:2],
                        observation_goal[
                            "vlm_selected_candidate_id"
                        ],
                        observation_goal["candidate_id"],
                        observation_goal[
                            "selected_target_distance_m"
                        ],
                        observation_goal["standoff_m"],
                    )
                )
            self.get_logger().info(
                "Navigation agent selected route_source=%s "
                "candidate_id=%s"
                % (
                    agent_route_source,
                    (
                        "ROAD"
                        if panorama_road_selection
                        else candidate_id
                    ),
                )
            )
            return {
                "ok": True,
                "walkable": True,
                "action": "none",
                "goal_publishing": False,
                "panorama_pixel": [
                    int(panorama_pixel[0]),
                    int(panorama_pixel[1]),
                ],
                "panorama_pixel_normalized": panorama_normalized,
                "candidate_id": candidate_id,
                "coordinate_space": (
                    "panorama_road_to_global_bev"
                    if panorama_road_selection
                    else "agent_panorama_selection"
                ),
                "agent_mode": True,
                "selection_fallback": dict(
                    agent_selection_fallback or {}
                ),
                "rotation_limit_fallback": bool(
                    decision.get("rotation_limit_fallback")
                ),
                "route_source": agent_route_source,
                "selected_map_source": (
                    "panorama_road_projection"
                    if panorama_road_selection
                    else "panorama"
                ),
                "fused_bev_selected": False,
                "fused_bev_pixel": list(
                    selected_candidate.get("fused_bev_pixel")
                    or []
                ),
                "fused_bev_pixel_normalized": [
                    selected_candidate.get("fused_bev_x"),
                    selected_candidate.get("fused_bev_y"),
                ],
                "panorama_frame_stamp_ns": panorama_time,
                "panorama_geometric_mapping": dict(
                    selected_candidate.get(
                        "panorama_geometric_mapping"
                    )
                    or {}
                ),
                "fusion_source_stamps_ns": dict(
                    selected_candidate.get(
                        "fusion_source_stamps_ns",
                    )
                    or {}
                ),
                "target_xyz": list(target_xyz),
                "robot_origin": debug["robot_origin"],
                "range_origin": self.args.distance_frame,
                "target_source": target_source,
                "global_plan": global_plan_payload,
                "detected_target": self.detected_target_payload(
                    detected_target
                ),
                "observation_goal": observation_goal,
                "target_distance_m": debug["target_distance_m"],
                "target_slant_range_m": round(
                    target_slant_range,
                    3,
                ),
                "panorama_forward_m": selected_candidate[
                    "forward_m"
                ],
                "panorama_left_m": selected_candidate["left_m"],
                "panorama_bearing_deg": selected_candidate[
                    "bearing_deg"
                ],
                "panorama_radius_m": selected_candidate["radius_m"],
                "panorama_visual_margin_m": selected_candidate.get(
                    "visual_margin_m",
                    0.0,
                ),
                "panorama_visual_ground_support": selected_candidate.get(
                    "visual_ground_support",
                    selected_candidate.get(
                        "panorama_visual_support",
                        0.0,
                    ),
                ),
                "tf_latest": debug["tf_latest"],
                "confidence": max(
                    0.0,
                    min(
                        1.0,
                        float(decision.get("confidence", 0.0)),
                    ),
                ),
                "reason": str(
                    decision.get("reason", "")
                )[:80],
                "elapsed_ms": round(elapsed_ms, 1),
            }

        raise RuntimeError(
            "Autonomous navigation received unsupported route_source=%s"
            % agent_route_source
        )

    def lookup_transform(self, source_frame, stamp):
        tf_latest = False
        try:
            transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                source_frame,
                stamp,
                timeout=Duration(seconds=0.3),
            )
        except TransformException:
            transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                source_frame,
                Time(),
                timeout=Duration(seconds=0.5),
            )
            tf_latest = True
        return transform, tf_latest

    def panorama_target_to_world(
        self,
        forward_m,
        left_m,
        panorama_header,
        max_distance_m=None,
    ):
        """Lift an RGB-derived panoramic ground point into the world frame."""
        forward = float(forward_m)
        left = float(left_m)
        if not (
            math.isfinite(forward)
            and math.isfinite(left)
        ):
            raise RuntimeError(
                "panorama candidate has invalid local coordinates"
            )
        if panorama_header is None:
            query_time = Time()
        elif hasattr(panorama_header, "stamp"):
            query_time = Time.from_msg(panorama_header.stamp)
        else:
            query_time = Time(
                nanoseconds=int(panorama_header)
            )
        transform, tf_latest = self.lookup_transform(
            self.args.distance_frame,
            query_time,
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        world_target = (
            origin
            + rotation
            @ np.array([forward, left, 0.0], dtype=np.float64)
        )
        ground_source = "ground_plane"
        try:
            normal, offset, _ = self.ground_plane()
            if abs(float(normal[2])) > 1e-4:
                world_target[2] = -(
                    offset
                    + normal[0] * world_target[0]
                    + normal[1] * world_target[1]
                ) / normal[2]
            else:
                world_target[2] = origin[2]
                ground_source = "robot_origin"
        except Exception:
            world_target[2] = origin[2]
            ground_source = "robot_origin"

        horizontal_range = math.hypot(forward, left)
        if horizontal_range < max(
            self.args.min_target_range,
            0.2,
        ):
            raise RuntimeError(
                "selected panorama point is too close: %.3f m"
                % horizontal_range
            )
        maximum_distance = (
            float(self.args.max_target_distance)
            if max_distance_m is None
            else float(max_distance_m)
        )
        if horizontal_range > maximum_distance:
            raise RuntimeError(
                "selected panorama point is too far: %.3f m > %.3f m"
                % (horizontal_range, maximum_distance)
            )
        return world_target, {
            "panorama_forward_m": round(forward, 3),
            "panorama_left_m": round(left, 3),
            "tf_latest": tf_latest,
            "ground_source": ground_source,
            "robot_origin": [
                round(float(value), 4) for value in origin
            ],
            "target_distance_m": round(horizontal_range, 3),
        }

    def lidar_target_for_ray(
        self,
        origin,
        ray_world,
        ground_normal,
        ground_offset,
        ground_intersection,
        camera_frame,
        query_time,
        camera_info,
        selected_pixel,
    ):
        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            raise RuntimeError("no LiDAR cloud available for target selection")

        points = np.asarray(
            list(
                point_cloud2.read_points(
                    cloud,
                    field_names=("x", "y", "z"),
                    skip_nans=True,
                )
            ),
            dtype=np.float64,
        )
        if points.ndim != 2 or points.shape[0] < 50:
            raise RuntimeError("LiDAR cloud is too sparse for target selection")

        transform, tf_latest = self.lookup_transform(
            cloud_header.frame_id, Time.from_msg(cloud_header.stamp)
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        cloud_origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        points_world = points @ rotation.T + cloud_origin
        floor_error = np.abs(
            points_world @ ground_normal + ground_offset
        )
        floor_indices = np.flatnonzero(floor_error <= 0.15)

        try:
            world_to_camera = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                query_time,
                timeout=Duration(seconds=0.3),
            )
            world_to_camera_latest = False
        except TransformException:
            world_to_camera = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                Time(),
                timeout=Duration(seconds=0.5),
            )
            world_to_camera_latest = True
        camera_rotation = quaternion_matrix(
            world_to_camera.transform.rotation
        )
        camera_translation = np.array(
            [
                world_to_camera.transform.translation.x,
                world_to_camera.transform.translation.y,
                world_to_camera.transform.translation.z,
            ],
            dtype=np.float64,
        )
        points_camera = (
            points_world @ camera_rotation.T + camera_translation
        )
        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        pixel_error = np.full(len(points_world), np.inf, dtype=np.float64)
        forward = points_camera[:, 2] > 0.05
        if np.any(forward):
            projected, _ = cv2.fisheye.projectPoints(
                points_camera[forward].reshape(-1, 1, 3),
                np.zeros((3, 1), dtype=np.float64),
                np.zeros((3, 1), dtype=np.float64),
                camera_matrix,
                distortion,
            )
            projected = projected.reshape(-1, 2)
            finite = np.all(np.isfinite(projected), axis=1)
            finite_indices = np.flatnonzero(forward)[finite]
            pixel_error[finite_indices] = np.linalg.norm(
                projected[finite] - selected_pixel[np.newaxis, :],
                axis=1,
            )

        support_distance = None
        matched_floor_indices = floor_indices[
            pixel_error[floor_indices] <= 20.0
        ]
        if matched_floor_indices.size:
            support_distance = float(
                np.min(
                    np.linalg.norm(
                        points_world[matched_floor_indices]
                        - ground_intersection,
                        axis=1,
                    )
                )
            )
        ground_horizontal_range = math.hypot(
            float(ground_intersection[0] - origin[0]),
            float(ground_intersection[1] - origin[1]),
        )
        support_limit = max(0.35, 0.20 * ground_horizontal_range)
        supported = (
            support_distance is not None and support_distance <= support_limit
        )
        debug = {
            "source": (
                "camera_ground_intersection"
                if supported
                else "camera_ground_intersection_sparse_lidar"
            ),
            "ground_support_distance_m": (
                None
                if support_distance is None
                else round(support_distance, 3)
            ),
            "ground_support_limit_m": round(support_limit, 3),
            "ground_support_available": supported,
            "support_points": int(matched_floor_indices.size),
            "support_pixel_error_px": (
                None
                if not matched_floor_indices.size
                else round(
                    float(np.min(pixel_error[matched_floor_indices])), 3
                )
            ),
            "cloud_points": int(len(points)),
            "cloud_age_s": round(
                max(
                    0.0,
                    self.get_clock().now().nanoseconds * 1e-9
                    - Time.from_msg(cloud_header.stamp).nanoseconds * 1e-9,
                ),
                3,
            ),
            "tf_latest": tf_latest,
            "camera_tf_latest": world_to_camera_latest,
        }
        return ground_intersection, debug

    def reproject_locked_result(self, result, header, camera_info):
        target_world = np.asarray(result["target_xyz"], dtype=np.float64)
        camera_frame = header.frame_id or camera_info.header.frame_id
        query_time = Time.from_msg(header.stamp)
        tf_latest = False
        try:
            transform = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                query_time,
                timeout=Duration(seconds=0.05),
            )
        except TransformException:
            transform = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            tf_latest = True

        rotation = quaternion_matrix(transform.transform.rotation)
        translation = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_camera = rotation @ target_world + translation
        try:
            robot_transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                self.args.distance_frame,
                query_time,
                timeout=Duration(seconds=0.05),
            )
            robot_tf_latest = False
        except TransformException:
            robot_transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                self.args.distance_frame,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            robot_tf_latest = True
        robot_origin = np.array(
            [
                robot_transform.transform.translation.x,
                robot_transform.transform.translation.y,
                robot_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_from_robot = target_world - robot_origin
        target_from_camera = target_camera
        projected = dict(result)
        projected["reprojected"] = True
        projected["reprojection_tf_latest"] = tf_latest
        projected["robot_origin"] = [
            round(float(value), 4) for value in robot_origin
        ]
        projected["range_origin"] = self.args.distance_frame
        projected["target_distance_m"] = round(
            float(np.linalg.norm(target_from_robot[:2])), 3
        )
        projected["target_slant_range_m"] = round(
            float(np.linalg.norm(target_from_robot)), 3
        )
        projected["camera_target_distance_m"] = round(
            float(np.linalg.norm(target_from_camera[:2])), 3
        )
        projected["camera_target_slant_range_m"] = round(
            float(np.linalg.norm(target_from_camera)), 3
        )
        projected["distance_tf_latest"] = robot_tf_latest
        projected["visible"] = False
        if target_camera[2] <= 0.05:
            projected["pixel"] = None
            return projected

        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        image_point, _ = cv2.fisheye.projectPoints(
            target_camera.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            camera_matrix,
            distortion,
        )
        u, v = image_point.reshape(2)
        if not np.isfinite(u) or not np.isfinite(v):
            projected["pixel"] = None
            return projected
        u_int = int(round(float(u)))
        v_int = int(round(float(v)))
        projected["pixel"] = [u_int, v_int]
        projected["visible"] = (
            0 <= u_int < camera_info.width
            and 0 <= v_int < camera_info.height
        )
        return projected

    def ground_plane(self):
        if self.args.ground_z is not None:
            return (
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                -float(self.args.ground_z),
                {
                    "source": "argument",
                    "z": round(float(self.args.ground_z), 4),
                    "normal": [0.0, 0.0, 1.0],
                },
            )

        with self.lock:
            cloud = self.latest_cloud
            cloud_header = self.latest_cloud_header
        if cloud is None or cloud_header is None:
            raise RuntimeError("no LiDAR cloud available for ground estimation")
        try:
            points = np.asarray(
                list(
                    point_cloud2.read_points(
                        cloud,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            raise RuntimeError("cannot read LiDAR cloud: %s" % exc)
        if points.ndim != 2 or points.shape[0] < 50:
            raise RuntimeError("LiDAR cloud is too sparse for ground estimation")

        transform, tf_latest = self.lookup_transform(
            cloud_header.frame_id, Time.from_msg(cloud_header.stamp)
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        origin = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        points_world = points @ rotation.T + origin
        radius = np.hypot(
            points_world[:, 0] - origin[0],
            points_world[:, 1] - origin[1],
        )
        ground_candidates = points_world[
            (radius > 0.45)
            & (radius < 6.0)
            & (points_world[:, 2] < origin[2] - 0.15)
        ]
        if len(ground_candidates) < 30:
            raise RuntimeError("not enough nearby points to estimate the ground")

        z_values = ground_candidates[:, 2]
        lower = min(float(np.percentile(z_values, 1)) - 0.04, origin[2] - 1.2)
        upper = float(origin[2] - 0.15)
        bins = np.arange(lower, upper + 0.0201, 0.02)
        counts, edges = np.histogram(z_values, bins=bins)
        if len(counts) < 9:
            raise RuntimeError("LiDAR ground histogram is too short")
        smoothed = np.convolve(counts, np.ones(5, dtype=np.int64), mode="same")
        minimum = max(25, int(0.40 * float(np.max(smoothed))))
        peak_indices = [
            index
            for index in range(2, len(smoothed) - 2)
            if smoothed[index] >= minimum
            and smoothed[index] >= smoothed[index - 2]
            and smoothed[index] >= smoothed[index + 2]
        ]
        if not peak_indices:
            raise RuntimeError("LiDAR ground histogram has no stable peak")
        groups = [[peak_indices[0]]]
        for index in peak_indices[1:]:
            if float(edges[index] - edges[groups[-1][-1]]) <= 0.10:
                groups[-1].append(index)
            else:
                groups.append([index])
        floor_group = min(
            groups, key=lambda group: float(np.mean([edges[index] for index in group]))
        )
        group_peak = max(floor_group, key=lambda index: int(smoothed[index]))
        run_low = float(edges[group_peak]) - 0.045
        run_high = float(edges[group_peak]) + 0.045
        inliers = ground_candidates[
            (ground_candidates[:, 2] >= run_low)
            & (ground_candidates[:, 2] <= run_high)
        ]
        required_inliers = max(12, int(0.015 * len(points)))
        if len(inliers) < required_inliers:
            run_low = float(edges[group_peak]) - 0.08
            run_high = float(edges[group_peak]) + 0.08
            inliers = ground_candidates[
                (ground_candidates[:, 2] >= run_low)
                & (ground_candidates[:, 2] <= run_high)
            ]
        if len(inliers) < required_inliers:
            raise RuntimeError("LiDAR ground fit has too few inliers")

        design = np.column_stack(
            (inliers[:, 0], inliers[:, 1], np.ones(len(inliers)))
        )
        slope_x, slope_y, intercept = np.linalg.lstsq(
            design, inliers[:, 2], rcond=None
        )[0]
        normal_raw = np.array(
            [-slope_x, -slope_y, 1.0], dtype=np.float64
        )
        normal_norm = float(np.linalg.norm(normal_raw))
        normal = normal_raw / normal_norm
        offset = -float(intercept) / normal_norm
        ground_z = float(
            np.median(
                slope_x * inliers[:, 0]
                + slope_y * inliers[:, 1]
                + intercept
            )
        )
        if abs(float(normal[2])) < 0.98:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            ground_z = float(np.median(inliers[:, 2]))
            offset = -ground_z
        return (
            normal,
            offset,
            {
                "source": "lidar",
                "z": round(ground_z, 4),
                "normal": [round(float(value), 5) for value in normal],
                "inliers": int(len(inliers)),
                "cloud_points": int(len(points)),
                "tf_latest": tf_latest,
            },
        )

    def radar_map_surface_xyz(self, target_xyz):
        """Project a selected world XY point onto the LiDAR map surface."""
        values = [float(value) for value in list(target_xyz)[:3]]
        while len(values) < 3:
            values.append(0.0)
        if not all(math.isfinite(value) for value in values):
            return None
        x, y, target_z = values
        surface_z = target_z
        source = "selected_target_z"
        try:
            normal, offset, _ = self.ground_plane()
            normal_z = float(normal[2])
            if abs(normal_z) > 0.05:
                candidate_z = -(
                    float(offset)
                    + float(normal[0]) * x
                    + float(normal[1]) * y
                ) / normal_z
                if (
                    math.isfinite(candidate_z)
                    and abs(candidate_z - target_z) <= 1.5
                ):
                    surface_z = candidate_z
                    source = "lidar_ground_plane"
        except Exception:
            pass
        return {
            "xyz": [
                round(x, 4),
                round(y, 4),
                round(surface_z, 4),
            ],
            "source": source,
        }

    def radar_map_selection_markers(
        self,
        target_xyz,
        *,
        label="VLM MAP POINT",
        stamp=None,
    ):
        """Build a persistent high-contrast marker for the LiDAR map."""
        projection = self.radar_map_surface_xyz(target_xyz)
        if projection is None:
            return [], None
        x, y, z = projection["xyz"]
        marker_stamp = (
            self.get_clock().now().to_msg()
            if stamp is None
            else stamp
        )
        namespace = "vlm_radar_map_selected_point"
        markers = []

        for marker_id in range(5):
            clear = Marker()
            clear.header.frame_id = self.args.frame_id
            clear.header.stamp = marker_stamp
            clear.ns = namespace
            clear.id = marker_id
            clear.action = Marker.DELETE
            markers.append(clear)

        def marker(marker_id, marker_type):
            value = Marker()
            value.header.frame_id = self.args.frame_id
            value.header.stamp = marker_stamp
            value.ns = namespace
            value.id = marker_id
            value.type = marker_type
            value.action = Marker.ADD
            value.pose.orientation.w = 1.0
            value.color.r = 1.0
            value.color.g = 0.12
            value.color.b = 0.72
            value.color.a = 0.98
            return value

        disk = marker(0, Marker.CYLINDER)
        disk.pose.position.x = x
        disk.pose.position.y = y
        disk.pose.position.z = z + 0.025
        disk.scale.x = disk.scale.y = 0.28
        disk.scale.z = 0.035
        markers.append(disk)

        ring = marker(1, Marker.LINE_STRIP)
        ring.scale.x = 0.035
        ring.points = [
            Point(
                x=x + 0.22 * math.cos(index * math.pi / 16.0),
                y=y + 0.22 * math.sin(index * math.pi / 16.0),
                z=z + 0.055,
            )
            for index in range(33)
        ]
        markers.append(ring)

        stem = marker(2, Marker.LINE_LIST)
        stem.scale.x = 0.03
        stem.points = [
            Point(x=x, y=y, z=z + 0.03),
            Point(x=x, y=y, z=z + 0.58),
        ]
        markers.append(stem)

        head = marker(3, Marker.SPHERE)
        head.pose.position.x = x
        head.pose.position.y = y
        head.pose.position.z = z + 0.60
        head.scale.x = head.scale.y = head.scale.z = 0.09
        markers.append(head)

        text = marker(4, Marker.TEXT_VIEW_FACING)
        text.pose.position.x = x
        text.pose.position.y = y
        text.pose.position.z = z + 0.82
        text.scale.z = 0.18
        text.text = str(label)
        markers.append(text)
        return markers, projection

    def publish_result(self, result, image, header, republish=False):
        radar_map_projection = None
        if (
            isinstance(result, dict)
            and result.get("walkable")
            and result.get("target_xyz")
        ):
            radar_map_projection = self.radar_map_surface_xyz(
                result["target_xyz"]
            )
            if radar_map_projection is not None:
                result["radar_map_target_xyz"] = list(
                    radar_map_projection["xyz"]
                )
                result["radar_map_target_source"] = (
                    radar_map_projection["source"]
                )
        if not republish:
            self.status_pub.publish(
                String(data=json.dumps(result, ensure_ascii=False))
            )
        if not result.get("ok"):
            return

        annotated = self.add_object_detections(image.copy())
        if result.get("pixel"):
            u, v = result["pixel"]
            orange = (0, 165, 255)
            red = (35, 35, 255)
            halo = annotated.copy()
            cv2.circle(halo, (u, v), 34, orange, -1, cv2.LINE_AA)
            cv2.addWeighted(halo, 0.18, annotated, 0.82, 0.0, annotated)
            cv2.circle(annotated, (u, v), 30, (15, 15, 15), 8, cv2.LINE_AA)
            cv2.circle(annotated, (u, v), 30, orange, 4, cv2.LINE_AA)
            cv2.circle(annotated, (u, v), 17, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.circle(annotated, (u, v), 6, red, -1, cv2.LINE_AA)
            cv2.line(
                annotated,
                (u - 42, v),
                (u - 20, v),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.line(
                annotated,
                (u + 20, v),
                (u + 42, v),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.line(
                annotated,
                (u, v - 42),
                (u, v - 20),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.line(
                annotated,
                (u, v + 20),
                (u, v + 42),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            distance = float(result.get("target_distance_m", 0.0))
            confidence = 100.0 * float(result.get("confidence", 0.0))
            label = (
                "VLM SAFE OBSERVATION GOAL"
                if result.get("observation_goal")
                else "VLM FLOOR TARGET"
            )
            detail = "px (%d,%d)  DOG %.2f m  %.0f%%" % (
                u,
                v,
                distance,
                confidence,
            )
            label_x = max(12, min(image.shape[1] - 360, u + 46))
            label_y = max(60, min(image.shape[0] - 76, v - 82))
            cv2.rectangle(
                annotated,
                (label_x, label_y),
                (label_x + 336, label_y + 62),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(
                annotated,
                (label_x, label_y),
                (label_x + 336, label_y + 62),
                orange,
                2,
            )
            cv2.circle(
                annotated,
                (label_x + 20, label_y + 20),
                6,
                red,
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                label,
                (label_x + 34, label_y + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                detail,
                (label_x + 14, label_y + 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                orange,
                2,
                cv2.LINE_AA,
            )
        else:
            distance = float(result.get("target_distance_m", 0.0))
            message = "WAYPOINT OUT OF VIEW  %.2f m" % distance
            if result.get("target_source") == "safe_observation_waypoint":
                target_label = str(
                    (result.get("observation_goal") or {}).get(
                        "target_label",
                        "TARGET",
                    )
                )
                message = (
                    "VLM: SAFE OBSERVE %s %.2f m - APPROVE"
                    % (target_label, distance)
                )
            elif result.get("target_source") == (
                "geometric_global_click"
            ):
                message = (
                    "VLM: GEOMETRIC MAP POINT %.2f m - APPROVE"
                    % distance
                )
            elif result.get("target_source") == "fused_local_bev_waypoint":
                message = (
                    "VLM: FUSED LOCAL BEV #%s -> PANORAMA "
                    "%.2f m - APPROVE"
                    % (
                        result.get("candidate_id", "?"),
                        distance,
                    )
                )
            elif result.get("target_source") in (
                "panorama_waypoint",
                "panorama_rgb_waypoint",
                "agent_panorama_waypoint",
            ):
                message = (
                    "VLM: PANORAMA WAYPOINT %.2f m - APPROVE"
                    % distance
                )
            elif result.get("bev_pixel_normalized"):
                message = "VLM: BEV WAYPOINT %.2f m - APPROVE" % distance
            elif result.get("pixel") is None:
                message = "WAYPOINT BEHIND CAMERA  %.2f m" % distance
            if result.get("action") == "backup":
                message = "VLM: BACKUP %.2f m - APPROVE" % float(
                    result.get("backup_distance_m", 0.0)
                )
            elif result.get("action") == "rotate":
                angle = float(result.get("rotate_deg", 0.0))
                side = "LEFT" if angle >= 0.0 else "RIGHT"
                message = "VLM: %s %.0f deg - APPROVE TO ROTATE" % (
                    side,
                    abs(angle),
                )
            box_width = min(image.shape[1] - 24, 430)
            box_left = (image.shape[1] - box_width) // 2
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (0, 165, 255),
                2,
            )
            cv2.putText(
                annotated,
                message,
                (box_left + 18, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        self.image_pub.publish(
            bgr_to_image_message(
                resize_display_image(
                    annotated,
                    self.args.display_image_width,
                ),
                header,
            )
        )

        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self.args.frame_id
        clear.header.stamp = self.get_clock().now().to_msg()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        if not result.get("walkable") or not result.get("target_xyz"):
            self.marker_pub.publish(markers)
            return

        target = result["target_xyz"]
        origin = result.get("camera_origin")
        if origin is None:
            origin = result.get("robot_origin", target)
        observation_goal = result.get("observation_goal")
        is_observation_goal = isinstance(observation_goal, dict)
        goal_color = (
            (0.10, 0.90, 0.20, 0.95)
            if is_observation_goal
            else (1.0, 0.05, 0.03, 0.95)
        )
        stamp = self.get_clock().now().to_msg()
        ray = Marker()
        ray.header.frame_id = self.args.frame_id
        ray.header.stamp = stamp
        ray.ns = "vlm_pixel_ray"
        ray.id = 1
        ray.type = Marker.LINE_LIST
        ray.action = Marker.ADD
        ray.pose.orientation.w = 1.0
        ray.scale.x = 0.025
        ray.color.r, ray.color.g, ray.color.b, ray.color.a = (
            1.0,
            0.75,
            0.05,
            0.95,
        )
        from geometry_msgs.msg import Point

        ray.points = [Point(x=origin[0], y=origin[1], z=origin[2]),
                      Point(x=target[0], y=target[1], z=target[2])]
        markers.markers.append(ray)

        base = Marker()
        base.header.frame_id = self.args.frame_id
        base.header.stamp = stamp
        base.ns = "vlm_pixel_target"
        base.id = 2
        base.type = Marker.CYLINDER
        base.action = Marker.ADD
        base.pose.position.x = target[0]
        base.pose.position.y = target[1]
        base.pose.position.z = target[2] + 0.015
        base.pose.orientation.w = 1.0
        base.scale.x = base.scale.y = 0.24
        base.scale.z = 0.03
        base.color.r, base.color.g, base.color.b, base.color.a = (
            goal_color
        )
        markers.markers.append(base)

        stem = Marker()
        stem.header.frame_id = self.args.frame_id
        stem.header.stamp = stamp
        stem.ns = "vlm_pixel_target"
        stem.id = 3
        stem.type = Marker.CYLINDER
        stem.action = Marker.ADD
        stem.pose.position.x = target[0]
        stem.pose.position.y = target[1]
        stem.pose.position.z = target[2] + 0.4
        stem.pose.orientation.w = 1.0
        stem.scale.x = stem.scale.y = 0.06
        stem.scale.z = 0.8
        stem.color.r, stem.color.g, stem.color.b, stem.color.a = (
            goal_color
        )
        markers.markers.append(stem)

        head = Marker()
        head.header.frame_id = self.args.frame_id
        head.header.stamp = stamp
        head.ns = "vlm_pixel_target"
        head.id = 4
        head.type = Marker.SPHERE
        head.action = Marker.ADD
        head.pose.position.x = target[0]
        head.pose.position.y = target[1]
        head.pose.position.z = target[2] + 0.86
        head.pose.orientation.w = 1.0
        head.scale.x = head.scale.y = head.scale.z = 0.22
        head.color.r, head.color.g, head.color.b, head.color.a = (
            goal_color
        )
        markers.markers.append(head)

        if is_observation_goal:
            detected_world = (
                observation_goal.get("target_world_xyz") or []
            )
            if len(detected_world) >= 2:
                detected_x = float(detected_world[0])
                detected_y = float(detected_world[1])
                detected_z = (
                    float(detected_world[2])
                    if len(detected_world) > 2
                    else float(target[2])
                )
                link = Marker()
                link.header.frame_id = self.args.frame_id
                link.header.stamp = stamp
                link.ns = "vlm_observation_link"
                link.id = 15
                link.type = Marker.LINE_LIST
                link.action = Marker.ADD
                link.pose.orientation.w = 1.0
                link.scale.x = 0.035
                link.color.r = 0.10
                link.color.g = 0.90
                link.color.b = 0.20
                link.color.a = 0.95
                link.points = [
                    Point(
                        x=detected_x,
                        y=detected_y,
                        z=detected_z + 0.04,
                    ),
                    Point(
                        x=float(target[0]),
                        y=float(target[1]),
                        z=float(target[2]) + 0.04,
                    ),
                ]
                markers.markers.append(link)

                detected_base = Marker()
                detected_base.header.frame_id = self.args.frame_id
                detected_base.header.stamp = stamp
                detected_base.ns = "vlm_detected_target"
                detected_base.id = 20
                detected_base.type = Marker.CYLINDER
                detected_base.action = Marker.ADD
                detected_base.pose.position.x = detected_x
                detected_base.pose.position.y = detected_y
                detected_base.pose.position.z = detected_z + 0.015
                detected_base.pose.orientation.w = 1.0
                detected_base.scale.x = detected_base.scale.y = 0.20
                detected_base.scale.z = 0.03
                detected_base.color.r = 1.0
                detected_base.color.g = 0.20
                detected_base.color.b = 0.08
                detected_base.color.a = 0.95
                markers.markers.append(detected_base)

                detected_head = Marker()
                detected_head.header.frame_id = self.args.frame_id
                detected_head.header.stamp = stamp
                detected_head.ns = "vlm_detected_target"
                detected_head.id = 21
                detected_head.type = Marker.SPHERE
                detected_head.action = Marker.ADD
                detected_head.pose.position.x = detected_x
                detected_head.pose.position.y = detected_y
                detected_head.pose.position.z = detected_z + 0.55
                detected_head.pose.orientation.w = 1.0
                detected_head.scale.x = 0.16
                detected_head.scale.y = 0.16
                detected_head.scale.z = 0.16
                detected_head.color.r = 1.0
                detected_head.color.g = 0.20
                detected_head.color.b = 0.08
                detected_head.color.a = 0.95
                markers.markers.append(detected_head)

                detected_label = Marker()
                detected_label.header.frame_id = self.args.frame_id
                detected_label.header.stamp = stamp
                detected_label.ns = "vlm_detected_target"
                detected_label.id = 22
                detected_label.type = Marker.TEXT_VIEW_FACING
                detected_label.action = Marker.ADD
                detected_label.pose.position.x = detected_x
                detected_label.pose.position.y = detected_y
                detected_label.pose.position.z = detected_z + 0.82
                detected_label.pose.orientation.w = 1.0
                detected_label.scale.z = 0.18
                detected_label.color.r = 1.0
                detected_label.color.g = 0.35
                detected_label.color.b = 0.15
                detected_label.color.a = 0.98
                detected_label.text = "TARGET: %s" % str(
                    observation_goal.get(
                        "target_label",
                        "object",
                    )
                )
                markers.markers.append(detected_label)

        label = Marker()
        label.header.frame_id = self.args.frame_id
        label.header.stamp = stamp
        label.ns = "vlm_pixel_target"
        label.id = 5
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = target[0]
        label.pose.position.y = target[1]
        label.pose.position.z = target[2] + 1.08
        label.pose.orientation.w = 1.0
        label.scale.z = 0.18
        label.color.r, label.color.g, label.color.b, label.color.a = (
            1.0,
            0.2,
            0.1,
            0.98,
        )
        if is_observation_goal:
            label.text = "SAFE OBSERVE %s  %.2fm" % (
                observation_goal.get("target_label", "TARGET"),
                result["target_distance_m"],
            )
        elif result.get("pixel"):
            label.text = "VLM (%d,%d) DOG %.2fm" % (
                result["pixel"][0],
                result["pixel"][1],
                result["target_distance_m"],
            )
        else:
            label.text = "VLM TARGET DOG %.2fm" % result[
                "target_distance_m"
            ]
        markers.markers.append(label)
        radar_label = (
            "VLM SAFE OBSERVE"
            if is_observation_goal
            else (
                "VLM PANORAMA POINT"
                if result.get("target_source")
                == "agent_panorama_waypoint"
                else "VLM SELECTED POINT"
            )
        )
        radar_markers, radar_projection = (
            self.radar_map_selection_markers(
                result.get("radar_map_target_xyz") or target,
                label=radar_label,
                stamp=stamp,
            )
        )
        if radar_projection is not None:
            markers.markers.extend(radar_markers)
        if not republish:
            self.marker_pub.publish(markers)
            self.get_logger().info(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-topic", default="/go2/front_camera/image_raw"
    )
    parser.add_argument(
        "--panorama-compressed-topic",
        default="/go2/panorama/image_raw/compressed",
        help="compressed panorama topic cached by the VLM node",
    )
    parser.add_argument(
        "--bev-image-topic", default="/bev_map/image"
    )
    parser.add_argument(
        "--camera-info-topic", default="/go2/front_camera/camera_info"
    )
    parser.add_argument(
        "--marker-topic", default="/vlm_pixel_shadow"
    )
    parser.add_argument(
        "--ground-cloud-topic", default="/LIO/clouds_lidar"
    )
    parser.add_argument(
        "--distance-frame",
        default="base",
        help="robot-center frame used for the displayed target range",
    )
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
    parser.add_argument("--imu-yaw-topic", default="/go2/imu_yaw")
    parser.add_argument(
        "--rear-scan-range",
        type=float,
        default=3.0,
        help="maximum rear LiDAR range used for backup safety",
    )
    parser.add_argument(
        "--front-scan-range",
        type=float,
        default=4.0,
        help="maximum front LiDAR range used for wall proximity",
    )
    parser.add_argument(
        "--front-wall-stop-distance",
        type=float,
        default=0.8,
        help="indoor distance treated as approaching a front wall",
    )
    parser.add_argument(
        "--front-min-safe-distance",
        type=float,
        default=0.4,
        help="front distance below which the robot is considered too close",
    )
    parser.add_argument(
        "--backup-distance",
        type=float,
        default=0.3,
        help="maximum manual backup distance in metres",
    )
    parser.add_argument(
        "--backup-speed",
        type=float,
        default=0.22,
        help="normalized Sport Move reverse speed",
    )
    parser.add_argument(
        "--backup-min-distance",
        type=float,
        default=0.02,
        help="minimum useful manual backup distance",
    )
    parser.add_argument(
        "--backup-rear-margin",
        type=float,
        default=0.02,
        help="clearance to preserve behind the robot",
    )
    parser.add_argument(
        "--backup-stop-lead",
        type=float,
        default=0.02,
        help="distance before the target at which reverse motion stops",
    )
    parser.add_argument(
        "--backup-max-linear-speed",
        type=float,
        default=0.10,
        help="maximum speed before a manual backup may start",
    )
    parser.add_argument("--cmd-vel-topic", default="/cmd_vel")
    parser.add_argument(
        "--rotate-rate",
        type=float,
        default=0.60,
        help="maximum normalized Sport Move yaw command",
    )
    parser.add_argument(
        "--rotate-min-command",
        type=float,
        default=0.50,
        help="minimum normalized yaw command that moves the robot",
    )
    parser.add_argument(
        "--rotate-position-gain",
        type=float,
        default=1.5,
        help="yaw command gain per radian of heading error",
    )
    parser.add_argument(
        "--rotate-tolerance-deg",
        type=float,
        default=3.0,
        help="yaw tolerance for an approved rotation",
    )
    parser.add_argument(
        "--rotate-slow-window-deg",
        type=float,
        default=6.0,
        help="remaining angle at which slow rotation begins",
    )
    parser.add_argument(
        "--rotate-slow-rate",
        type=float,
        default=0.50,
        help="normalized yaw command for the final slow phase",
    )
    parser.add_argument(
        "--rotate-slow-min-command",
        type=float,
        default=0.50,
        help="minimum normalized yaw command in the slow phase",
    )
    parser.add_argument(
        "--rotate-left-compensation-deg",
        type=float,
        default=-5.5,
        help="additional left rotation to offset settling drift",
    )
    parser.add_argument(
        "--rotate-right-compensation-deg",
        type=float,
        default=6.0,
        help="additional right rotation to offset settling drift",
    )
    parser.add_argument(
        "--min-rotate-deg",
        type=float,
        default=10.0,
        help="minimum approved rotation angle",
    )
    parser.add_argument(
        "--max-rotate-deg",
        type=float,
        default=90.0,
        help="maximum absolute approved rotation angle",
    )
    parser.add_argument(
        "--rotation-settle",
        type=float,
        default=1.0,
        help="seconds to wait after rotation before re-querying",
    )
    parser.add_argument(
        "--image-output-topic", default="/go2/front_camera/vlm_point_overlay"
    )
    parser.add_argument(
        "--display-image-width",
        type=int,
        default=960,
        help="maximum width of the RViz camera overlay; 0 keeps native size",
    )
    parser.add_argument(
        "--detections-url",
        default=os.environ.get("SCAN_YOLO_URL", ""),
        help="optional YOLO detection JSON URL used only for display overlays",
    )
    parser.add_argument("--detection-poll-interval", type=float, default=0.2)
    parser.add_argument("--detection-stale-after", type=float, default=0.8)
    parser.add_argument(
        "--semantic-objects-topic",
        default="/vlm_pixel_shadow/semantic_objects",
    )
    parser.add_argument(
        "--semantic-object-min-confidence",
        type=float,
        default=0.55,
    )
    parser.add_argument(
        "--semantic-object-max-distance",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--semantic-object-max-instances",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--semantic-object-merge-distance",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--semantic-object-hold-after",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--semantic-projection-interval",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--semantic-object-lidar-support",
        action="store_true",
        help="refine each semantic footprint with nearby LiDAR points",
    )
    parser.add_argument(
        "--status-topic", default="/vlm_pixel_shadow/status"
    )
    parser.add_argument(
        "--decision-events-topic",
        default="/vlm_pixel_shadow/decision_events",
        help="structured autonomous-navigation decision event topic",
    )
    parser.add_argument("--frame-id", default="world")
    parser.add_argument(
        "--ground-z",
        type=float,
        default=None,
        help="override the LiDAR-estimated ground height in the world frame",
    )
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument(
        "--max-target-distance",
        type=float,
        default=5.5,
        help="maximum accepted horizontal target range from the distance frame",
    )
    parser.add_argument("--min-target-range", type=float, default=0.1)
    parser.add_argument("--interval", type=float, default=8.0)
    parser.add_argument(
        "--vlm-image-width",
        type=int,
        default=384,
        help="maximum image width sent to the VLM",
    )
    parser.add_argument(
        "--bev-image-width",
        type=int,
        default=384,
        help="maximum BEV image width sent to the VLM",
    )
    parser.add_argument(
        "--panorama-max-age",
        type=float,
        default=2.0,
        help="maximum panorama frame age relative to the front image",
    )
    parser.add_argument(
        "--panorama-post-settle-margin-s",
        type=float,
        default=0.25,
        help=(
            "minimum source-time margin after the robot is confirmed "
            "stationary before panorama frames may be sent to the VLM"
        ),
    )
    parser.add_argument(
        "--panorama-post-settle-min-frames",
        type=int,
        default=2,
        help=(
            "number of distinct panorama source frames required after "
            "the robot settles before a VLM query"
        ),
    )
    parser.add_argument(
        "--panorama-vlm-image-width",
        type=int,
        default=1280,
        help="maximum panorama image width sent to the VLM",
    )
    parser.add_argument(
        "--panorama-vlm-jpeg-quality",
        type=int,
        default=85,
        help=(
            "JPEG quality used only for panorama images sent to the VLM; "
            "higher quality preserves small objects and text"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-overlay-topic",
        default="/go2/panorama/vlm_candidate_overlay",
        help="live annotated panorama topic for RViz",
    )
    parser.add_argument(
        "--panorama-road-segmentation",
        dest="panorama_road_segmentation",
        action="store_true",
        help=(
            "paint the current panorama's predicted floor/road/path "
            "surface with a real-time visual overlay"
        ),
    )
    parser.add_argument(
        "--no-panorama-road-segmentation",
        dest="panorama_road_segmentation",
        action="store_false",
        help="disable the panorama road-color overlay",
    )
    parser.add_argument(
        "--panorama-road-model",
        default=str(default_panorama_road_model_path()),
        help="SegFormer-B0 ADE20K ONNX road segmentation model",
    )
    parser.add_argument(
        "--panorama-road-input-size",
        type=int,
        default=512,
        help=(
            "long-edge SegFormer CPU input size; aspect ratio is preserved "
            "and lower values trade detail for lower latency"
        ),
    )
    parser.add_argument(
        "--panorama-road-cpu-threads",
        type=int,
        default=1,
        help="ONNX Runtime intra-op threads for panorama segmentation",
    )
    parser.add_argument(
        "--panorama-road-min-interval",
        type=float,
        default=0.20,
        help="minimum interval between panorama segmentation frames",
    )
    parser.add_argument(
        "--panorama-road-threshold",
        type=float,
        default=0.65,
        help="minimum floor/road/sidewalk/path probability to paint",
    )
    parser.add_argument(
        "--panorama-road-min-range-m",
        type=float,
        default=0.35,
        help=(
            "minimum ground range for the visual road mask; closer "
            "self-occluded ground pixels are hidden"
        ),
    )
    parser.add_argument(
        "--panorama-road-anchor-bandwidth-m",
        type=float,
        default=2.5,
        help=(
            "spatial bandwidth used to interpolate fused-BEV candidate "
            "mapping residuals for a free panorama road point"
        ),
    )
    parser.add_argument(
        "--panorama-road-anchor-max-residual-m",
        type=float,
        default=1.5,
        help=(
            "maximum residual for a fused-BEV candidate to be trusted as "
            "a panorama calibration anchor"
        ),
    )
    parser.add_argument(
        "--panorama-road-anchor-max-correction-m",
        type=float,
        default=0.9,
        help=(
            "maximum correction applied to one free panorama point from "
            "fused-BEV candidate anchors"
        ),
    )
    parser.add_argument(
        "--panorama-road-anchor-min-count",
        type=int,
        default=1,
        help=(
            "minimum compatible fused-BEV candidate anchors required "
            "before correcting a free panorama point"
        ),
    )
    parser.add_argument(
        "--panorama-road-min-component-cells",
        type=int,
        default=32,
        help=(
            "minimum connected component size in SegFormer output cells; "
            "small isolated false-positive patches are discarded"
        ),
    )
    parser.add_argument(
        "--panorama-road-max-mask-age",
        type=float,
        default=0.75,
        help=(
            "maximum age of a cached road mask; stale masks are hidden "
            "instead of flickering or coloring a moved view"
        ),
    )
    parser.add_argument(
        "--panorama-road-overlay-opacity",
        type=float,
        default=0.38,
        help="semi-transparent opacity of the green road overlay",
    )
    parser.add_argument(
        "--panorama-road-map-max-range-m",
        type=float,
        default=10.0,
        help=(
            "maximum ground range for projecting the panorama road mask "
            "onto the geometric global BEV"
        ),
    )
    parser.add_argument(
        "--panorama-road-map-sample-width",
        type=int,
        default=320,
        help=(
            "downsampled panorama width used by the road-mask ground "
            "projection"
        ),
    )
    parser.add_argument(
        "--panorama-road-map-grid-size",
        type=int,
        default=320,
        help="internal resolution of the mapped panorama road mask",
    )
    parser.add_argument(
        "--panorama-road-map-opacity",
        type=float,
        default=0.38,
        help=(
            "semi-transparent opacity of panorama road regions mapped "
            "onto the geometric global BEV"
        ),
    )
    parser.add_argument(
        "--panorama-calibration-file",
        default=os.path.expanduser(
            os.getenv(
                "SCAN_PANORAMA_CALIBRATION",
                "~/SuperMap/calibration_panorama.yaml",
            )
        ),
        help=(
            "shared Astra/Insta360 equirectangular calibration YAML; "
            "falls back to height/horizon projection when unavailable"
        ),
    )
    parser.add_argument(
        "--panorama-target-min-confidence",
        type=float,
        default=0.60,
        help=(
            "minimum VLM confidence for mapping a boxed panorama target "
            "onto the LiDAR/global BEV"
        ),
    )
    parser.add_argument(
        "--panorama-target-max-range-m",
        type=float,
        default=15.0,
        help=(
            "maximum floor-ray range accepted when projecting a panorama "
            "target box onto the LiDAR map"
        ),
    )
    parser.add_argument(
        "--panorama-target-standoff-m",
        type=float,
        default=1.10,
        help=(
            "preferred safe observation distance between the selected "
            "navigation goal and the detected target"
        ),
    )
    parser.add_argument(
        "--panorama-target-near-distance-m",
        type=float,
        default=4.0,
        help=(
            "targets at or below this estimated robot distance are "
            "reported as already found without LiDAR-map projection or a "
            "SCAN observation goal"
        ),
    )
    parser.add_argument(
        "--panorama-target-min-clearance-m",
        type=float,
        default=0.70,
        help=(
            "minimum distance kept between a navigation candidate and "
            "the detected target footprint"
        ),
    )
    parser.add_argument(
        "--disable-panorama-target-confirmation",
        dest="panorama_target_confirmation",
        action="store_false",
        default=True,
        help=(
            "disable the dedicated high-resolution panorama target "
            "confirmation after the main Agent response"
        ),
    )
    parser.add_argument(
        "--panorama-target-confirm-image-width",
        type=int,
        default=1920,
        help=(
            "maximum source width for the dedicated high-resolution "
            "panorama target confirmation; never upscales the source"
        ),
    )
    parser.add_argument(
        "--panorama-target-confirm-jpeg-quality",
        type=int,
        default=92,
        help="JPEG quality for the high-resolution target confirmation",
    )
    parser.add_argument(
        "--fused-local-bev-topic",
        default="/vlm_pixel_shadow/fused_local_bev",
        help="current-frame panorama+LiDAR+local-BEV fused map topic",
    )
    parser.add_argument(
        "--fused-local-bev-size",
        type=int,
        default=120,
        help=(
            "internal fused candidate grid size; Astra's shared Go2 "
            "setting is 120 cells at 0.05 m"
        ),
    )
    parser.add_argument(
        "--fused-local-bev-display-size",
        type=int,
        default=320,
        help=(
            "nearest-neighbour enlarged candidate top-down panel size"
        ),
    )
    parser.add_argument(
        "--fused-local-bev-range-m",
        type=float,
        default=6.0,
        help=(
            "physical width of the Astra-style fused candidate grid"
        ),
    )
    parser.add_argument(
        "--fused-source-max-age",
        type=float,
        default=0.85,
        help=(
            "maximum age for panorama, local BEV, LiDAR and localization "
            "sources to participate in the current fusion"
        ),
    )
    parser.add_argument(
        "--fused-cloud-coordinate-frame",
        choices=("world", "body"),
        default="body",
        help=(
            "coordinate frame of /LIO/clouds_lidar point values; FAST-LIO "
            "cloud_registered_body and the deployed bridge use body"
        ),
    )
    parser.add_argument(
        "--fused-candidate-clearance-m",
        type=float,
        default=0.18,
        help=(
            "required clearance for a fused-BEV reachable candidate; "
            "matches Astra's shared Go2 robot radius"
        ),
    )
    parser.add_argument(
        "--fused-candidate-max-range-m",
        type=float,
        default=2.95,
        help=(
            "farthest fused-BEV and panorama candidate range; short "
            "waypoints reduce SCAN A* replanning and reversing; "
            "matches Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--fused-candidate-max-count",
        type=int,
        default=10,
        help="safety cap for Astra K-means++ fused-BEV candidates",
    )
    parser.add_argument(
        "--fused-candidate-cluster-count",
        type=int,
        default=10,
        help=(
            "Astra K-means++ navigable cluster centers per frame; "
            "0 disables candidate generation"
        ),
    )
    parser.add_argument(
        "--fused-candidate-cluster-iterations",
        type=int,
        default=64,
        help="maximum deterministic K-means++ iterations",
    )
    parser.add_argument(
        "--fused-candidate-cluster-seed",
        type=int,
        default=42,
        help="fixed K-means++ random seed for repeatable candidates",
    )
    parser.add_argument(
        "--fused-stability-hold-seconds",
        type=float,
        default=8.0,
        help=(
            "maximum time to hold a missing Astra point while the "
            "current fused safety grid still confirms its anchor"
        ),
    )
    parser.add_argument(
        "--fused-stability-confirm-frames",
        type=int,
        default=4,
        help=(
            "consecutive current frames required before displaying a "
            "new K-means++ candidate"
        ),
    )
    parser.add_argument(
        "--fused-stability-match-radius-m",
        type=float,
        default=0.45,
        help=(
            "maximum stationary displacement for matching a current "
            "Astra point to its existing stable track"
        ),
    )
    parser.add_argument(
        "--fused-global-obstacle-clearance-m",
        type=float,
        default=0.10,
        help=(
            "smaller clearance used only to reject known global-BEV "
            "obstacles; current local fusion owns the full robot clearance"
        ),
    )
    parser.add_argument(
        "--fused-global-map-max-age",
        type=float,
        default=3.0,
        help=(
            "maximum age of the Geometric Global BEV used for fused "
            "candidate obstacle validation; stale maps fail closed"
        ),
    )
    parser.add_argument(
        "--agent-history-window",
        type=int,
        default=8,
        help=(
            "number of recent approved goals used to suppress "
            "autonomous back-and-forth candidate loops"
        ),
    )
    parser.add_argument(
        "--agent-history-repeat-radius-m",
        type=float,
        default=1.0,
        help=(
            "Agent candidates within this distance of a recent visited "
            "goal are suppressed while fresh alternatives exist"
        ),
    )
    parser.add_argument(
        "--agent-goal-reached-radius-m",
        type=float,
        default=0.75,
        help=(
            "distance used to mark the latest approved goal as actually "
            "reached after the robot stops"
        ),
    )
    parser.add_argument(
        "--agent-return-start-accept-radius-m",
        type=float,
        default=RETURN_TO_ORIGIN_ACCEPT_RADIUS_M,
        help=(
            "planar tolerance around an earlier mission/session start "
            "that completes a natural-language return-to-start task"
        ),
    )
    parser.add_argument(
        "--agent-stall-replan-seconds",
        type=float,
        default=12.0,
        help=(
            "stationary time without goal motion before the Agent pauses "
            "the stalled target and requests a new VLM plan"
        ),
    )
    parser.add_argument(
        "--agent-recovery-grace-seconds",
        type=float,
        default=12.0,
        help=(
            "do not classify a stationary goal as stalled while SCAN is "
            "performing its recovery backup"
        ),
    )
    parser.add_argument(
        "--agent-allow-global-route-fallback",
        action="store_true",
        help=(
            "allow a target without a connected global BEV A* route to "
            "fall back to SCAN local planning; disabled by default"
        ),
    )
    parser.add_argument(
        "--agent-max-consecutive-rotations",
        type=int,
        default=1,
        help=(
            "maximum automatic in-place rotations at one stationary "
            "position before the Agent must move to explore"
        ),
    )
    parser.add_argument(
        "--agent-max-consecutive-rotation-deg",
        type=float,
        default=120.0,
        help=(
            "maximum cumulative automatic rotation at one stationary "
            "position before the Agent must move to explore"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-overlay-width",
        type=int,
        default=960,
        help="width of the live panorama candidate overlay",
    )
    parser.add_argument(
        "--panorama-candidate-overlay-interval",
        type=float,
        default=0.10,
        help=(
            "maximum seconds between lightweight live-overlay cache "
            "checks; new panorama frames wake it immediately"
        ),
    )
    parser.add_argument(
        "--panorama-fusion-refresh-interval",
        type=float,
        default=0.50,
        help=(
            "seconds between panorama/LiDAR/BEV fusion refreshes, "
            "separate from the live overlay display loop"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-min-range-m",
        type=float,
        default=0.35,
        help=(
            "nearest valid panorama road candidate range; matches "
            "Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-max-range-m",
        type=float,
        default=2.95,
        help=(
            "farthest valid panorama road candidate range; matches "
            "Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--panorama-candidate-min-spacing-m",
        type=float,
        default=0.60,
        help=(
            "minimum horizontal spacing between panorama candidates; "
            "matches Astra's shared Go2 setting"
        ),
    )
    parser.add_argument(
        "--panorama-camera-height-m",
        type=float,
        default=0.45,
        help="panorama camera height above the ground plane",
    )
    parser.add_argument(
        "--panorama-horizon-fraction",
        type=float,
        default=0.50,
        help=(
            "fallback vertical image fraction corresponding to the "
            "horizon when the shared panorama calibration is unavailable"
        ),
    )
    parser.add_argument(
        "--panorama-forward-offset-deg",
        type=float,
        default=0.0,
        help="panorama image-center bearing offset from robot forward",
    )
    parser.add_argument(
        "--bev-range-m",
        type=float,
        default=9.0,
        help="total BEV width in metres, matching bev_map_node",
    )
    parser.add_argument(
        "--global-bev-image-topic",
        default="/bev_map/global_image",
    )
    parser.add_argument(
        "--global-bev-safety-image-topic",
        default="/bev_map/global_safety_image",
        help=(
            "overlay-free global BEV occupancy image used for A* safety "
            "masks; keeps robot/path annotations out of occupancy recovery"
        ),
    )
    parser.add_argument(
        "--global-bev-meta-topic",
        default="/bev_map/global_meta",
    )
    parser.add_argument(
        "--hsgm-geometry-image-topic",
        default="/bev_map/hsgm_geometry_image",
    )
    parser.add_argument(
        "--hsgm-geometry-meta-topic",
        default="/bev_map/hsgm_geometry_meta",
    )
    parser.add_argument(
        "--hsgm-output-size",
        type=int,
        default=768,
        help="size of the published Geometric Global BEV",
    )
    parser.add_argument(
        "--hsgm-vlm-image-width",
        type=int,
        default=512,
        help="maximum geometric global BEV width sent to the VLM",
    )
    parser.add_argument(
        "--hsgm-render-interval",
        type=float,
        default=0.5,
        help="minimum seconds between geometric global BEV renders",
    )
    parser.add_argument(
        "--hsgm-candidate-min-range-m",
        type=float,
        default=1.2,
    )
    parser.add_argument(
        "--hsgm-candidate-max-range-m",
        type=float,
        default=4.5,
    )
    parser.add_argument(
        "--global-plan-robot-radius-m",
        type=float,
        default=0.12,
        help=(
            "robot radius used for global BEV A* route guidance; keep "
            "aligned with bev_map_node. An incomplete cumulative map is "
            "rejected for autonomous VLM choices unless explicit route "
            "fallback is enabled"
        ),
    )
    parser.add_argument(
        "--hsgm-max-candidates",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--geometric-click-min-range-m",
        type=float,
        default=0.35,
        help=(
            "minimum robot distance for a free point selected directly "
            "on Geometric Global BEV"
        ),
    )
    parser.add_argument(
        "--geometric-click-max-range-m",
        type=float,
        default=5.5,
        help=(
            "maximum robot distance for a free Geometric Global BEV point"
        ),
    )
    parser.add_argument(
        "--geometric-click-clearance-m",
        type=float,
        default=0.28,
        help=(
            "required distance from mapped obstacles for a free "
            "Geometric Global BEV point"
        ),
    )
    parser.add_argument(
        "--geometric-click-semantic-clearance-m",
        type=float,
        default=0.5,
        help=(
            "required distance from accumulated semantic objects for a "
            "free Geometric Global BEV point"
        ),
    )
    parser.add_argument(
        "--geometric-click-snap-max-m",
        type=float,
        default=1.25,
        help=(
            "maximum same-road distance used to move an otherwise valid "
            "VLM click from the road edge to the nearest safe clearance "
            "point; set 0 to reject edge clicks instead"
        ),
    )
    parser.add_argument(
        "--hsgm-semantic-clearance-m",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--vlm-jpeg-quality",
        type=int,
        default=60,
        help="JPEG quality for images sent to the VLM",
    )
    parser.add_argument(
        "--drive",
        action="store_true",
        help="publish one goal only after RViz approval of the locked target",
    )
    parser.add_argument(
        "--auto-select",
        action="store_true",
        help="query VLM automatically instead of waiting for the RViz button",
    )
    parser.add_argument(
        "--goal-topic", default="/move_base_simple/goal"
    )
    parser.add_argument(
        "--approval-topic", default="/go2/vlm_approval"
    )
    parser.add_argument(
        "--lock-target", dest="lock_target", action="store_true"
    )
    parser.add_argument(
        "--no-lock-target", dest="lock_target", action="store_false"
    )
    parser.set_defaults(
        lock_target=True,
        drive=False,
        panorama_road_segmentation=True,
    )
    parser.add_argument(
        "--query-image-path", default="/tmp/vlm_pixel_query.jpg"
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8001/v1/chat/completions",
    )
    parser.add_argument("--model", default="unsloth/Qwen3.5-27B-GGUF")
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default="low",
    )
    parser.add_argument(
        "--thinking-max-tokens",
        type=int,
        default=1024,
        help=(
            "completion-token floor while thinking is enabled, including "
            "reasoning and final JSON"
        ),
    )
    parser.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=False,
        help="allow template-level reasoning in VLM responses",
    )
    parser.add_argument(
        "--disable-thinking",
        dest="enable_thinking",
        action="store_false",
        help="disable template-level VLM reasoning output",
    )
    parser.add_argument("--api-timeout", type=float, default=240.0)
    parser.add_argument(
        "--env-file", default=os.path.expanduser("~/.env")
    )
    args = parser.parse_args()
    if (
        args.interval <= 0.0
        or args.vlm_image_width <= 0
        or args.bev_image_width <= 0
        or args.panorama_max_age <= 0.0
        or args.panorama_post_settle_margin_s < 0.0
        or args.panorama_post_settle_margin_s > 2.0
        or args.panorama_post_settle_min_frames < 1
        or args.panorama_post_settle_min_frames > 8
        or args.panorama_vlm_image_width <= 0
        or args.panorama_vlm_jpeg_quality < 1
        or args.panorama_vlm_jpeg_quality > 100
        or not 0.0 <= args.panorama_target_min_confidence <= 1.0
        or args.panorama_target_max_range_m <= 0.0
        or args.panorama_target_standoff_m <= 0.0
        or args.panorama_target_near_distance_m <= 0.0
        or args.panorama_target_min_clearance_m <= 0.0
        or args.panorama_target_confirm_image_width < 320
        or args.panorama_target_confirm_image_width > 3840
        or args.panorama_target_confirm_jpeg_quality < 1
        or args.panorama_target_confirm_jpeg_quality > 100
        or (
            args.panorama_target_min_clearance_m
            >= args.panorama_target_standoff_m
        )
        or args.panorama_candidate_overlay_width <= 0
        or args.panorama_candidate_overlay_interval <= 0.0
        or args.panorama_fusion_refresh_interval <= 0.0
        or args.panorama_fusion_refresh_interval > 10.0
        or args.panorama_road_input_size < 64
        or args.panorama_road_input_size % 32 != 0
        or args.panorama_road_cpu_threads < 1
        or args.panorama_road_min_interval < 0.0
        or not 0.0 < args.panorama_road_threshold < 1.0
        or args.panorama_road_min_range_m <= 0.0
        or args.panorama_road_min_component_cells < 0
        or args.panorama_road_max_mask_age <= 0.0
        or not 0.0 <= args.panorama_road_overlay_opacity <= 1.0
        or args.panorama_road_map_max_range_m <= 0.35
        or args.panorama_road_map_sample_width < 64
        or args.panorama_road_map_grid_size < 32
        or args.panorama_road_map_grid_size > 1024
        or not 0.0 <= args.panorama_road_map_opacity <= 1.0
        or args.fused_local_bev_size < 64
        or args.fused_local_bev_display_size < 64
        or args.fused_local_bev_range_m <= 0.5
        or args.fused_local_bev_range_m > args.bev_range_m
        or (
            args.fused_local_bev_range_m
            <= 2.0 * args.fused_candidate_max_range_m
        )
        or args.fused_source_max_age <= 0.0
        or args.fused_candidate_clearance_m < 0.0
        or args.fused_global_obstacle_clearance_m < 0.0
        or args.fused_candidate_max_range_m
        <= args.panorama_candidate_min_range_m
        or args.fused_candidate_max_range_m
        > args.panorama_candidate_max_range_m
        or args.fused_candidate_max_range_m
        > args.max_target_distance
        or args.fused_global_map_max_age <= 0.0
        or args.agent_history_window < 1
        or args.agent_history_window > 64
        or args.agent_history_repeat_radius_m <= 0.0
        or args.agent_goal_reached_radius_m <= 0.0
        or not 0.5 <= args.agent_return_start_accept_radius_m <= 3.0
        or args.thinking_max_tokens < 256
        or args.fused_candidate_max_count <= 0
        or args.fused_candidate_max_count > 12
        or args.fused_candidate_cluster_count < 0
        or args.fused_candidate_cluster_count > 24
        or args.fused_candidate_cluster_iterations <= 0
        or args.fused_candidate_cluster_iterations > 256
        or args.fused_stability_hold_seconds < 0.0
        or args.fused_stability_hold_seconds > 30.0
        or args.fused_stability_confirm_frames < 1
        or args.fused_stability_confirm_frames > 6
        or not 0.10 <= args.fused_stability_match_radius_m <= 1.0
        or args.panorama_candidate_min_range_m <= 0.0
        or (
            args.panorama_candidate_max_range_m
            <= args.panorama_candidate_min_range_m
        )
        or (
            args.panorama_candidate_max_range_m
            > args.max_target_distance
        )
        or args.panorama_candidate_min_spacing_m < 0.0
        or args.panorama_camera_height_m <= 0.0
        or not 0.1 <= args.panorama_horizon_fraction <= 0.9
        or abs(args.panorama_forward_offset_deg) > 180.0
        or args.bev_range_m <= 0.1
        or args.hsgm_output_size < 512
        or args.hsgm_vlm_image_width <= 0
        or args.hsgm_render_interval <= 0.0
        or args.hsgm_candidate_min_range_m <= 0.0
        or (
            args.hsgm_candidate_max_range_m
            <= args.hsgm_candidate_min_range_m
        )
        or (
            args.hsgm_candidate_max_range_m
            > args.max_target_distance
        )
        or args.hsgm_max_candidates <= 0
        or args.global_plan_robot_radius_m <= 0.0
        or args.geometric_click_min_range_m <= 0.0
        or (
            args.geometric_click_max_range_m
            <= args.geometric_click_min_range_m
        )
        or (
            args.geometric_click_max_range_m
            > args.max_target_distance
        )
        or args.geometric_click_clearance_m <= 0.0
        or args.geometric_click_semantic_clearance_m < 0.0
        or args.geometric_click_snap_max_m < 0.0
        or args.geometric_click_snap_max_m > 2.0
        or args.panorama_road_anchor_bandwidth_m <= 0.0
        or args.panorama_road_anchor_max_residual_m < 0.0
        or args.panorama_road_anchor_max_correction_m < 0.0
        or args.panorama_road_anchor_min_count <= 0
        or args.hsgm_semantic_clearance_m < 0.0
        or args.vlm_jpeg_quality < 1
        or args.vlm_jpeg_quality > 100
        or args.detection_poll_interval <= 0.0
        or args.detection_stale_after <= 0.0
        or args.display_image_width < 0
        or not 0.0 <= args.semantic_object_min_confidence <= 1.0
        or args.semantic_object_max_distance <= 0.0
        or args.semantic_object_max_instances <= 0
        or args.semantic_object_merge_distance < 0.0
        or args.semantic_object_hold_after <= 0.0
        or args.semantic_projection_interval <= 0.0
        or args.max_range <= 0.1
        or args.max_target_distance <= args.min_target_range
        or args.min_target_range < 0.1
        or args.min_target_range >= args.max_range
        or args.rotate_rate <= 0.0
        or args.rotate_min_command <= 0.0
        or args.rotate_min_command > args.rotate_rate
        or args.rotate_position_gain <= 0.0
        or args.rotate_tolerance_deg <= 0.0
        or args.rotate_slow_window_deg <= 0.0
        or args.rotate_slow_rate <= 0.0
        or args.rotate_slow_rate > args.rotate_rate
        or args.rotate_slow_min_command <= 0.0
        or args.rotate_slow_min_command > args.rotate_slow_rate
        or abs(args.rotate_left_compensation_deg) > 15.0
        or args.rotate_right_compensation_deg < 0.0
        or args.rotate_right_compensation_deg > 15.0
        or args.min_rotate_deg <= 0.0
        or args.max_rotate_deg < args.min_rotate_deg
        or args.rotation_settle < 0.0
        or args.rear_scan_range <= 0.0
        or args.front_scan_range <= 0.0
        or args.front_wall_stop_distance <= 0.0
        or args.front_wall_stop_distance > args.front_scan_range
        or args.front_min_safe_distance <= 0.0
        or args.front_min_safe_distance >= args.front_wall_stop_distance
        or args.backup_distance <= 0.0
        or args.backup_speed <= 0.0
        or args.backup_min_distance <= 0.0
        or args.backup_rear_margin < 0.0
        or args.backup_stop_lead < 0.0
        or args.backup_max_linear_speed < 0.0
    ):
        parser.error("interval or target range settings are invalid")
    if not 1 <= args.agent_max_consecutive_rotations <= 4:
        parser.error(
            "--agent-max-consecutive-rotations must be between 1 and 4"
        )
    if not 30.0 <= args.agent_max_consecutive_rotation_deg <= 180.0:
        parser.error(
            "--agent-max-consecutive-rotation-deg must be between 30 and 180"
        )
    if not 5.0 <= args.agent_stall_replan_seconds <= 120.0:
        parser.error(
            "--agent-stall-replan-seconds must be between 5 and 120"
        )
    if not 0.0 <= args.agent_recovery_grace_seconds <= 60.0:
        parser.error(
            "--agent-recovery-grace-seconds must be between 0 and 60"
        )
    load_dotenv(args.env_file)
    rclpy.init()
    node = VlmPixelShadow(args)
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
