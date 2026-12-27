"""Find sparse walkable-region candidates from panorama RGB pixels alone.

The candidates in this module intentionally do not consume BEV maps, LiDAR
clearance, semantic detections, or navigation state.  The calibrated
equirectangular projection is used only to map RGB pixels to ground-plane
azimuth and range.  The result is therefore an independent visual proposal
that can assist, or be checked against, the geometric BEV maps later.
"""

from dataclasses import dataclass
import math
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

from hsgm_bev import (
    HSGM_CANDIDATE_BGR,
    HSGM_CANDIDATE_OUTLINE_RADIUS,
    HSGM_CANDIDATE_OUTLINE_THICKNESS,
    HSGM_CANDIDATE_RADIUS,
)

CANDIDATE_BGR = HSGM_CANDIDATE_BGR
CANDIDATE_OUTLINE_BGR = (18, 20, 24)
CANDIDATE_LABEL_BGR = (18, 20, 24)
PANORAMA_CANDIDATE_RADIUS = HSGM_CANDIDATE_RADIUS + 2
PANORAMA_CANDIDATE_OUTLINE_RADIUS = (
    HSGM_CANDIDATE_OUTLINE_RADIUS + 2
)
PANORAMA_CANDIDATE_LABEL_SCALE = 0.34
_BEARING_BINS = 180
_RADIUS_BINS = 96
_ANALYSIS_WIDTH = 960
DEFAULT_PANORAMA_CALIBRATION = (
    Path.home() / "SuperMap" / "calibration_panorama.yaml"
)


@dataclass(frozen=True)
class PanoramaCalibration:
    """Shared Insta360 equirectangular calibration and body-to-panorama pose."""

    width: int
    height: int
    forward_column: float
    horizon_row: float
    horizontal_fov_deg: float
    vertical_fov_deg: float
    body_from_panorama: np.ndarray

    @property
    def rotation(self):
        return self.body_from_panorama[:3, :3]

    @property
    def translation(self):
        return self.body_from_panorama[:3, 3]


def panorama_calibration_path():
    return Path(
        os.getenv(
            "SCAN_PANORAMA_CALIBRATION",
            str(DEFAULT_PANORAMA_CALIBRATION),
        )
    ).expanduser()


def load_panorama_calibration(path=None):
    """Load the same calibration file used by Astra for this Go2."""
    source = (
        panorama_calibration_path()
        if path is None
        else Path(path).expanduser()
    )
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    projection = document["projection"]
    matrix = np.asarray(
        document["extrinsic"]["matrix"],
        dtype=np.float64,
    )
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("panorama extrinsic matrix must be finite 4x4")
    width = int(projection["image_width"])
    height = int(projection["image_height"])
    horizontal_fov = float(projection["horizontal_fov_deg"])
    vertical_fov = float(projection["vertical_fov_deg"])
    forward_column = float(projection["forward_column_px"])
    horizon_row = float(projection["horizon_row_px"])
    if (
        width < 16
        or height < 16
        or not 0.0 < horizontal_fov <= 360.0
        or not 0.0 < vertical_fov <= 180.0
        or not math.isfinite(forward_column)
        or not math.isfinite(horizon_row)
    ):
        raise ValueError("panorama calibration projection is invalid")
    return PanoramaCalibration(
        width=width,
        height=height,
        forward_column=forward_column,
        horizon_row=horizon_row,
        horizontal_fov_deg=horizontal_fov,
        vertical_fov_deg=vertical_fov,
        body_from_panorama=matrix,
    )


def transform_panorama_calibration(calibration, base_from_body):
    """Express the panorama calibration in the candidate ``base`` frame."""
    if calibration is None or base_from_body is None:
        return calibration
    matrix = np.asarray(base_from_body, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return calibration
    return PanoramaCalibration(
        width=calibration.width,
        height=calibration.height,
        forward_column=calibration.forward_column,
        horizon_row=calibration.horizon_row,
        horizontal_fov_deg=calibration.horizontal_fov_deg,
        vertical_fov_deg=calibration.vertical_fov_deg,
        body_from_panorama=matrix @ calibration.body_from_panorama,
    )


def panorama_alignment(calibration):
    """Return the pixel yaw alignment required by Astra's shared calibration."""
    if calibration is None:
        return {"shift_px": 0.0, "yaw_shift_deg": 0.0}
    forward = calibration.rotation.T @ np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float64,
    )
    azimuth = math.atan2(float(forward[0]), float(forward[2]))
    raw_column = (
        calibration.forward_column
        + azimuth / (2.0 * math.pi) * calibration.width
    ) % calibration.width
    half_width = calibration.width / 2.0
    shift = (
        (half_width - raw_column + half_width) % calibration.width
        - half_width
    )
    return {
        "shift_px": float(shift),
        "yaw_shift_deg": float(
            shift / calibration.width * 360.0
        ),
    }


def align_panorama_to_body_forward(image, calibration):
    """Shift an equirectangular panorama so body forward is image center.

    Astra uses the same convention: candidate projection adds ``shift_px``
    and the displayed panorama is remapped by the opposite pixel shift.  A
    boolean road mask is aligned with nearest-neighbour interpolation so it
    remains pixel-aligned with the image before VLM overlays are drawn.
    """
    if image is None or calibration is None:
        return image, panorama_alignment(calibration)
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        return image, panorama_alignment(calibration)
    height, width = array.shape[:2]
    alignment = panorama_alignment(calibration)
    calibration_width = float(max(1, int(calibration.width)))
    shift_px = (
        float(alignment["shift_px"])
        * float(width)
        / calibration_width
    )
    scaled_alignment = {
        "shift_px": shift_px,
        "yaw_shift_deg": float(
            shift_px / float(max(1, width)) * 360.0
        ),
    }
    if abs(shift_px) < 1e-6:
        return array.copy(), scaled_alignment
    columns = np.arange(width, dtype=np.float32)[None, :]
    rows = np.arange(height, dtype=np.float32)[:, None]
    map_x = np.broadcast_to(
        (columns - shift_px) % width,
        (height, width),
    ).copy()
    map_y = np.broadcast_to(rows, (height, width)).copy()
    interpolation = (
        cv2.INTER_NEAREST
        if array.ndim == 2
        else cv2.INTER_LINEAR
    )
    aligned = cv2.remap(
        array,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_WRAP,
    )
    return aligned, scaled_alignment


def project_body_points_to_panorama(
    calibration,
    points_body,
    image_width=None,
    image_height=None,
    *,
    align=True,
):
    """Project candidate-frame XYZ ground points into a panorama image."""
    if calibration is None:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
        )
    points = np.asarray(points_body, dtype=np.float64).reshape(-1, 3)
    optical = (
        points - calibration.translation[None, :]
    ) @ calibration.rotation
    x_right = optical[:, 0]
    y_down = optical[:, 1]
    z_forward = optical[:, 2]
    azimuth = np.arctan2(x_right, z_forward)
    elevation = np.arctan2(
        -y_down,
        np.hypot(x_right, z_forward),
    )
    columns = (
        calibration.forward_column
        + azimuth
        / math.radians(calibration.horizontal_fov_deg)
        * calibration.width
    )
    rows = (
        calibration.horizon_row
        - elevation
        / math.radians(calibration.vertical_fov_deg)
        * calibration.height
    )
    if align:
        columns = columns + panorama_alignment(calibration)["shift_px"]
    width = (
        calibration.width
        if image_width is None
        else int(image_width)
    )
    height = (
        calibration.height
        if image_height is None
        else int(image_height)
    )
    if width < 2 or height < 2:
        return (
            np.empty(len(points), dtype=np.float64),
            np.empty(len(points), dtype=np.float64),
            np.zeros(len(points), dtype=bool),
        )
    u_norm = (columns % calibration.width) / float(
        calibration.width
    )
    v_norm = rows / float(calibration.height)
    u = (u_norm * float(width)) % float(width)
    v = v_norm * float(height - 1)
    valid = (
        np.isfinite(u)
        & np.isfinite(v)
        & (v >= 0.0)
        & (v < float(height))
        & (
            np.hypot(x_right, np.hypot(y_down, z_forward))
            > 1e-6
        )
    )
    return u, v, valid


def panorama_pixel_to_body_ray(
    calibration,
    u_norm,
    v_norm,
    *,
    align=True,
):
    """Invert the calibrated equirectangular projection to a body-frame ray.

    The returned origin and unit direction use the same candidate/base frame
    as :func:`project_body_points_to_panorama`.  Removing the shared yaw
    alignment is essential so projecting a ground point and then intersecting
    its pixel ray with the same ground plane are exact inverses.
    """
    if calibration is None:
        return None
    try:
        u_value = float(u_norm)
        v_value = float(v_norm)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(u_value) or not math.isfinite(v_value):
        return None

    column = u_value * float(calibration.width)
    if align:
        column -= panorama_alignment(calibration)["shift_px"]
    azimuth = _wrap_angle(
        (column - float(calibration.forward_column))
        / float(calibration.width)
        * math.radians(calibration.horizontal_fov_deg)
    )
    # Equirectangular projection stores rows in image-height units; the
    # public normalized coordinates follow the same convention.
    row = v_value * float(calibration.height)
    elevation = (
        (float(calibration.horizon_row) - row)
        / float(calibration.height)
        * math.radians(calibration.vertical_fov_deg)
    )
    if not math.isfinite(elevation):
        return None

    # The optical convention in project_body_points_to_panorama uses
    # +x=right, +y=down, +z=forward and elevation measured above the horizon.
    cos_elevation = math.cos(elevation)
    ray_panorama = np.array(
        [
            math.sin(azimuth) * cos_elevation,
            -math.sin(elevation),
            math.cos(azimuth) * cos_elevation,
        ],
        dtype=np.float64,
    )
    ray_body = calibration.rotation @ ray_panorama
    norm = float(np.linalg.norm(ray_body))
    if norm <= 1e-9 or not math.isfinite(norm):
        return None
    return (
        np.asarray(calibration.translation, dtype=np.float64).copy(),
        ray_body / norm,
    )


def panorama_point_to_local_ground(
    calibration,
    u_norm,
    v_norm,
    ground_height_m,
    *,
    min_range_m=0.35,
    max_range_m=5.5,
    align=True,
):
    """Project one normalized panorama road point onto the local ground.

    This is the point equivalent of the existing box-bottom projection.  The
    camera calibration, panorama alignment, ray/ground intersection and range
    limits are shared, so projecting a ground point to the panorama and then
    resolving the selected pixel back to the floor is an exact inverse within
    calibration precision.
    """
    if calibration is None:
        return None
    try:
        u_value = float(u_norm)
        v_value = float(v_norm)
        ground_z = float(ground_height_m)
        minimum = float(min_range_m)
        maximum = float(max_range_m)
    except (TypeError, ValueError):
        return None
    if (
        not all(
            math.isfinite(value)
            for value in (
                u_value,
                v_value,
                ground_z,
                minimum,
                maximum,
            )
        )
        or not 0.0 <= u_value <= 1.0
        or not 0.0 <= v_value <= 1.0
        or minimum <= 0.0
        or maximum <= minimum
    ):
        return None
    ray = panorama_pixel_to_body_ray(
        calibration,
        u_value,
        v_value,
        align=align,
    )
    if ray is None:
        return None
    origin, direction = ray
    if float(direction[2]) >= -1e-5:
        return None
    distance_along_ray = (
        ground_z - float(origin[2])
    ) / float(direction[2])
    if (
        not math.isfinite(distance_along_ray)
        or distance_along_ray <= 0.0
        or distance_along_ray > max(maximum * 2.0, 30.0)
    ):
        return None
    point = origin + distance_along_ray * direction
    point[2] = ground_z
    horizontal_range = math.hypot(
        float(point[0]),
        float(point[1]),
    )
    if not minimum <= horizontal_range <= maximum:
        return None
    return point


def align_panorama_ground_point_with_candidates(
    calibration,
    u_norm,
    v_norm,
    ground_height_m,
    raw_local_point,
    candidates,
    *,
    min_range_m=0.35,
    max_range_m=5.5,
    anchor_bandwidth_m=2.5,
    max_anchor_residual_m=1.5,
    max_correction_m=0.9,
    min_anchor_count=1,
):
    """Refine a free panorama ground point with fused-BEV anchors.

    Each anchor is one physical ground point with both a LiDAR/fused-BEV
    position and its calibrated panorama projection.  Re-projecting that
    anchor through the same ground-plane model exposes the current mapping
    residual.  The residual field is interpolated around the free click and
    applied to its raw ground intersection.

    Anchors are only evidence for the mapping.  The selected point is never
    replaced by a candidate position, and corrections are bounded so an
    unusually bad anchor cannot move the goal arbitrarily.
    """
    try:
        raw = np.asarray(raw_local_point, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raw = np.empty((0,), dtype=np.float64)
    raw_xy = (
        raw[:2].copy()
        if raw.shape[0] >= 2 and np.isfinite(raw[:2]).all()
        else np.empty((0, 2), dtype=np.float64)
    )
    debug = {
        "method": "fused_local_bev_anchor_residual_idw",
        "enabled": True,
        "candidate_count": len(candidates or []),
        "valid_anchor_count": 0,
        "used_anchor_count": 0,
        "rejected_anchor_count": 0,
        "used_candidate_ids": [],
        "raw_local_xy": (
            [round(float(value), 4) for value in raw_xy]
            if raw_xy.shape == (2,)
            else []
        ),
        "corrected_local_xy": [],
        "correction_xy_m": [0.0, 0.0],
        "correction_m": 0.0,
        "anchor_bandwidth_m": float(anchor_bandwidth_m),
        "max_anchor_residual_m": float(max_anchor_residual_m),
        "max_correction_m": float(max_correction_m),
        "reason": "",
    }
    if (
        calibration is None
        or raw_xy.shape != (2,)
        or not math.isfinite(float(ground_height_m))
        or float(min_range_m) <= 0.0
        or float(max_range_m) <= float(min_range_m)
        or float(anchor_bandwidth_m) <= 0.0
        or float(max_anchor_residual_m) < 0.0
        or float(max_correction_m) < 0.0
        or int(min_anchor_count) <= 0
    ):
        if raw_xy.shape == (2,):
            debug["corrected_local_xy"] = debug["raw_local_xy"]
        debug["reason"] = "alignment_inputs_invalid"
        return (
            raw_xy if raw_xy.shape == (2,) else np.zeros(2, dtype=np.float64),
            debug,
        )

    accepted = []
    used_ids = set()
    bandwidth = float(anchor_bandwidth_m)
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            debug["rejected_anchor_count"] += 1
            continue
        # Only candidates generated from the current LiDAR/local-BEV fusion
        # are reliable metric anchors.  Visual-only fallback points are not.
        if candidate.get("candidate_source") != "astra_kmeans":
            debug["rejected_anchor_count"] += 1
            continue
        candidate_id = candidate.get("id")
        try:
            candidate_key = (
                ("id", int(candidate_id))
                if candidate_id is not None
                else (
                    "point",
                    round(float(candidate["forward_m"]), 3),
                    round(float(candidate["left_m"]), 3),
                )
            )
            forward = float(candidate["forward_m"])
            left = float(candidate["left_m"])
            anchor_u = float(candidate["panorama_x"])
            anchor_v = float(candidate["panorama_y"])
        except (KeyError, TypeError, ValueError):
            debug["rejected_anchor_count"] += 1
            continue
        anchor_xy = np.array([forward, left], dtype=np.float64)
        anchor_range = math.hypot(forward, left)
        if (
            candidate_key in used_ids
            or not np.isfinite(anchor_xy).all()
            or not math.isfinite(anchor_u)
            or not math.isfinite(anchor_v)
            or not 0.0 <= anchor_u <= 1.0
            or not 0.0 <= anchor_v <= 1.0
            or not float(min_range_m)
            <= anchor_range
            <= float(max_range_m)
        ):
            debug["rejected_anchor_count"] += 1
            continue
        used_ids.add(candidate_key)
        mapped_anchor = panorama_point_to_local_ground(
            calibration,
            anchor_u,
            anchor_v,
            ground_height_m,
            min_range_m=min_range_m,
            max_range_m=max_range_m,
        )
        if mapped_anchor is None:
            debug["rejected_anchor_count"] += 1
            continue
        debug["valid_anchor_count"] += 1
        residual = anchor_xy - mapped_anchor[:2]
        residual_norm = float(np.linalg.norm(residual))
        if (
            not math.isfinite(residual_norm)
            or residual_norm > float(max_anchor_residual_m)
        ):
            debug["rejected_anchor_count"] += 1
            continue

        distance_m = float(np.linalg.norm(anchor_xy - raw_xy))
        weight = math.exp(
            -0.5 * (distance_m / bandwidth) ** 2
        )
        try:
            confidence = float(
                candidate.get("fusion_confidence", 1.0)
            )
        except (TypeError, ValueError):
            confidence = 0.0
        if not math.isfinite(confidence):
            confidence = 0.0
        weight *= 0.5 + 0.5 * min(1.0, max(0.0, confidence))
        if weight < 1e-3:
            continue
        accepted.append(
            (
                residual,
                weight,
                {
                    "id": candidate_id,
                    "distance_m": round(distance_m, 4),
                    "residual_xy_m": [
                        round(float(value), 4)
                        for value in residual
                    ],
                    "residual_m": round(residual_norm, 4),
                    "weight": round(weight, 5),
                },
            )
        )

    corrected = raw_xy.copy()
    if len(accepted) < int(min_anchor_count):
        debug["corrected_local_xy"] = debug["raw_local_xy"]
        debug["reason"] = "insufficient_fused_candidate_anchors"
        return corrected, debug

    total_weight = sum(item[1] for item in accepted)
    correction = sum(
        (item[0] * item[1] for item in accepted),
        np.zeros(2, dtype=np.float64),
    ) / total_weight
    correction_norm = float(np.linalg.norm(correction))
    correction_limit = float(max_correction_m)
    clamped = bool(
        correction_norm > correction_limit and correction_norm > 1e-9
    )
    if clamped:
        correction *= correction_limit / correction_norm
        correction_norm = correction_limit
    corrected = raw_xy + correction
    debug.update(
        {
            "used_anchor_count": len(accepted),
            "used_candidate_ids": [
                item[2]["id"]
                for item in accepted
                if item[2]["id"] is not None
            ],
            "anchors": [item[2] for item in accepted],
            "corrected_local_xy": [
                round(float(value), 4) for value in corrected
            ],
            "correction_xy_m": [
                round(float(value), 4) for value in correction
            ],
            "correction_m": round(correction_norm, 4),
            "correction_clamped": clamped,
            "reason": (
                "candidate_alignment_clamped"
                if clamped
                else "aligned_with_fused_candidates"
            ),
        }
    )
    return corrected, debug


def panorama_road_mask_to_local_points(
    road_mask,
    calibration,
    ground_height_m,
    *,
    min_range_m=0.35,
    max_range_m=10.0,
    sample_width=320,
):
    """Project marked panorama road pixels onto the local ground plane.

    The calibration must be expressed in the same frame as ``road_mask``'s
    camera rays and ``ground_height_m``.  Every sampled road pixel is
    converted to a calibrated equirectangular ray and intersected with the
    horizontal ground plane.  Upward rays and intersections beyond the
    requested range are rejected.
    """
    summary = {
        "projection_model": "calibrated_equirectangular_ground",
        "input_road_pixels": 0,
        "sample_road_pixels": 0,
        "mapped_points": 0,
        "rejected_upward": 0,
        "rejected_out_of_range": 0,
        "ground_z_m": None,
        "range_m": [float(min_range_m), float(max_range_m)],
    }
    if (
        road_mask is None
        or calibration is None
        or not isinstance(road_mask, np.ndarray)
    ):
        summary["reason"] = "road_mask_or_calibration_unavailable"
        return np.empty((0, 3), dtype=np.float64), summary
    mask = np.asarray(road_mask, dtype=bool)
    if (
        mask.ndim != 2
        or mask.shape[0] < 16
        or mask.shape[1] < 16
    ):
        summary["reason"] = "invalid_road_mask"
        return np.empty((0, 3), dtype=np.float64), summary
    try:
        ground_z = float(ground_height_m)
        minimum = float(min_range_m)
        maximum = float(max_range_m)
        desired_width = int(sample_width)
    except (TypeError, ValueError):
        summary["reason"] = "invalid_projection_parameters"
        return np.empty((0, 3), dtype=np.float64), summary
    if (
        not math.isfinite(ground_z)
        or not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum <= 0.0
        or maximum <= minimum
        or desired_width < 16
    ):
        summary["reason"] = "invalid_projection_parameters"
        return np.empty((0, 3), dtype=np.float64), summary

    height, width = mask.shape
    summary["input_road_pixels"] = int(np.count_nonzero(mask))
    if summary["input_road_pixels"] == 0:
        summary["reason"] = "empty_road_mask"
        return np.empty((0, 3), dtype=np.float64), summary
    scale = min(1.0, float(desired_width) / float(width))
    sample_width_px = max(16, int(round(width * scale)))
    sample_height_px = max(
        16,
        int(round(height * scale)),
    )
    sampled = cv2.resize(
        mask.astype(np.uint8),
        (sample_width_px, sample_height_px),
        interpolation=cv2.INTER_NEAREST,
    )
    kernel3 = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3),
    )
    sampled = cv2.morphologyEx(sampled, cv2.MORPH_CLOSE, kernel3)
    sampled = cv2.morphologyEx(sampled, cv2.MORPH_OPEN, kernel3)
    rows, columns = np.nonzero(sampled)
    summary["sample_road_pixels"] = int(len(rows))
    summary["ground_z_m"] = round(ground_z, 4)
    if not len(rows):
        summary["reason"] = "road_pixels_removed_by_smoothing"
        return np.empty((0, 3), dtype=np.float64), summary

    u_norm = (columns.astype(np.float64) + 0.5) / float(
        sample_width_px
    )
    v_norm = (rows.astype(np.float64) + 0.5) / float(
        sample_height_px
    )
    alignment = panorama_alignment(calibration)
    panorama_column = (
        u_norm * float(calibration.width)
        - float(alignment["shift_px"])
    )
    azimuth = (
        (
            panorama_column
            - float(calibration.forward_column)
        )
        / float(calibration.width)
        * math.radians(float(calibration.horizontal_fov_deg))
    )
    azimuth = (azimuth + math.pi) % (2.0 * math.pi) - math.pi
    panorama_row = v_norm * float(calibration.height)
    elevation = (
        (
            float(calibration.horizon_row)
            - panorama_row
        )
        / float(calibration.height)
        * math.radians(float(calibration.vertical_fov_deg))
    )
    cos_elevation = np.cos(elevation)
    rays_panorama = np.column_stack(
        (
            np.sin(azimuth) * cos_elevation,
            -np.sin(elevation),
            np.cos(azimuth) * cos_elevation,
        )
    )
    rays_local = (
        rays_panorama @ np.asarray(
            calibration.rotation,
            dtype=np.float64,
        ).T
    )
    origin = np.asarray(
        calibration.translation,
        dtype=np.float64,
    )
    vertical_delta = float(ground_z - origin[2])
    downward = -rays_local[:, 2]
    downward_valid = downward > 1e-5
    summary["rejected_upward"] = int(
        len(downward_valid) - np.count_nonzero(downward_valid)
    )
    if vertical_delta >= 0.0 or not np.any(downward_valid):
        summary["reason"] = "no_downward_ground_ray"
        return np.empty((0, 3), dtype=np.float64), summary

    indices = np.flatnonzero(downward_valid)
    distance = vertical_delta / (downward[indices] * -1.0)
    candidates = (
        origin[None, :]
        + distance[:, None] * rays_local[indices]
    )
    horizontal_range = distance * np.hypot(
        rays_local[indices, 0],
        rays_local[indices, 1],
    )
    in_range = (
        (distance > 0.0)
        & (horizontal_range >= minimum)
        & (horizontal_range <= maximum)
    )
    summary["rejected_out_of_range"] = int(
        len(indices) - np.count_nonzero(in_range)
    )
    points = candidates[in_range]
    if not len(points):
        summary["reason"] = "no_point_inside_range"
        return np.empty((0, 3), dtype=np.float64), summary
    summary["mapped_points"] = int(len(points))
    summary["reason"] = ""
    return points, summary


def rasterize_panorama_road_points_to_geometric_mask(
    points_local,
    geometric_meta,
    *,
    grid_size=320,
):
    """Rasterize local ground points into the global geometric-map grid."""
    summary = {
        "input_points": 0,
        "points_in_map": 0,
        "coverage_ratio": 0.0,
        "grid_size": int(grid_size),
        "reason": "",
    }
    if not isinstance(geometric_meta, dict):
        summary["reason"] = "geometric_meta_unavailable"
        return np.zeros((max(1, int(grid_size)),) * 2, dtype=bool), summary
    size = max(32, min(1024, int(grid_size)))
    empty = np.zeros((size, size), dtype=bool)
    summary["grid_size"] = size
    points = np.asarray(points_local, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] < 3
        or not len(points)
    ):
        summary["reason"] = "no_local_points"
        return empty, summary
    summary["input_points"] = int(len(points))
    try:
        robot_x = float(geometric_meta["robot_x"])
        robot_y = float(geometric_meta["robot_y"])
        robot_yaw = float(geometric_meta.get("robot_yaw", 0.0))
        center_x = float(geometric_meta["center_x"])
        center_y = float(geometric_meta["center_y"])
        view_range = float(geometric_meta["view_range_m"])
    except (KeyError, TypeError, ValueError):
        summary["reason"] = "invalid_geometric_meta"
        return empty, summary
    if not (
        math.isfinite(robot_x)
        and math.isfinite(robot_y)
        and math.isfinite(robot_yaw)
        and math.isfinite(center_x)
        and math.isfinite(center_y)
        and math.isfinite(view_range)
        and view_range > 0.0
    ):
        summary["reason"] = "invalid_geometric_meta"
        return empty, summary

    finite = np.isfinite(points[:, :3]).all(axis=1)
    local = points[finite, :3]
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
    world_x = (
        robot_x
        + cos_yaw * local[:, 0]
        - sin_yaw * local[:, 1]
    )
    world_y = (
        robot_y
        + sin_yaw * local[:, 0]
        + cos_yaw * local[:, 1]
    )
    normalized_x = 0.5 + (world_x - center_x) / view_range
    normalized_y = 0.5 - (world_y - center_y) / view_range
    in_map = (
        (normalized_x >= 0.0)
        & (normalized_x <= 1.0)
        & (normalized_y >= 0.0)
        & (normalized_y <= 1.0)
    )
    if not np.any(in_map):
        summary["reason"] = "no_projected_point_inside_geometry_map"
        return empty, summary
    columns = np.rint(
        normalized_x[in_map] * float(size - 1)
    ).astype(np.int32)
    rows = np.rint(
        normalized_y[in_map] * float(size - 1)
    ).astype(np.int32)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[rows, columns] = 1
    mask = cv2.dilate(
        mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    result = mask > 0
    summary["points_in_map"] = int(np.count_nonzero(in_map))
    summary["coverage_ratio"] = round(
        float(np.count_nonzero(result))
        / float(size * size),
        6,
    )
    if not np.any(result):
        summary["reason"] = "projected_points_removed_by_smoothing"
    return result, summary


def panorama_bbox_to_local_ground(
    calibration,
    bbox_norm,
    ground_height_m,
    *,
    min_range_m=0.25,
    max_range_m=15.0,
    align=True,
):
    """Map the bottom-centre of a panorama target box onto the local floor.

    A standing object's bottom centre is the best monocular estimate of where
    its footprint touches the ground.  The returned XYZ is in the same local
    candidate/base frame used by the panorama calibration and ground plane.
    """
    if calibration is None:
        return None
    try:
        left, top, right, bottom = (
            float(value) for value in bbox_norm
        )
        ground_z = float(ground_height_m)
        minimum = float(min_range_m)
        maximum = float(max_range_m)
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (
            left,
            top,
            right,
            bottom,
            ground_z,
            minimum,
            maximum,
        )
    ):
        return None
    if right <= left or bottom <= top or minimum <= 0.0:
        return None

    ray = panorama_pixel_to_body_ray(
        calibration,
        0.5 * (left + right),
        bottom,
        align=align,
    )
    if ray is None:
        return None
    origin, direction = ray
    # A horizontal or upward ray has no reliable floor intersection.
    if float(direction[2]) >= -1e-5:
        return None
    distance_along_ray = (
        ground_z - float(origin[2])
    ) / float(direction[2])
    if (
        not math.isfinite(distance_along_ray)
        or distance_along_ray <= 0.0
        or distance_along_ray > max(maximum * 2.0, 30.0)
    ):
        return None
    point = origin + distance_along_ray * direction
    point[2] = ground_z
    horizontal_range = math.hypot(
        float(point[0]),
        float(point[1]),
    )
    if not minimum <= horizontal_range <= maximum:
        return None
    return point


def estimate_panorama_bbox_lidar_range(
    calibration,
    bbox_norm,
    points,
    image_width,
    image_height,
    *,
    min_range_m=0.25,
    max_range_m=15.0,
    bin_size_m=0.25,
):
    """Estimate target-to-robot range from LiDAR points inside a panorama box.

    This measures the visible support/object surface in the same image-space
    box instead of intersecting the box bottom with the floor.  The latter is
    systematically wrong for bottles, dishes and other objects on desks or
    tables because the ray continues behind the elevated support surface.
    """
    if calibration is None:
        return None
    try:
        left, top, right, bottom = (
            float(value) for value in bbox_norm
        )
        width = int(image_width)
        height = int(image_height)
        minimum = float(min_range_m)
        maximum = float(max_range_m)
        bin_size = float(bin_size_m)
    except (TypeError, ValueError):
        return None
    if (
        width < 2
        or height < 2
        or not all(
            math.isfinite(value)
            for value in (
                left,
                top,
                right,
                bottom,
                minimum,
                maximum,
                bin_size,
            )
        )
        or right <= left
        or bottom <= top
        or minimum < 0.0
        or maximum <= minimum
        or bin_size <= 0.0
    ):
        return None
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(cloud).all(axis=1)
    cloud = cloud[finite]
    if cloud.shape[0] < 2:
        return None
    ranges = np.hypot(cloud[:, 0], cloud[:, 1])
    usable = (ranges >= minimum) & (ranges <= maximum)
    if not np.any(usable):
        return None
    cloud = cloud[usable]
    ranges = ranges[usable]
    columns, rows, valid = project_body_points_to_panorama(
        calibration,
        cloud,
        width,
        height,
    )
    if not np.any(valid):
        return None
    u_norm = columns / float(width)
    v_norm = rows / float(height)
    box_width = right - left
    box_height = bottom - top
    margin_u = max(0.002, min(0.010, box_width * 0.12))
    margin_v = max(0.004, min(0.015, box_height * 0.10))
    inside = (
        valid
        & (u_norm >= max(0.0, left - margin_u))
        & (u_norm <= min(1.0, right + margin_u))
        & (v_norm >= max(0.0, top - margin_v))
        & (v_norm <= min(1.0, bottom + margin_v))
    )
    inside_ranges = ranges[inside]
    if inside_ranges.size < 2:
        return None

    # A panorama box can contain both the visible target/support surface and
    # farther scenery.  Keep the nearest sufficiently supported range cluster;
    # isolated one-point returns are ignored as noise.
    bin_indices = np.floor(
        inside_ranges / bin_size
    ).astype(np.int64)
    max_bin = int(bin_indices.max())
    counts = np.bincount(
        bin_indices,
        minlength=max_bin + 1,
    )
    smoothed = counts.copy()
    smoothed[1:] += counts[:-1]
    smoothed[:-1] += counts[1:]
    support_threshold = max(
        2,
        int(math.ceil(0.20 * inside_ranges.size)),
    )
    supported = np.flatnonzero(
        smoothed >= support_threshold
    )
    if supported.size:
        selected_bin = int(supported[0])
    else:
        selected_bin = int(np.argmax(smoothed))
    center = (selected_bin + 0.5) * bin_size
    cluster = inside_ranges[
        np.abs(inside_ranges - center)
        <= max(0.35, bin_size * 1.5)
    ]
    if cluster.size < 2:
        return None
    distance = float(np.median(cluster))
    return {
        "distance_m": round(distance, 3),
        "source": "lidar_panorama_bbox",
        "point_count": int(inside_ranges.size),
        "cluster_point_count": int(cluster.size),
        "min_cluster_m": round(
            float(np.percentile(cluster, 10)),
            3,
        ),
        "max_cluster_m": round(
            float(np.percentile(cluster, 90)),
            3,
        ),
    }


def panorama_bbox_to_local_at_range(
    calibration,
    bbox_norm,
    horizontal_range_m,
    ground_height_m,
    *,
    align=True,
):
    """Place a boxed target on its observed bearing at a known range.

    For distant targets whose range comes from LiDAR or the VLM estimate,
    this avoids the elevated-support error of intersecting the box-bottom
    ray with the floor.  The returned point is the target footprint projected
    onto the ground below it.
    """
    if calibration is None:
        return None
    try:
        left, top, right, bottom = (
            float(value) for value in bbox_norm
        )
        target_range = float(horizontal_range_m)
        ground_z = float(ground_height_m)
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (
            left,
            top,
            right,
            bottom,
            target_range,
            ground_z,
        )
    ) or right <= left or bottom <= top or target_range <= 0.0:
        return None
    ray = panorama_pixel_to_body_ray(
        calibration,
        0.5 * (left + right),
        bottom,
        align=align,
    )
    if ray is None:
        return None
    origin, direction = ray
    horizontal_squared = float(
        direction[0] ** 2 + direction[1] ** 2
    )
    if horizontal_squared <= 1e-9:
        return None
    linear = 2.0 * float(
        origin[0] * direction[0]
        + origin[1] * direction[1]
    )
    constant = float(
        origin[0] ** 2
        + origin[1] ** 2
        - target_range ** 2
    )
    discriminant = linear ** 2 - 4.0 * horizontal_squared * constant
    if discriminant < -1e-9:
        return None
    along_ray = (
        -linear
        + math.sqrt(max(0.0, discriminant))
    ) / (2.0 * horizontal_squared)
    if along_ray <= 0.0:
        return None
    point = origin + along_ray * direction
    point[2] = ground_z
    return point


def _wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _resize_for_analysis(image):
    height, width = image.shape[:2]
    if width <= _ANALYSIS_WIDTH:
        return image
    scale = float(_ANALYSIS_WIDTH) / float(width)
    return cv2.resize(
        image,
        (
            _ANALYSIS_WIDTH,
            max(1, int(round(height * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )


def _image_features(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.hypot(gx, gy)
    mean = cv2.boxFilter(gray, -1, (9, 9))
    mean_square = cv2.boxFilter(gray * gray, -1, (9, 9))
    texture = np.sqrt(np.maximum(0.0, mean_square - mean * mean))
    return lab, texture, gradient


def _polar_sample_grid(
    shape,
    camera_height_m,
    horizon_fraction,
):
    height, width = shape[:2]
    image_bearings = np.linspace(
        math.pi,
        -math.pi,
        _BEARING_BINS,
        endpoint=False,
    )
    u_norm = (0.5 - image_bearings / (2.0 * math.pi)) % 1.0
    x = np.rint(u_norm * float(width - 1)).astype(np.int32)
    return image_bearings, x


def _polar_y(
    shape,
    radii,
    camera_height_m,
    horizon_fraction,
):
    height = int(shape[0])
    v_norm = (
        float(horizon_fraction)
        + np.arctan(float(camera_height_m) / radii) / math.pi
    )
    return np.clip(
        np.rint(v_norm * float(height - 1)).astype(np.int32),
        int(horizon_fraction * float(height - 1)),
        height - 1,
    )


def _estimate_ground_reference(
    luminance,
    a_channel,
    b_channel,
    texture,
    gradient,
    radii,
    lab,
    polar_x,
    horizon_fraction,
):
    """Estimate a floor appearance while rejecting vertical surface modes."""
    near = (
        (radii >= 0.65)
        & (radii <= min(2.6, float(radii[-1])))
    )
    low = luminance[near].reshape(-1)
    a_value = a_channel[near].reshape(-1)
    b_value = b_channel[near].reshape(-1)
    texture_value = texture[near].reshape(-1)
    gradient_value = gradient[near].reshape(-1)
    bearing = np.broadcast_to(
        np.arange(_BEARING_BINS, dtype=np.int32)[None, :],
        luminance[near].shape,
    ).reshape(-1)
    plausible = (
        (low > 55.0)
        & (texture_value < 28.0)
        & (gradient_value < 90.0)
    )
    if np.count_nonzero(plausible) < 32:
        return None

    low = low[plausible]
    a_value = a_value[plausible]
    b_value = b_value[plausible]
    bearing = bearing[plausible]
    texture_value = texture_value[plausible]
    gradient_value = gradient_value[plausible]

    # The floor is normally the broad, light, near-neutral low-texture mode.
    # Preferring low chroma prevents large tinted glass surfaces from becoming
    # the floor reference while still allowing luminance and floor texture to
    # vary with shadows and reflections.
    a_bin = np.floor(a_value / 4.0).astype(np.int32)
    b_bin = np.floor(b_value / 4.0).astype(np.int32)
    packed = a_bin * 64 + b_bin
    unique, inverse, counts = np.unique(
        packed,
        return_inverse=True,
        return_counts=True,
    )
    median_luminance = (
        np.bincount(inverse, weights=low) / counts
    )
    center_a = (unique // 64).astype(np.float32) * 4.0 + 2.0
    center_b = (unique % 64).astype(np.float32) * 4.0 + 2.0
    chroma = np.hypot(center_a - 128.0, center_b - 128.0)
    base_score = (
        counts.astype(np.float32)
        * np.exp(-chroma / 4.0)
        * (0.45 + median_luminance / 255.0)
    )

    # Compare each ground-band color mode with the vertical strip above the
    # horizon at the same bearing.  A glass wall, column, or painted partition
    # continues above the horizon with nearly the same hue; a true floor
    # appearance does not remain a single vertical surface.
    height = int(lab.shape[0])
    horizon_y = int(
        round(float(horizon_fraction) * float(height - 1))
    )
    above_top = max(
        0,
        horizon_y - max(3, int(round(0.18 * float(height)))),
    )
    above_bottom = min(
        height,
        max(
            above_top + 1,
            horizon_y - max(1, int(round(0.02 * float(height)))),
        ),
    )
    above_ab = np.asarray(
        [
            np.median(
                lab[above_top:above_bottom, x_value, 1:3],
                axis=0,
            )
            for x_value in polar_x
        ],
        dtype=np.float32,
    )
    vertical_fraction = np.zeros(len(unique), dtype=np.float32)
    for index in range(len(unique)):
        selected_bearings = np.unique(
            bearing[inverse == index]
        )
        above = above_ab[selected_bearings]
        vertical_fraction[index] = float(
            np.mean(
                np.hypot(
                    above[:, 0] - center_a[index],
                    above[:, 1] - center_b[index],
                )
                < 4.0
            )
        )
    score = base_score * np.maximum(
        0.05,
        1.0 - vertical_fraction,
    )
    # A large white wall can share its colour mode with the pale floor and
    # make the single highest-scoring cluster look vertical.  Rejecting the
    # entire panorama in that case left local BEV fusion without visual
    # evidence indefinitely.  Keep the vertical-surface safeguard, but choose
    # the best non-vertical mode instead of requiring the very first mode to
    # pass.
    eligible = np.flatnonzero(vertical_fraction <= 0.75)
    if eligible.size == 0:
        return None
    best = int(
        eligible[
            np.argmax(score[eligible])
        ]
    )
    selected = inverse == best
    return {
        "luminance": float(np.median(low[selected])),
        "a": float(np.median(a_value[selected])),
        "b": float(np.median(b_value[selected])),
        "texture": float(np.median(texture_value[selected])),
        "gradient": float(np.median(gradient_value[selected])),
    }


def _ground_like_mask(
    luminance,
    a_channel,
    b_channel,
    texture,
    gradient,
    reference,
):
    luminance_low = max(
        45.0,
        reference["luminance"] - 85.0,
    )
    luminance_high = min(
        245.0,
        reference["luminance"] + 65.0,
    )
    texture_limit = min(
        24.0,
        max(14.0, reference["texture"] * 2.0 + 6.0),
    )
    gradient_limit = min(
        90.0,
        max(35.0, reference["gradient"] * 3.0 + 12.0),
    )
    return (
        (luminance > luminance_low)
        & (luminance < luminance_high)
        & (np.abs(a_channel - reference["a"]) < 2.5)
        & (np.abs(b_channel - reference["b"]) < 10.0)
        & (texture < texture_limit)
        & (gradient < gradient_limit)
    )


def _vertical_obstacle_mask(
    lab,
    x,
    y,
    horizon_fraction,
):
    """Detect smooth vertical surfaces that pass through the horizon.

    A wall, column, or frosted glass face can have a floor-like RGB value.
    Its main geometric difference from a ground return is that the same
    colour and brightness continue in a vertical strip above the horizon.
    A floor point in front of a different or brighter background does not.
    """
    height = int(lab.shape[0])
    horizon_y = int(
        round(float(horizon_fraction) * float(height - 1))
    )
    above_top = max(
        0,
        horizon_y - max(3, int(round(0.18 * float(height)))),
    )
    above_bottom = min(
        height,
        max(
            above_top + 1,
            horizon_y - max(1, int(round(0.02 * float(height)))),
        ),
    )
    above = np.median(
        lab[above_top:above_bottom, :, :],
        axis=0,
    )
    cell = cv2.boxFilter(
        lab,
        -1,
        (5, 5),
    )
    cell_luminance = cell[y[:, None], x[None, :], 0]
    cell_a = cell[y[:, None], x[None, :], 1]
    cell_b = cell[y[:, None], x[None, :], 2]
    above_selected = above[x, :]
    chroma_distance = np.hypot(
        above_selected[None, :, 1] - cell_a,
        above_selected[None, :, 2] - cell_b,
    )
    luminance_distance = np.abs(
        above_selected[None, :, 0] - cell_luminance
    )
    return (
        (chroma_distance < 3.5)
        & (luminance_distance < 28.0)
    )


def _ground_support(ground_like):
    padded = np.pad(
        ground_like.astype(np.float32),
        ((0, 0), (4, 4)),
        mode="wrap",
    )
    return cv2.boxFilter(
        padded,
        -1,
        (5, 7),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )[:, 4:-4]


def _reachable_ground_profile(
    ground_like,
    support,
    radii,
    max_range_m,
):
    good = support > 0.52
    scan_start_index = 0
    end_index = min(
        int(len(radii) - 1),
        int(np.searchsorted(radii, max_range_m)),
    )
    if end_index <= scan_start_index:
        return None

    radius_step = float(radii[1] - radii[0])
    allowed_gap = max(1, int(round(0.04 / radius_step)))
    reachable = np.zeros(_BEARING_BINS, dtype=np.float32)
    mean_support = np.zeros(_BEARING_BINS, dtype=np.float32)
    for bearing_index in range(_BEARING_BINS):
        # Start from a real near-ground observation.  A lone bright patch on
        # a glass/wall surface farther away must not bridge an occluded start.
        if (
            np.count_nonzero(
                ground_like[
                    scan_start_index : scan_start_index + 5,
                    bearing_index,
                ]
            )
            < 4
        ):
            continue
        final_good = scan_start_index
        missing = 0
        for radius_index in range(
            scan_start_index,
            end_index + 1,
        ):
            if good[radius_index, bearing_index]:
                final_good = radius_index
                missing = 0
            else:
                missing += 1
                if missing > allowed_gap:
                    break
        reachable[bearing_index] = radii[final_good]
        mean_support[bearing_index] = float(
            support[
                scan_start_index : final_good + 1,
                bearing_index,
            ].mean()
        )
    return reachable, mean_support


def _panorama_ground_analysis(
    image,
    *,
    max_range_m,
    camera_height_m,
    horizon_fraction,
):
    image = _resize_for_analysis(image)
    lab, texture_map, gradient_map = _image_features(image)

    # Start the ray close to the robot so that a wall/glass base closer than
    # the minimum candidate distance still blocks the ray instead of being
    # skipped.
    radius_start = 0.50
    radius_end = max(
        max_range_m + 0.15,
        2.6,
    )
    radii = np.linspace(
        radius_start,
        radius_end,
        _RADIUS_BINS,
    )
    image_bearings, x = _polar_sample_grid(
        image.shape,
        camera_height_m,
        horizon_fraction,
    )
    y = _polar_y(
        image.shape,
        radii,
        camera_height_m,
        horizon_fraction,
    )

    luminance = lab[y[:, None], x[None, :], 0]
    a_channel = lab[y[:, None], x[None, :], 1]
    b_channel = lab[y[:, None], x[None, :], 2]
    texture = texture_map[y[:, None], x[None, :]]
    gradient = gradient_map[y[:, None], x[None, :]]

    reference = _estimate_ground_reference(
        luminance,
        a_channel,
        b_channel,
        texture,
        gradient,
        radii,
        lab,
        x,
        horizon_fraction,
    )
    if reference is None:
        return None
    ground_like = _ground_like_mask(
        luminance,
        a_channel,
        b_channel,
        texture,
        gradient,
        reference,
    )
    ground_like &= ~_vertical_obstacle_mask(
        lab,
        x,
        y,
        horizon_fraction,
    )
    support = _ground_support(ground_like)
    reach_profile = _reachable_ground_profile(
        ground_like,
        support,
        radii,
        max_range_m,
    )
    if reach_profile is None:
        return None
    reachable, mean_support = reach_profile
    return {
        "image": image,
        "radii": radii,
        "image_bearings": image_bearings,
        "reachable": reachable,
        "mean_support": mean_support,
        "ground_like": ground_like,
        "support": support,
    }


def panorama_ground_evidence(
    image,
    *,
    max_range_m=2.95,
    camera_height_m=0.45,
    horizon_fraction=0.5,
):
    """Return calibrated RGB ground visibility along panoramic bearings.

    This is the visual evidence used by the current-frame local BEV fusion.
    ``reachable`` is the farthest continuously visible floor distance for
    every bearing.  It is evidence of traversable-looking pixels, not a hard
    obstacle map: a low texture or lighting change can hide real floor, so
    callers must not convert "no visual ground" into a geometric obstacle.
    """
    if (
        image is None
        or image.ndim != 3
        or image.shape[0] < 16
        or image.shape[1] < 16
        or not math.isfinite(float(max_range_m))
        or max_range_m <= 0.0
        or not math.isfinite(float(camera_height_m))
        or camera_height_m <= 0.0
        or not math.isfinite(float(horizon_fraction))
        or not 0.1 <= horizon_fraction <= 0.9
    ):
        return None
    return _panorama_ground_analysis(
        image,
        max_range_m=float(max_range_m),
        camera_height_m=float(camera_height_m),
        horizon_fraction=float(horizon_fraction),
    )


def _circular_intervals(mask, close_gap_bins):
    size = int(mask.shape[0])
    if not np.any(mask):
        return []
    if np.all(mask):
        return [np.arange(size, dtype=np.int32)]

    closed = mask.copy()
    for index in range(size):
        if closed[index]:
            continue
        for gap in range(1, close_gap_bins + 1):
            if (
                mask[(index - gap) % size]
                and mask[(index + gap) % size]
            ):
                closed[index] = True
                break
    if np.all(closed):
        return [np.arange(size, dtype=np.int32)]

    intervals = []
    starts = np.where(closed & ~np.roll(closed, 1))[0]
    for start in starts.tolist():
        indices = []
        index = int(start)
        while bool(closed[index]):
            indices.append(index)
            index = (index + 1) % size
            if index == int(start):
                break
        if indices:
            intervals.append(np.asarray(indices, dtype=np.int32))
    return intervals


def _circular_bearing_mean(
    indices,
    image_bearings,
):
    selected = image_bearings[indices]
    return math.atan2(
        float(np.sin(selected).mean()),
        float(np.cos(selected).mean()),
    )


def build_panorama_candidates(
    image,
    *,
    min_range_m=0.35,
    max_range_m=2.95,
    max_candidates=12,
    visual_margin_m=0.18,
    min_region_width_deg=8.0,
    max_region_width_deg=60.0,
    min_spacing_m=0.60,
    camera_height_m=0.45,
    horizon_fraction=0.5,
    forward_offset_deg=0.0,
    calibration=None,
    ground_height_m=None,
):
    """Return one representative point for each visible ground region.

    ``image`` is an equirectangular RGB panorama.  No BEV, LiDAR, semantic,
    or robot-pose input is used to decide whether a direction is walkable.
    """
    values = (
        min_range_m,
        max_range_m,
        visual_margin_m,
        min_region_width_deg,
        max_region_width_deg,
        min_spacing_m,
        camera_height_m,
        horizon_fraction,
        forward_offset_deg,
    )
    if (
        image is None
        or image.ndim != 3
        or image.shape[0] < 16
        or image.shape[1] < 16
        or max_candidates <= 0
        or any(not math.isfinite(float(value)) for value in values)
        or min_range_m <= 0.0
        or max_range_m <= min_range_m
        or visual_margin_m < 0.0
        or min_region_width_deg <= 0.0
        or max_region_width_deg < min_region_width_deg
        or min_spacing_m < 0.0
        or camera_height_m <= 0.0
        or not 0.1 <= horizon_fraction <= 0.9
    ):
        return []

    analysis = _panorama_ground_analysis(
        image,
        max_range_m=max_range_m,
        camera_height_m=camera_height_m,
        horizon_fraction=horizon_fraction,
    )
    if analysis is None:
        return []
    image = analysis["image"]
    height, width = image.shape[:2]
    radii = analysis["radii"]
    image_bearings = analysis["image_bearings"]
    reachable = analysis["reachable"]
    mean_support = analysis["mean_support"]
    ground_like = analysis["ground_like"]
    support = analysis["support"]
    start_index = int(np.searchsorted(radii, min_range_m))
    if int(np.searchsorted(radii, max_range_m)) <= start_index:
        return []

    valid = reachable >= min_range_m + visual_margin_m
    bearing_step_deg = 360.0 / float(_BEARING_BINS)
    close_bins = max(1, int(round(4.0 / bearing_step_deg)))
    intervals = _circular_intervals(valid, close_bins)
    min_region_bins = max(
        1,
        int(math.ceil(min_region_width_deg / bearing_step_deg)),
    )
    max_region_bins = max(
        min_region_bins,
        int(math.floor(max_region_width_deg / bearing_step_deg)),
    )
    offset_rad = math.radians(float(forward_offset_deg))
    desired_radius = min(max_range_m, 3.2)

    proposals = []
    for interval in intervals:
        if len(interval) < min_region_bins:
            continue
        chunk_count = max(
            1,
            int(math.ceil(float(len(interval)) / max_region_bins)),
        )
        for chunk in np.array_split(interval, chunk_count):
            if len(chunk) < min_region_bins:
                continue
            valid_chunk = chunk[valid[chunk]]
            if len(valid_chunk) < min_region_bins:
                continue
            region_bearing = _circular_bearing_mean(
                chunk,
                image_bearings,
            )
            nearest_valid = min(
                valid_chunk.tolist(),
                key=lambda index: abs(
                    _wrap_angle(
                        image_bearings[index] - region_bearing
                    )
                ),
            )
            image_bearing = float(
                image_bearings[nearest_valid]
            )
            bearing = _wrap_angle(image_bearing + offset_rad)
            robust_reach = float(
                np.percentile(reachable[valid_chunk], 35)
            )
            radius = min(
                desired_radius,
                robust_reach - visual_margin_m,
            )
            radius = max(min_range_m, radius)
            radius = min(max_range_m, radius)
            candidate_radius_index = int(
                np.argmin(np.abs(radii - radius))
            )
            if (
                not ground_like[
                    candidate_radius_index,
                    nearest_valid,
                ]
                or support[
                    candidate_radius_index,
                    nearest_valid,
                ]
                < 0.60
            ):
                continue
            forward = radius * math.cos(bearing)
            left = radius * math.sin(bearing)
            u_norm = (
                0.5 - image_bearing / (2.0 * math.pi)
            ) % 1.0
            v_norm = (
                float(horizon_fraction)
                + math.atan(camera_height_m / radius) / math.pi
            )
            proposal = {
                "panorama_pixel": [
                    int(round(u_norm * float(width - 1))),
                    int(round(v_norm * float(height - 1))),
                ],
                "panorama_x": round(float(u_norm), 6),
                "panorama_y": round(float(v_norm), 6),
                "forward_m": round(forward, 3),
                "left_m": round(left, 3),
                "radius_m": round(radius, 3),
                "bearing_deg": round(math.degrees(bearing), 2),
                "region_width_deg": round(
                    len(chunk) * bearing_step_deg,
                    1,
                ),
                "visible_ground_reach_m": round(robust_reach, 3),
                "visual_margin_m": round(
                    max(0.0, robust_reach - radius),
                    3,
                ),
                "visual_ground_support": round(
                    float(mean_support[valid_chunk].mean()),
                    3,
                ),
                "candidate_source": "panorama_rgb",
                "_score": (
                    float(mean_support[valid_chunk].mean())
                    + 0.08 * min(radius / desired_radius, 1.0)
                ),
            }
            proposals.append(proposal)

    selected = []
    for proposal in sorted(
        proposals,
        key=lambda item: item["_score"],
        reverse=True,
    ):
        if any(
            math.hypot(
                float(proposal["forward_m"])
                - float(existing["forward_m"]),
                float(proposal["left_m"])
                - float(existing["left_m"]),
            )
            < min_spacing_m
            for existing in selected
        ):
            continue
        item = dict(proposal)
        item.pop("_score", None)
        selected.append(item)
        if len(selected) >= max_candidates:
            break

    if calibration is not None:
        return project_panorama_candidates(
            selected,
            int(width),
            int(height),
            calibration=calibration,
            ground_height_m=ground_height_m,
            preserve_ids=False,
        )
    return sorted(
        selected,
        key=lambda item: (
            float(item["panorama_x"]),
            -float(item["radius_m"]),
        ),
    )


def project_panorama_candidates(
    candidates,
    image_width,
    image_height,
    calibration,
    preserve_ids=False,
    ground_height_m=None,
):
    """Project candidate ground points through Astra's shared calibration."""
    if image_width < 16 or image_height < 16:
        return []
    if calibration is None:
        return []

    alignment = panorama_alignment(calibration)
    default_ground_z = (
        -abs(float(calibration.translation[2]))
        if ground_height_m is None
        else float(ground_height_m)
    )
    projected = []
    for candidate in candidates or []:
        try:
            forward = float(candidate["forward_m"])
            left = float(candidate["left_m"])
            radius_m = math.hypot(forward, left)
        except (KeyError, TypeError, ValueError):
            continue
        if radius_m <= 1e-6:
            continue
        try:
            local_z = float(candidate["local_z_m"])
        except (KeyError, TypeError, ValueError):
            local_z = default_ground_z
        if not math.isfinite(local_z):
            local_z = default_ground_z
        u_array, v_array, valid_array = (
            project_body_points_to_panorama(
                calibration,
                [[forward, left, local_z]],
                image_width,
                image_height,
            )
        )
        if not bool(valid_array[0]):
            continue
        u = float(u_array[0])
        v = float(v_array[0])
        u_norm = u / float(image_width)
        v_norm = v / float(image_height - 1)
        item = dict(candidate)
        item["panorama_pixel"] = [
            int(round(u)) % int(image_width),
            int(round(v_norm * (image_height - 1))),
        ]
        item["panorama_x"] = round(u_norm, 6)
        item["panorama_y"] = round(v_norm, 6)
        item["panorama_projection_model"] = (
            "calibrated_equirectangular"
        )
        item["panorama_alignment_shift_px"] = round(
            alignment["shift_px"],
            3,
        )
        item["panorama_alignment_yaw_deg"] = round(
            alignment["yaw_shift_deg"],
            3,
        )
        projected.append(item)

    projected.sort(
        key=lambda item: (
            float(item["panorama_x"]),
            float(item["radius_m"]),
        )
    )
    if not preserve_ids:
        for index, item in enumerate(projected, 1):
            item["id"] = index
        return projected

    # A fused BEV and its panorama projection are produced from the same
    # candidate list.  Preserve those IDs when projecting onto a differently
    # sized image so the number a VLM sees never changes with display scale.
    used_ids = set()
    next_id = 1
    for item in projected:
        candidate_id = item.get("id")
        try:
            candidate_id = int(candidate_id)
        except (TypeError, ValueError):
            candidate_id = None
        if (
            candidate_id is None
            or candidate_id <= 0
            or candidate_id in used_ids
        ):
            while next_id in used_ids:
                next_id += 1
            candidate_id = next_id
        item["id"] = candidate_id
        used_ids.add(candidate_id)
        if candidate_id >= next_id:
            next_id = candidate_id + 1
    return projected


def _draw_wrapped_circle(
    image,
    center,
    radius,
    color,
    thickness=-1,
):
    """Draw a marker on both sides of the panorama's horizontal seam."""
    width = image.shape[1]
    x = int(round(float(center[0]))) % width
    y = int(round(float(center[1])))
    cv2.circle(
        image,
        (x, y),
        radius,
        color,
        thickness,
        cv2.LINE_AA,
    )
    if x - radius < 0:
        cv2.circle(
            image,
            (x + width, y),
            radius,
            color,
            thickness,
            cv2.LINE_AA,
        )
    elif x + radius >= width:
        cv2.circle(
            image,
            (x - width, y),
            radius,
            color,
            thickness,
            cv2.LINE_AA,
        )


def _draw_wrapped_candidate_marker(
    image,
    center,
    text,
):
    """Draw the geometry-map marker style, slightly enlarged for panorama."""
    width = image.shape[1]
    x = int(round(float(center[0]))) % width
    y = int(round(float(center[1])))
    positions = [x]
    if x - PANORAMA_CANDIDATE_OUTLINE_RADIUS < 0:
        positions.append(x + width)
    elif x + PANORAMA_CANDIDATE_OUTLINE_RADIUS >= width:
        positions.append(x - width)
    for position in positions:
        cv2.circle(
            image,
            (position, y),
            PANORAMA_CANDIDATE_OUTLINE_RADIUS,
            CANDIDATE_OUTLINE_BGR,
            HSGM_CANDIDATE_OUTLINE_THICKNESS,
            cv2.LINE_AA,
        )
        cv2.circle(
            image,
            (position, y),
            PANORAMA_CANDIDATE_RADIUS,
            CANDIDATE_BGR,
            -1,
            cv2.LINE_AA,
        )
        text_size = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            PANORAMA_CANDIDATE_LABEL_SCALE,
            1,
        )[0]
        cv2.putText(
            image,
            text,
            (
                position - text_size[0] // 2,
                y + text_size[1] // 2,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            PANORAMA_CANDIDATE_LABEL_SCALE,
            CANDIDATE_LABEL_BGR,
            1,
            cv2.LINE_AA,
        )


def _draw_wrapped_label(
    image,
    text,
    x,
    y,
    color,
    *,
    scale=0.5,
    thickness=1,
):
    """Draw Astra's dark-backed label without crossing the panorama seam."""
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        scale,
        thickness,
    )
    padding = 4
    left = int(
        np.clip(
            x - text_width // 2 - padding,
            padding,
            width - text_width - 3 * padding,
        )
    )
    top = int(
        np.clip(
            y - text_height - baseline - padding,
            padding,
            height - text_height - 3 * padding,
        )
    )
    cv2.rectangle(
        image,
        (left, top),
        (
            left + text_width + 2 * padding,
            top + text_height + baseline + 2 * padding,
        ),
        (18, 22, 26),
        -1,
    )
    cv2.putText(
        image,
        text,
        (left + padding, top + text_height + padding),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def annotate_panorama_candidates(
    image,
    candidates,
    selected_candidate=None,
    label_prefix="",
):
    """Draw numbered fused-BEV candidates and an optional selected goal."""
    if image is None or (not candidates and not selected_candidate):
        return image.copy() if image is not None else image
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for candidate in candidates or []:
        try:
            u = int(candidate["panorama_pixel"][0])
            v = int(candidate["panorama_pixel"][1])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        v = min(height - 1, max(0, v))
        _draw_wrapped_candidate_marker(
            annotated,
            (u, v),
            str(int(candidate["id"])),
        )

    if selected_candidate:
        try:
            u = int(selected_candidate["panorama_pixel"][0])
            v = int(selected_candidate["panorama_pixel"][1])
        except (KeyError, TypeError, ValueError, IndexError):
            selected_candidate = None
        else:
            selected_radius = max(
                11,
                min(22, int(round(width / 48.0))),
            )
            v = min(
                height - selected_radius - 4,
                max(selected_radius + 4, v),
            )
            _draw_wrapped_circle(
                annotated,
                (u, v),
                selected_radius + 7,
                (16, 18, 22),
            )
            _draw_wrapped_circle(
                annotated,
                (u, v),
                selected_radius + 4,
                (0, 140, 255),
                5,
            )
            _draw_wrapped_circle(
                annotated,
                (u, v),
                selected_radius,
                (245, 245, 245),
                3,
            )
            _draw_wrapped_circle(
                annotated,
                (u, v),
                5,
                (0, 140, 255),
            )
            label_u = min(
                width - selected_radius - 4,
                max(selected_radius + 4, u),
            )
            selected_id = selected_candidate.get("id", "?")
            selected_label = "SELECTED #%s" % selected_id
            label_scale = max(0.40, min(0.62, width / 1350.0))
            label_size = cv2.getTextSize(
                selected_label,
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                2,
            )[0]
            label_left = max(
                6,
                min(
                    width - label_size[0] - 12,
                    label_u - label_size[0] // 2,
                ),
            )
            label_top = max(
                6,
                v - selected_radius - label_size[1] - 18,
            )
            cv2.rectangle(
                annotated,
                (label_left - 4, label_top - 3),
                (
                    label_left + label_size[0] + 4,
                    label_top + label_size[1] + 7,
                ),
                (16, 18, 22),
                -1,
            )
            cv2.putText(
                annotated,
                selected_label,
                (label_left, label_top + label_size[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )

    return annotated
