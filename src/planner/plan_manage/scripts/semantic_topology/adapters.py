"""Adapters from the project's existing BEV observation dictionaries."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .schema import BEVSnapshot


def snapshot_from_observation(
    observation: Dict[str, Any],
    *,
    revision_override: Optional[int] = None,
) -> BEVSnapshot:
    """Convert a VLM/global-BEV observation to the topology input contract.

    This is a read-only bridge used by replay and future shadow-mode
    integration.  It does not subscribe to ROS and does not alter the source
    observation.
    """
    if not isinstance(observation, dict):
        raise ValueError("observation must be a dictionary")
    masks = observation.get("geometric_masks")
    if not isinstance(masks, dict):
        masks = observation.get("masks")
    if not isinstance(masks, dict):
        raise ValueError("observation has no geometric_masks")
    walkable = _first_mask(masks, ("walkable", "ground", "free"))
    blocked = _first_mask(
        masks,
        ("obstacle", "blocked", "occupied"),
    )
    unknown = _first_mask(
        masks,
        ("unknown", "unseen"),
        default=np.zeros_like(walkable, dtype=bool),
    )
    meta = observation.get("geometric_meta")
    if not isinstance(meta, dict):
        meta = observation.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("observation has no geometric_meta")
    try:
        center_x = float(meta["center_x"])
        center_y = float(meta["center_y"])
        view_range_m = float(meta["view_range_m"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            "geometric_meta must provide center_x, center_y and view_range_m"
        )
    robot_xy = None
    if meta.get("robot_x") is not None and meta.get("robot_y") is not None:
        try:
            robot_xy = (
                float(meta["robot_x"]),
                float(meta["robot_y"]),
            )
        except (TypeError, ValueError):
            robot_xy = None
    robot_yaw = None
    if meta.get("robot_yaw") is not None:
        try:
            robot_yaw = float(meta["robot_yaw"])
        except (TypeError, ValueError):
            robot_yaw = None
    mapping = meta.get("mapping_correction")
    epoch = 0
    if isinstance(mapping, dict):
        try:
            epoch = max(
                0,
                int(mapping.get("pose_reset_epoch", 0)),
            )
        except (TypeError, ValueError):
            epoch = 0
    revision = (
        int(revision_override)
        if revision_override is not None
        else max(0, int(meta.get("revision", 0) or 0))
    )
    try:
        stamp = float(meta.get("stamp", observation.get("stamp", 0.0)))
    except (TypeError, ValueError):
        stamp = 0.0
    return BEVSnapshot.from_hsgm_masks(
        walkable,
        blocked,
        unknown,
        center_x=center_x,
        center_y=center_y,
        view_range_m=view_range_m,
        revision=revision,
        epoch=epoch,
        stamp=stamp,
        robot_xy=robot_xy,
        robot_yaw=robot_yaw,
    )


def _first_mask(
    masks: Dict[str, Any],
    keys,
    *,
    default: Optional[np.ndarray] = None,
) -> np.ndarray:
    for key in keys:
        if key in masks and masks[key] is not None:
            array = np.asarray(masks[key])
            if array.ndim != 2:
                raise ValueError("mask %s must be two-dimensional" % key)
            return array.astype(bool, copy=True)
    if default is not None:
        return default
    raise ValueError("geometric_masks is missing one of: %s" % ", ".join(keys))
