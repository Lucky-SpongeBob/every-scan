"""Session-local world-aligned BEV accumulation for topology memory.

The production safety BEV is published through a moving viewport centred on
the robot.  Topology memory needs a stable world canvas so confirmed rooms,
doors and corridors do not disappear merely because the robot drove away
from them.  This module keeps a bounded-resolution occupancy canvas for the
current map epoch and applies a small confirmation hysteresis to suppress
single-frame geometry flicker.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .schema import BEVSnapshot


_UNKNOWN = 0
_WALKABLE = 1
_BLOCKED = 2


@dataclass(frozen=True)
class GlobalBEVConfig:
    resolution_m: float = 0.08
    confirmation_updates: int = 2
    reversal_confirmations: int = 3
    max_dimension: int = 320

    def validate(self) -> None:
        if not math.isfinite(float(self.resolution_m)):
            raise ValueError("resolution_m must be finite")
        if float(self.resolution_m) <= 0.0:
            raise ValueError("resolution_m must be positive")
        if int(self.max_dimension) < 64:
            raise ValueError("max_dimension must be at least 64")
        if not (1 <= int(self.confirmation_updates) <= 255):
            raise ValueError(
                "confirmation_updates must be between 1 and 255"
            )
        if not (
            int(self.confirmation_updates)
            <= int(self.reversal_confirmations)
            <= 255
        ):
            raise ValueError(
                "reversal_confirmations must be between "
                "confirmation_updates and 255"
            )


class SessionGlobalBEV:
    """Maintain a world-aligned BEV for the lifetime of one ROS node.

    Only walkable and blocked observations update cells.  An ``unknown``
    current observation leaves previously confirmed history untouched; this
    is the distinction between a temporarily unobserved area and an area
    that has actually become blocked.  A class change requires
    ``confirmation_updates`` consecutive observations.
    """

    def __init__(self, config: Optional[GlobalBEVConfig] = None) -> None:
        self.config = config or GlobalBEVConfig()
        self.config.validate()
        self._walkable_hits = None
        self._blocked_hits = None
        self._state = None
        self._origin_x = 0.0
        self._origin_y = 0.0
        self._resolution_m = float(self.config.resolution_m)
        self._epoch = None
        self._last_applied_revision = None
        self._revision = 0
        self._stamp = 0.0
        self._robot_xy = None
        self._robot_yaw = None
        self._last_correction = None
        self._metrics = {
            "resets": 0,
            "resamples": 0,
            "merged_revisions": 0,
            "same_revision_skips": 0,
            "walkable_confirmations": 0,
            "blocked_confirmations": 0,
            "walkable_reversals": 0,
            "blocked_reversals": 0,
            "map_corrections": 0,
        }

    @property
    def initialized(self) -> bool:
        return self._state is not None

    @property
    def resolution_m(self) -> float:
        return float(self._resolution_m)

    def update(self, observation: BEVSnapshot) -> BEVSnapshot:
        """Merge one robot-centred safety viewport into the session canvas."""
        if not isinstance(observation, BEVSnapshot):
            raise TypeError("observation must be a BEVSnapshot")
        if self._epoch is None:
            self._epoch = int(observation.epoch)
        elif int(observation.epoch) != int(self._epoch):
            self._reset(
                int(observation.epoch),
                reason="map_epoch_changed",
            )

        self._revision = max(self._revision, int(observation.revision))
        self._stamp = float(observation.stamp)
        self._robot_xy = observation.robot_xy
        self._robot_yaw = observation.robot_yaw

        bounds = _observation_world_bounds(observation)
        if self._robot_xy is not None:
            bounds = _include_point(
                bounds,
                float(self._robot_xy[0]),
                float(self._robot_xy[1]),
            )
        self._prepare_grid(bounds)

        same_revision = (
            self._last_applied_revision is not None
            and int(observation.revision)
            <= int(self._last_applied_revision)
        )
        if same_revision:
            self._metrics["same_revision_skips"] += 1
            return self._snapshot()

        self._merge_observation(observation)
        self._last_applied_revision = int(observation.revision)
        self._metrics["merged_revisions"] += 1
        return self._snapshot()

    def diagnostics(self) -> Dict[str, Any]:
        """Return bounded, JSON-safe diagnostics for live/replay inspection."""
        height = 0 if self._state is None else int(self._state.shape[0])
        width = 0 if self._state is None else int(self._state.shape[1])
        walkable = 0
        blocked = 0
        unknown = 0
        if self._state is not None:
            walkable = int(np.count_nonzero(self._state == _WALKABLE))
            blocked = int(np.count_nonzero(self._state == _BLOCKED))
            unknown = int(np.count_nonzero(self._state == _UNKNOWN))
        arrays = (
            self._state,
            self._walkable_hits,
            self._blocked_hits,
        )
        memory_bytes = sum(
            int(array.nbytes)
            for array in arrays
            if isinstance(array, np.ndarray)
        )
        return {
            "mode": "session_global_bev",
            "session_only": True,
            "map_epoch": (
                int(self._epoch) if self._epoch is not None else None
            ),
            "revision": int(self._revision),
            "resolution_m": round(float(self._resolution_m), 6),
            "origin_xy": [
                round(float(self._origin_x), 6),
                round(float(self._origin_y), 6),
            ],
            "width": width,
            "height": height,
            "walkable_cells": walkable,
            "blocked_cells": blocked,
            "unknown_cells": unknown,
            "memory_bytes": memory_bytes,
            "confirmation_updates": int(
                self.config.confirmation_updates
            ),
            "reversal_confirmations": int(
                self.config.reversal_confirmations
            ),
            "max_dimension": int(self.config.max_dimension),
            "last_reset_reason": self._metrics.get(
                "last_reset_reason"
            ),
            "last_correction": (
                dict(self._last_correction)
                if isinstance(self._last_correction, dict)
                else None
            ),
            **{
                key: int(value)
                for key, value in self._metrics.items()
                if isinstance(value, int)
            },
        }

    def snapshot(self) -> BEVSnapshot:
        """Return the current world-aligned canvas."""
        if self._state is None:
            raise RuntimeError("session BEV has not been initialized")
        return self._snapshot()

    def apply_map_correction(
        self,
        dx: float,
        dy: float,
        dyaw_rad: float,
        *,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> Dict[str, Any]:
        """Apply the same rigid correction used by the geometric BEV.

        A correction keeps the current map epoch but moves the existing
        occupancy evidence.  Leaving the session canvas untouched and then
        merging corrected observations would create two offset copies of the
        same room.  The transform below therefore moves state, confidence
        counters and the remembered robot pose together.
        """
        dx = float(dx)
        dy = float(dy)
        dyaw_rad = float(dyaw_rad)
        origin_x = float(origin_x)
        origin_y = float(origin_y)
        if not all(
            math.isfinite(value)
            for value in (dx, dy, dyaw_rad, origin_x, origin_y)
        ):
            raise ValueError("map correction must be finite")
        self._metrics["map_corrections"] += 1
        self._last_correction = {
            "dx": round(dx, 6),
            "dy": round(dy, 6),
            "dyaw_rad": round(dyaw_rad, 6),
            "origin_xy": [round(origin_x, 6), round(origin_y, 6)],
            "canvas_initialized": self._state is not None,
            "transformed_cells": 0,
        }
        if self._state is None:
            return self.diagnostics()

        old_state = self._state
        old_walkable_hits = self._walkable_hits
        old_blocked_hits = self._blocked_hits
        old_origin_x = float(self._origin_x)
        old_origin_y = float(self._origin_y)
        old_resolution = float(self._resolution_m)
        old_height, old_width = old_state.shape
        old_bounds = self._bounds()
        corners = (
            (old_bounds[0], old_bounds[1]),
            (old_bounds[0], old_bounds[3]),
            (old_bounds[2], old_bounds[1]),
            (old_bounds[2], old_bounds[3]),
        )
        transformed_corners = [
            _transform_world_xy(
                point[0],
                point[1],
                dx,
                dy,
                dyaw_rad,
                origin_x,
                origin_y,
            )
            for point in corners
        ]
        minimum_x = min(point[0] for point in transformed_corners)
        maximum_x = max(point[0] for point in transformed_corners)
        minimum_y = min(point[1] for point in transformed_corners)
        maximum_y = max(point[1] for point in transformed_corners)
        resolution = old_resolution
        maximum = float(self.config.max_dimension)
        for _ in range(4):
            origin_col = math.floor(minimum_x / resolution)
            origin_row = math.floor(minimum_y / resolution)
            new_origin_x = origin_col * resolution
            new_origin_y = origin_row * resolution
            width = max(
                1,
                int(math.ceil((maximum_x - new_origin_x) / resolution)),
            )
            height = max(
                1,
                int(math.ceil((maximum_y - new_origin_y) / resolution)),
            )
            if max(width, height) <= int(self.config.max_dimension):
                break
            resolution *= (
                float(max(width, height))
                / max(2.0, maximum - 1.0)
            )

        shape = (height, width)
        new_state = np.zeros(shape, dtype=np.uint8)
        new_walkable_hits = np.zeros(shape, dtype=old_walkable_hits.dtype)
        new_blocked_hits = np.zeros(shape, dtype=old_blocked_hits.dtype)
        world_x = (
            new_origin_x
            + (np.arange(width, dtype=np.float32) + 0.5) * resolution
        )[None, :]
        world_y = (
            new_origin_y
            + (height - np.arange(height, dtype=np.float32) - 0.5)
            * resolution
        )[:, None]
        world_x = np.broadcast_to(world_x, shape)
        world_y = np.broadcast_to(world_y, shape)
        shifted_x = world_x - dx
        shifted_y = world_y - dy
        cosine = math.cos(dyaw_rad)
        sine = math.sin(dyaw_rad)
        inverse_x = (
            origin_x
            + cosine * (shifted_x - origin_x)
            + sine * (shifted_y - origin_y)
        )
        inverse_y = (
            origin_y
            - sine * (shifted_x - origin_x)
            + cosine * (shifted_y - origin_y)
        )
        source_x = np.floor(
            (inverse_x - old_origin_x) / old_resolution
        ).astype(np.int32)
        source_inner_y = np.floor(
            (inverse_y - old_origin_y) / old_resolution
        ).astype(np.int32)
        source_y = old_height - 1 - source_inner_y
        valid = (
            (source_x >= 0)
            & (source_x < old_width)
            & (source_y >= 0)
            & (source_y < old_height)
        )
        new_state[valid] = old_state[source_y[valid], source_x[valid]]
        new_walkable_hits[valid] = old_walkable_hits[
            source_y[valid],
            source_x[valid],
        ]
        new_blocked_hits[valid] = old_blocked_hits[
            source_y[valid],
            source_x[valid],
        ]
        self._state = new_state
        self._walkable_hits = new_walkable_hits
        self._blocked_hits = new_blocked_hits
        self._origin_x = float(new_origin_x)
        self._origin_y = float(new_origin_y)
        self._resolution_m = float(resolution)
        if self._robot_xy is not None:
            self._robot_xy = _transform_world_xy(
                self._robot_xy[0],
                self._robot_xy[1],
                dx,
                dy,
                dyaw_rad,
                origin_x,
                origin_y,
            )
        if self._robot_yaw is not None:
            self._robot_yaw = math.atan2(
                math.sin(float(self._robot_yaw) + dyaw_rad),
                math.cos(float(self._robot_yaw) + dyaw_rad),
            )
        self._metrics["resamples"] += 1
        self._last_correction["canvas_initialized"] = True
        self._last_correction["transformed_cells"] = int(
            np.count_nonzero(valid)
        )
        return self.diagnostics()

    def _reset(self, epoch: int, *, reason: str) -> None:
        self._state = None
        self._walkable_hits = None
        self._blocked_hits = None
        self._origin_x = 0.0
        self._origin_y = 0.0
        self._resolution_m = float(self.config.resolution_m)
        self._epoch = int(epoch)
        self._last_applied_revision = None
        self._revision = 0
        self._robot_xy = None
        self._robot_yaw = None
        self._metrics["resets"] += 1
        self._metrics["last_reset_reason"] = reason

    def _prepare_grid(
        self,
        desired_bounds: Tuple[float, float, float, float],
    ) -> None:
        if self._state is None:
            resolution = float(self.config.resolution_m)
            self._resample(
                resolution,
                desired_bounds,
                preserve=False,
            )
            return

        current_bounds = self._bounds()
        union = _union_bounds(current_bounds, desired_bounds)
        span_x = max(1e-9, union[2] - union[0])
        span_y = max(1e-9, union[3] - union[1])
        maximum = float(self.config.max_dimension)
        required_resolution = max(span_x, span_y) / max(
            1.0,
            maximum - 2.0,
        )
        if required_resolution > self._resolution_m + 1e-12:
            self._resample(
                required_resolution,
                union,
                preserve=True,
            )
            current_bounds = self._bounds()
            union = _union_bounds(current_bounds, desired_bounds)

        new_x0 = int(math.floor(union[0] / self._resolution_m))
        new_x1 = int(math.ceil(union[2] / self._resolution_m))
        new_y0 = int(math.floor(union[1] / self._resolution_m))
        new_y1 = int(math.ceil(union[3] / self._resolution_m))
        new_width = max(1, new_x1 - new_x0)
        new_height = max(1, new_y1 - new_y0)
        if (
            new_width > int(self.config.max_dimension)
            or new_height > int(self.config.max_dimension)
        ):
            self._resample(
                self._resolution_m
                * max(new_width, new_height)
                / max(2.0, maximum - 1.0),
                union,
                preserve=True,
            )
            return

        old_x0 = int(round(self._origin_x / self._resolution_m))
        old_y1 = int(
            round(
                (self._origin_y + self._state.shape[0] * self._resolution_m)
                / self._resolution_m
            )
        )
        if (
            new_x0 == old_x0
            and new_y0 == int(round(self._origin_y / self._resolution_m))
            and new_width == self._state.shape[1]
            and new_height == self._state.shape[0]
        ):
            return

        arrays = []
        for source in (
            self._state,
            self._walkable_hits,
            self._blocked_hits,
        ):
            target = np.zeros((new_height, new_width), dtype=source.dtype)
            left = old_x0 - new_x0
            top = new_y1 - old_y1
            source_height, source_width = source.shape
            target[
                top:top + source_height,
                left:left + source_width,
            ] = source
            arrays.append(target)
        self._state, self._walkable_hits, self._blocked_hits = arrays
        self._origin_x = float(new_x0) * self._resolution_m
        self._origin_y = float(new_y0) * self._resolution_m

    def _resample(
        self,
        resolution_m: float,
        bounds: Tuple[float, float, float, float],
        *,
        preserve: bool,
    ) -> None:
        resolution = max(float(self.config.resolution_m), float(resolution_m))
        minimum_x = float(bounds[0])
        minimum_y = float(bounds[1])
        maximum_x = float(bounds[2])
        maximum_y = float(bounds[3])
        for _ in range(4):
            origin_x = math.floor(minimum_x / resolution) * resolution
            origin_y = math.floor(minimum_y / resolution) * resolution
            width = max(
                1,
                int(math.ceil((maximum_x - origin_x) / resolution)),
            )
            height = max(
                1,
                int(math.ceil((maximum_y - origin_y) / resolution)),
            )
            if max(width, height) <= int(self.config.max_dimension):
                break
            resolution *= (
                float(max(width, height))
                / max(2.0, float(self.config.max_dimension) - 1.0)
            )
        desired_shape = (height, width)
        new_state = np.zeros(desired_shape, dtype=np.uint8)
        new_walkable_hits = np.zeros(desired_shape, dtype=np.uint8)
        new_blocked_hits = np.zeros(desired_shape, dtype=np.uint8)
        if preserve and self._state is not None:
            world_x = (
                origin_x + (np.arange(width, dtype=np.float32) + 0.5) * resolution
            )[None, :]
            world_y = (
                origin_y
                + (height - np.arange(height, dtype=np.float32) - 0.5)
                * resolution
            )[:, None]
            source_x = np.floor(
                (world_x - self._origin_x) / self._resolution_m
            ).astype(np.int32)
            source_inner_y = np.floor(
                (world_y - self._origin_y) / self._resolution_m
            ).astype(np.int32)
            source_y = (
                self._state.shape[0] - 1 - source_inner_y
            )
            source_x = np.broadcast_to(
                source_x,
                desired_shape,
            )
            source_y = np.broadcast_to(
                source_y,
                desired_shape,
            )
            valid = (
                (source_x >= 0)
                & (source_x < self._state.shape[1])
                & (source_y >= 0)
                & (source_y < self._state.shape[0])
            )
            new_state[valid] = self._state[
                source_y[valid],
                source_x[valid],
            ]
            confirmation = int(
                self.config.confirmation_updates
            )
            new_walkable_hits[new_state == _WALKABLE] = confirmation
            new_blocked_hits[new_state == _BLOCKED] = confirmation
            self._metrics["resamples"] += 1
        self._state = new_state
        self._walkable_hits = new_walkable_hits
        self._blocked_hits = new_blocked_hits
        self._resolution_m = float(resolution)
        self._origin_x = float(origin_x)
        self._origin_y = float(origin_y)

    def _merge_observation(self, observation: BEVSnapshot) -> None:
        height, width = self._state.shape
        walkable, blocked, valid = _sample_masks(
            observation,
            self._origin_x,
            self._origin_y,
            self._resolution_m,
            width,
            height,
        )
        observed_walkable = valid & walkable & ~blocked
        observed_blocked = valid & blocked & ~walkable
        maximum = np.iinfo(self._walkable_hits.dtype).max
        confirmation = min(
            int(self.config.confirmation_updates),
            int(maximum),
        )
        reversal_confirmation = min(
            int(self.config.reversal_confirmations),
            int(maximum),
        )

        previous_walkable = self._state == _WALKABLE
        previous_blocked = self._state == _BLOCKED
        self._walkable_hits[observed_walkable] = np.minimum(
            maximum,
            self._walkable_hits[observed_walkable].astype(np.int16) + 1,
        )
        self._blocked_hits[observed_walkable] = 0
        self._blocked_hits[observed_blocked] = np.minimum(
            maximum,
            self._blocked_hits[observed_blocked].astype(np.int16) + 1,
        )
        self._walkable_hits[observed_blocked] = 0

        confirmed_walkable = observed_walkable & (
            (
                previous_blocked
                & (self._walkable_hits >= reversal_confirmation)
            )
            | (
                ~previous_blocked
                & (self._walkable_hits >= confirmation)
            )
        )
        confirmed_blocked = observed_blocked & (
            (
                previous_walkable
                & (self._blocked_hits >= reversal_confirmation)
            )
            | (
                ~previous_walkable
                & (self._blocked_hits >= confirmation)
            )
        )
        self._metrics["walkable_reversals"] += int(
            np.count_nonzero(
                confirmed_walkable & previous_blocked
            )
        )
        self._metrics["blocked_reversals"] += int(
            np.count_nonzero(
                confirmed_blocked & previous_walkable
            )
        )
        self._metrics["walkable_confirmations"] += int(
            confirmed_walkable.sum()
        )
        self._metrics["blocked_confirmations"] += int(
            confirmed_blocked.sum()
        )
        self._state[confirmed_walkable] = _WALKABLE
        self._state[confirmed_blocked] = _BLOCKED

    def _snapshot(self) -> BEVSnapshot:
        walkable = self._state == _WALKABLE
        blocked = self._state == _BLOCKED
        unknown = ~(walkable | blocked)
        return BEVSnapshot(
            walkable=walkable,
            blocked=blocked,
            unknown=unknown,
            resolution_m=float(self._resolution_m),
            origin_x=float(self._origin_x),
            origin_y=float(self._origin_y),
            revision=int(self._revision),
            epoch=(
                int(self._epoch)
                if self._epoch is not None
                else 0
            ),
            stamp=float(self._stamp),
            robot_xy=self._robot_xy,
            robot_yaw=self._robot_yaw,
        )

    def _bounds(self) -> Tuple[float, float, float, float]:
        height, width = self._state.shape
        return (
            self._origin_x,
            self._origin_y,
            self._origin_x + width * self._resolution_m,
            self._origin_y + height * self._resolution_m,
        )


def centered_bev_window(
    snapshot: BEVSnapshot,
    center_xy: Tuple[float, float],
    *,
    view_range_m: float,
    size: int,
) -> BEVSnapshot:
    """Resample a square, robot-centred window from a session BEV."""
    target_size = max(32, int(size))
    range_m = float(view_range_m)
    if not math.isfinite(range_m) or range_m <= 0.0:
        raise ValueError("view_range_m must be finite and positive")
    resolution_m = range_m / float(target_size)
    origin_x = float(center_xy[0]) - range_m / 2.0
    origin_y = float(center_xy[1]) - range_m / 2.0
    sampled = np.zeros((target_size, target_size, 3), dtype=bool)
    world_x = (
        origin_x
        + (np.arange(target_size, dtype=np.float32) + 0.5) * resolution_m
    )[None, :]
    world_y = (
        origin_y
        + (
            target_size
            - np.arange(target_size, dtype=np.float32)
            - 0.5
        )
        * resolution_m
    )[:, None]
    source_x = np.floor(
        (world_x - snapshot.origin_x) / snapshot.resolution_m
    ).astype(np.int32)
    source_inner_y = np.floor(
        (world_y - snapshot.origin_y) / snapshot.resolution_m
    ).astype(np.int32)
    source_y = snapshot.height - 1 - source_inner_y
    source_x = np.broadcast_to(
        source_x,
        (target_size, target_size),
    )
    source_y = np.broadcast_to(
        source_y,
        (target_size, target_size),
    )
    valid = (
        (source_x >= 0)
        & (source_x < snapshot.width)
        & (source_y >= 0)
        & (source_y < snapshot.height)
    )
    sampled[valid, 0] = snapshot.walkable[
        source_y[valid],
        source_x[valid],
    ]
    sampled[valid, 1] = snapshot.blocked[
        source_y[valid],
        source_x[valid],
    ]
    sampled[valid, 2] = snapshot.unknown[
        source_y[valid],
        source_x[valid],
    ]
    sampled[~valid, 2] = True
    return BEVSnapshot.from_centered_masks(
        sampled[:, :, 0],
        sampled[:, :, 1],
        sampled[:, :, 2],
        resolution_m=resolution_m,
        center_x=float(center_xy[0]),
        center_y=float(center_xy[1]),
        revision=int(snapshot.revision),
        epoch=int(snapshot.epoch),
        stamp=float(snapshot.stamp),
        robot_xy=snapshot.robot_xy,
        robot_yaw=snapshot.robot_yaw,
    )


def viewport_observation_state(
    snapshot: BEVSnapshot,
    world_xy: Sequence[float],
) -> str:
    """Classify a remembered world point relative to one current viewport."""
    try:
        pixel = snapshot.world_to_pixel(
            float(world_xy[0]),
            float(world_xy[1]),
        )
    except (TypeError, ValueError, IndexError):
        return "invalid_world_point"
    if pixel is None:
        return "out_of_view"
    x, y = pixel
    if bool(snapshot.walkable[y, x]):
        return "in_view_walkable"
    if bool(snapshot.blocked[y, x]):
        return "in_view_blocked"
    return "in_view_unknown"


def _sample_masks(
    source: BEVSnapshot,
    target_origin_x: float,
    target_origin_y: float,
    target_resolution_m: float,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    world_x = (
        target_origin_x
        + (
            np.arange(width, dtype=np.float32) + 0.5
        )
        * target_resolution_m
    )[None, :]
    world_y = (
        target_origin_y
        + (
            height - np.arange(height, dtype=np.float32) - 0.5
        )
        * target_resolution_m
    )[:, None]
    source_x = np.floor(
        (world_x - source.origin_x) / source.resolution_m
    ).astype(np.int32)
    source_inner_y = np.floor(
        (world_y - source.origin_y) / source.resolution_m
    ).astype(np.int32)
    source_y = source.height - 1 - source_inner_y
    source_x = np.broadcast_to(source_x, (height, width))
    source_y = np.broadcast_to(source_y, (height, width))
    valid = (
        (source_x >= 0)
        & (source_x < source.width)
        & (source_y >= 0)
        & (source_y < source.height)
    )
    walkable = np.zeros((height, width), dtype=bool)
    blocked = np.zeros((height, width), dtype=bool)
    walkable[valid] = source.walkable[
        source_y[valid],
        source_x[valid],
    ]
    blocked[valid] = source.blocked[
        source_y[valid],
        source_x[valid],
    ]
    return walkable, blocked, valid


def _observation_world_bounds(
    snapshot: BEVSnapshot,
) -> Tuple[float, float, float, float]:
    mask = snapshot.walkable | snapshot.blocked
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return snapshot.bounds()
    minimum_x = (
        snapshot.origin_x
        + float(columns.min()) * snapshot.resolution_m
    )
    maximum_x = (
        snapshot.origin_x
        + (float(columns.max()) + 1.0) * snapshot.resolution_m
    )
    maximum_y = (
        snapshot.origin_y
        + (
            snapshot.height - float(rows.min())
        )
        * snapshot.resolution_m
    )
    minimum_y = (
        snapshot.origin_y
        + (
            snapshot.height
            - float(rows.max())
            - 1.0
        )
        * snapshot.resolution_m
    )
    return minimum_x, minimum_y, maximum_x, maximum_y


def _include_point(
    bounds: Tuple[float, float, float, float],
    x: float,
    y: float,
) -> Tuple[float, float, float, float]:
    return (
        min(bounds[0], x),
        min(bounds[1], y),
        max(bounds[2], x),
        max(bounds[3], y),
    )


def _union_bounds(
    left: Tuple[float, float, float, float],
    right: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    return (
        min(left[0], right[0]),
        min(left[1], right[1]),
        max(left[2], right[2]),
        max(left[3], right[3]),
    )


def _transform_world_xy(
    x: float,
    y: float,
    dx: float,
    dy: float,
    dyaw_rad: float,
    origin_x: float,
    origin_y: float,
) -> Tuple[float, float]:
    local_x = float(x) - float(origin_x)
    local_y = float(y) - float(origin_y)
    cosine = math.cos(dyaw_rad)
    sine = math.sin(dyaw_rad)
    return (
        float(origin_x) + cosine * local_x - sine * local_y + dx,
        float(origin_y) + sine * local_x + cosine * local_y + dy,
    )
