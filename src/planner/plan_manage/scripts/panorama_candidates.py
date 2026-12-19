"""Find sparse walkable-region candidates from panorama RGB pixels alone.

The candidates in this module intentionally do not consume BEV maps, LiDAR
clearance, semantic detections, or navigation state.  The calibrated
equirectangular projection is used only to map RGB pixels to ground-plane
azimuth and range.  The result is therefore an independent visual proposal
that can assist, or be checked against, the geometric BEV maps later.
"""

import math

import cv2
import numpy as np


CANDIDATE_BGR = (255, 225, 30)
_BEARING_BINS = 180
_RADIUS_BINS = 96
_ANALYSIS_WIDTH = 960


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
    best = int(np.argmax(score))
    if float(vertical_fraction[best]) > 0.75:
        return None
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
    max_range_m=4.5,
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
    min_range_m=1.2,
    max_range_m=4.5,
    max_candidates=12,
    visual_margin_m=0.35,
    min_region_width_deg=8.0,
    max_region_width_deg=60.0,
    min_spacing_m=0.8,
    camera_height_m=0.45,
    horizon_fraction=0.5,
    forward_offset_deg=0.0,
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
    camera_height_m=0.45,
    horizon_fraction=0.5,
    forward_offset_deg=0.0,
    preserve_ids=False,
):
    """Project azimuth/range proposals into an equirectangular image."""
    if (
        image_width < 16
        or image_height < 16
        or not math.isfinite(camera_height_m)
        or camera_height_m <= 0.0
        or not 0.1 <= horizon_fraction <= 0.9
    ):
        return []

    offset = math.radians(float(forward_offset_deg))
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
        bearing = _wrap_angle(math.atan2(left, forward) - offset)
        u_norm = (0.5 - bearing / (2.0 * math.pi)) % 1.0
        elevation = math.atan2(-float(camera_height_m), radius_m)
        v_norm = min(
            0.95,
            max(0.05, float(horizon_fraction) - elevation / math.pi),
        )
        item = dict(candidate)
        item["panorama_pixel"] = [
            int(round(u_norm * (image_width - 1))),
            int(round(v_norm * (image_height - 1))),
        ]
        item["panorama_x"] = round(u_norm, 6)
        item["panorama_y"] = round(v_norm, 6)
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
    radius = max(8, min(18, int(round(width / 64.0))))
    font_scale = max(0.42, min(0.68, width / 1150.0))
    for candidate in candidates or []:
        try:
            u = int(candidate["panorama_pixel"][0])
            v = int(candidate["panorama_pixel"][1])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        u = min(width - radius - 4, max(radius + 4, u))
        v = min(height - radius - 4, max(radius + 4, v))
        cv2.circle(
            annotated,
            (u, v),
            radius + 4,
            (16, 18, 22),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            annotated,
            (u, v),
            radius,
            CANDIDATE_BGR,
            3,
            cv2.LINE_AA,
        )
        text = "%s%s" % (label_prefix, candidate["id"])
        size, _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            2,
        )
        cv2.putText(
            annotated,
            text,
            (
                u - size[0] // 2,
                v + size[1] // 2,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    selected_label = None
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
            u = min(
                width - selected_radius - 4,
                max(selected_radius + 4, u),
            )
            v = min(
                height - selected_radius - 4,
                max(selected_radius + 4, v),
            )
            cv2.circle(
                annotated,
                (u, v),
                selected_radius + 7,
                (16, 18, 22),
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(
                annotated,
                (u, v),
                selected_radius + 4,
                (0, 140, 255),
                5,
                cv2.LINE_AA,
            )
            cv2.circle(
                annotated,
                (u, v),
                selected_radius,
                (245, 245, 245),
                3,
                cv2.LINE_AA,
            )
            cv2.circle(
                annotated,
                (u, v),
                5,
                (0, 140, 255),
                -1,
                cv2.LINE_AA,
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
                    u - label_size[0] // 2,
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

    marker_name = (
        "%s#" % label_prefix if label_prefix else "#"
    )
    legend = (
        "CYAN %s = STABLE FUSED-BEV DIRECTION CANDIDATE"
        % marker_name
    )
    if selected_label:
        legend += " | ORANGE = %s" % selected_label
    scale = max(0.36, min(0.52, width / 1500.0))
    size, baseline = cv2.getTextSize(
        legend,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        1,
    )
    left = max(8, width - size[0] - 24)
    top = max(42, int(height * 0.055))
    cv2.rectangle(
        annotated,
        (left, top),
        (left + size[0] + 16, top + size[1] + baseline + 12),
        (16, 18, 22),
        -1,
    )
    cv2.putText(
        annotated,
        legend,
        (left + 8, top + size[1] + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 225, 30) if not selected_label else (0, 165, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated
