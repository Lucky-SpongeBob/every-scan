"""A* planning and path simplification for the global BEV occupancy grid."""

import heapq
import math

import cv2
import numpy as np


def _nearest_free(free, ix, iy, radius):
    height, width = free.shape
    if 0 <= ix < width and 0 <= iy < height and free[iy, ix]:
        return ix, iy
    best = None
    best_distance = float("inf")
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = ix + dx, iy + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if not free[ny, nx]:
                continue
            distance = dx * dx + dy * dy
            if distance < best_distance:
                best = (nx, ny)
                best_distance = distance
    return best


def _line_clear(
    free,
    start,
    end,
    clearance=None,
    min_clearance=0.0,
):
    x0, y0 = start
    x1, y1 = end
    steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
    xs = np.rint(np.linspace(x0, x1, steps)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, steps)).astype(np.int32)
    clear = bool(np.all(free[ys, xs]))
    if clear and clearance is not None:
        clear = bool(
            np.all(clearance[ys, xs] >= min_clearance)
        )
    return clear


def _simplify_path(
    path,
    free,
    clearance=None,
    min_clearance=0.0,
):
    if len(path) <= 2:
        return path
    simplified = [path[0]]
    anchor = 0
    while anchor < len(path) - 1:
        candidate = len(path) - 1
        while candidate > anchor + 1:
            if _line_clear(
                free,
                path[anchor],
                path[candidate],
                clearance,
                min_clearance,
            ):
                break
            candidate -= 1
        simplified.append(path[candidate])
        anchor = candidate
    return simplified


def plan_bev_path(
    ground,
    obstacle,
    ground_threshold,
    obstacle_threshold,
    resolution,
    origin,
    start_world,
    goal_world,
    robot_radius_m=0.12,
    search_margin_m=5.0,
    unknown=None,
    frontier_threshold_m=0.45,
    min_waypoint_spacing_m=0.5,
    preferred_clearance_m=0.55,
    clearance_weight=5.0,
    turn_weight=0.55,
):
    known_free = (
        (ground >= ground_threshold)
        & (obstacle < obstacle_threshold)
    )
    blocked = (~known_free).astype(np.uint8)
    radius_cells = max(1, int(math.ceil(robot_radius_m / resolution)))
    kernel_size = radius_cells * 2 + 1
    inflated = cv2.dilate(
        blocked,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        ),
    )
    free = inflated == 0

    origin_x, origin_y = origin

    def world_to_cell(point):
        return (
            int(math.floor((float(point[0]) - origin_x) / resolution)),
            int(math.floor((float(point[1]) - origin_y) / resolution)),
        )

    start_cell = world_to_cell(start_world)
    goal_cell = world_to_cell(goal_world)
    start_cell = _nearest_free(free, start_cell[0], start_cell[1], 20)
    goal_cell = _nearest_free(free, goal_cell[0], goal_cell[1], 20)
    if start_cell is None:
        return None, None, "BEV 起点位于不可通行区域"
    if goal_cell is None:
        return None, None, "BEV 目标附近没有可通行区域"
    unlock = max(2, radius_cells)
    sx, sy = start_cell
    free[
        max(0, sy - unlock):min(free.shape[0], sy + unlock + 1),
        max(0, sx - unlock):min(free.shape[1], sx + unlock + 1),
    ] = True
    preferred_clearance_cells = max(
        1.0,
        float(preferred_clearance_m) / float(resolution),
    )
    clearance = cv2.distanceTransform(
        free.astype(np.uint8),
        cv2.DIST_L2,
        5,
    )

    height, width = free.shape
    margin = int(math.ceil(search_margin_m / resolution))
    min_x = max(0, min(start_cell[0], goal_cell[0]) - margin)
    max_x = min(width - 1, max(start_cell[0], goal_cell[0]) + margin)
    min_y = max(0, min(start_cell[1], goal_cell[1]) - margin)
    max_y = min(height - 1, max(start_cell[1], goal_cell[1]) + margin)

    def node_of(cell):
        return cell[1] * width + cell[0]

    def cell_of(node):
        return node % width, node // width

    start_node = node_of(start_cell)
    goal_node = node_of(goal_cell)
    open_heap = [(0.0, 0.0, start_node)]
    g_score = {start_node: 0.0}
    parent = {}
    directions = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    found = False
    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current_g > g_score.get(current, float("inf")):
            continue
        if current == goal_node:
            found = True
            break
        cx, cy = cell_of(current)
        for dx, dy, cost in directions:
            nx, ny = cx + dx, cy + dy
            if nx < min_x or nx > max_x or ny < min_y or ny > max_y:
                continue
            if not free[ny, nx]:
                continue
            if dx != 0 and dy != 0:
                if not free[cy, nx] or not free[ny, cx]:
                    continue
            neighbor = ny * width + nx
            clearance_ratio = min(
                1.0,
                float(clearance[ny, nx]) /
                preferred_clearance_cells,
            )
            clearance_deficit = 1.0 - clearance_ratio
            clearance_cost = (
                clearance_weight
                * clearance_deficit
                * clearance_deficit
                * cost
            )
            turn_cost = 0.0
            previous = parent.get(current)
            if previous is not None:
                previous_dx = cx - cell_of(previous)[0]
                previous_dy = cy - cell_of(previous)[1]
                previous_norm = math.hypot(
                    previous_dx,
                    previous_dy,
                )
                next_norm = math.hypot(dx, dy)
                if previous_norm > 1e-9 and next_norm > 1e-9:
                    cosine = max(
                        -1.0,
                        min(
                            1.0,
                            (
                                previous_dx * dx
                                + previous_dy * dy
                            )
                            / (previous_norm * next_norm),
                        ),
                    )
                    turn_cost = (
                        turn_weight
                        * 0.5
                        * (1.0 - cosine)
                        * cost
                    )
            tentative = (
                current_g
                + cost
                + clearance_cost
                + turn_cost
            )
            if tentative >= g_score.get(neighbor, float("inf")):
                continue
            g_score[neighbor] = tentative
            parent[neighbor] = current
            hx = abs(goal_cell[0] - nx)
            hy = abs(goal_cell[1] - ny)
            heuristic = max(hx, hy) + (math.sqrt(2.0) - 1.0) * min(hx, hy)
            heapq.heappush(
                open_heap,
                (tentative + heuristic, tentative, neighbor),
            )

    if not found:
        return None, None, "BEV A* 未找到可行路径"

    dense_cells = []
    node = goal_node
    while node != start_node:
        dense_cells.append(cell_of(node))
        node = parent[node]
    dense_cells.append(start_cell)
    dense_cells.reverse()
    shortcut_clearance = max(
        1.0,
        preferred_clearance_cells * 0.65,
    )
    cells = _simplify_path(
        dense_cells,
        free,
        clearance,
        shortcut_clearance,
    )

    points = []
    for index, (ix, iy) in enumerate(cells):
        if index == 0:
            points.append((float(start_world[0]), float(start_world[1])))
        elif index == len(cells) - 1:
            points.append((float(goal_world[0]), float(goal_world[1])))
        else:
            points.append(
                (
                    origin_x + (ix + 0.5) * resolution,
                    origin_y + (iy + 0.5) * resolution,
                )
            )
    cell_index = {cell: index for index, cell in enumerate(dense_cells)}
    selected_indices = {0, len(dense_cells) - 1}
    for cell in cells[1:-1]:
        index = cell_index.get(cell)
        if index is not None:
            selected_indices.add(index)

    if unknown is not None and np.any(unknown):
        unknown_u8 = (unknown > 0).astype(np.uint8)
        distance_to_unknown = cv2.distanceTransform(
            1 - unknown_u8,
            cv2.DIST_L2,
            5,
        )
        threshold_cells = frontier_threshold_m / resolution
        in_frontier_zone = False
        current_zone = []
        for index, (ix, iy) in enumerate(dense_cells):
            near_frontier = distance_to_unknown[iy, ix] <= threshold_cells
            if near_frontier:
                current_zone.append(index)
                in_frontier_zone = True
            elif in_frontier_zone:
                best_index = min(
                    current_zone,
                    key=lambda item: distance_to_unknown[
                        dense_cells[item][1],
                        dense_cells[item][0],
                    ],
                )
                selected_indices.add(best_index)
                current_zone = []
                in_frontier_zone = False
        if current_zone:
            best_index = min(
                current_zone,
                key=lambda item: distance_to_unknown[
                    dense_cells[item][1],
                    dense_cells[item][0],
                ],
            )
            selected_indices.add(best_index)

    waypoint_indices = []
    last_point = None
    for index in sorted(selected_indices):
        ix, iy = dense_cells[index]
        if index == 0:
            point = (float(start_world[0]), float(start_world[1]))
        elif index == len(dense_cells) - 1:
            point = (float(goal_world[0]), float(goal_world[1]))
        else:
            point = (
                origin_x + (ix + 0.5) * resolution,
                origin_y + (iy + 0.5) * resolution,
            )
        if index not in (0, len(dense_cells) - 1) and last_point is not None:
            if math.hypot(
                point[0] - last_point[0],
                point[1] - last_point[1],
            ) < min_waypoint_spacing_m:
                continue
        waypoint_indices.append(point)
        last_point = point
    if not waypoint_indices:
        waypoint_indices.append((float(goal_world[0]), float(goal_world[1])))
    elif (
        math.hypot(
            waypoint_indices[-1][0] - goal_world[0],
            waypoint_indices[-1][1] - goal_world[1],
        ) > 1e-3
    ):
        waypoint_indices.append((float(goal_world[0]), float(goal_world[1])))
    length = sum(
        math.hypot(points[i + 1][0] - points[i][0],
                   points[i + 1][1] - points[i][1])
        for i in range(len(points) - 1)
    )
    return (
        points,
        waypoint_indices,
        "BEV A* 规划成功，路径长度 %.2f m，航点 %d 个"
        % (length, len(waypoint_indices)),
    )
