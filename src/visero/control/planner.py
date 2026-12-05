"""
Path planning module: A* search on the occupancy grid and Line-of-Sight waypoint pruning.
"""

import heapq
import numpy as np

from visero.mapping.occupancy_grid import OccupancyGrid


def astar_search(
    grid_map: OccupancyGrid,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> list[tuple[float, float]] | None:
    """Find shortest path from start_xy to goal_xy using 8-connected A*."""
    start_c, start_r = grid_map.world_to_grid(start_xy[0], start_xy[1])
    goal_c, goal_r = grid_map.world_to_grid(goal_xy[0], goal_xy[1])

    if not grid_map.is_free(goal_c, goal_r):
        return None

    open_heap = []
    start_node = (start_c, start_r)
    goal_node = (goal_c, goal_r)

    h_start = float(np.hypot(start_c - goal_c, start_r - goal_r))
    heapq.heappush(open_heap, (h_start, 0.0, start_node))

    came_from = {}
    g_score = {start_node: 0.0}
    closed_set = set()

    moves = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, np.sqrt(2)),
        (-1, 1, np.sqrt(2)),
        (1, -1, np.sqrt(2)),
        (-1, -1, np.sqrt(2)),
    ]

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current in closed_set:
            continue
        closed_set.add(current)

        if current == goal_node:
            # Reconstruct path
            path_grid = [current]
            while current in came_from:
                current = came_from[current]
                path_grid.append(current)
            path_grid.reverse()

            path_world = [start_xy]
            for c, r in path_grid[1:-1]:
                path_world.append(grid_map.grid_to_world(c, r))
            path_world.append(goal_xy)
            return path_world

        c, r = current
        for dc, dr, cost in moves:
            neighbor = (c + dc, r + dr)
            if neighbor in closed_set or not grid_map.is_free(neighbor[0], neighbor[1]):
                continue

            # Prevent cutting through diagonal obstacles
            if dc != 0 and dr != 0:
                if not grid_map.is_free(c + dc, r) or not grid_map.is_free(c, r + dr):
                    continue

            tentative_g = current_g + cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                h = float(np.hypot(neighbor[0] - goal_c, neighbor[1] - goal_r))
                heapq.heappush(open_heap, (tentative_g + h, tentative_g, neighbor))

    return None


def prune_waypoints(
    path: list[tuple[float, float]],
    grid_map: OccupancyGrid,
) -> list[tuple[float, float]]:
    """Prune dense A* path into sparse corner waypoints using Line-of-Sight."""
    if len(path) <= 2:
        return list(path)

    pruned = [path[0]]
    curr = 0
    while curr < len(path) - 1:
        next_idx = curr + 1
        for i in range(len(path) - 1, curr, -1):
            if grid_map.line_of_sight(path[curr], path[i]):
                next_idx = i
                break
        pruned.append(path[next_idx])
        curr = next_idx
    return pruned


def plan_path(
    q_start: np.ndarray,
    target_xy: tuple[float, float] | np.ndarray,
    obstacles: list[dict],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """
    High-level helper: returns (dense_astar_path, sparse_pruned_waypoints).
    """
    grid = OccupancyGrid()
    grid.populate(obstacles)

    start_pt = (float(q_start[0]), float(q_start[1]))
    goal_pt = (float(target_xy[0]), float(target_xy[1]))

    raw_path = astar_search(grid, start_pt, goal_pt)
    if raw_path is None:
        raise RuntimeError("A* could not find a path between start and target!")

    waypoints = prune_waypoints(raw_path, grid)
    return raw_path, waypoints
