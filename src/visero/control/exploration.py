"""
Frontier exploration helpers for Scenario 3: safe-cell mask, BFS to the nearest frontier,
lookahead target along the BFS path and nearby obstacles for the T-APF controller.
"""

from collections import deque
from collections.abc import Sequence
import numpy as np

from visero.config import INFLATION_MARGIN, ROBOT_RADIUS
from visero.mapping.cells import FREE, OCCUPIED, UNKNOWN
from visero.mapping.exploration_grid import ExplorationGrid

# 8-connected moves (dcol, drow): 4 straight + 4 diagonal
BFS_MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]


def safe_mask(
    grid: ExplorationGrid, inflation_radius: float = ROBOT_RADIUS + INFLATION_MARGIN
) -> np.ndarray:
    """Boolean (rows, cols) mask of FREE cells farther than `inflation_radius` from any OCCUPIED cell"""
    occupied = grid.grid == OCCUPIED
    free = grid.grid == FREE
    r = int(np.ceil(inflation_radius / grid.res))  # inflation in cells

    h, w = occupied.shape
    padded = np.pad(occupied, r)
    inflated = np.zeros_like(occupied)

    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if np.hypot(dr, dc) * grid.res <= inflation_radius:
                inflated |= padded[r + dr : r + dr + h, r + dc : r + dc + w]

    return free & ~inflated


def _reconstruct(
    parent: dict[tuple[int, int], tuple[int, int] | None], goal: tuple[int, int]
) -> list[tuple[int, int]]:
    """Walk back parent pointers from `goal` to the root."""
    cells = []
    cell: tuple[int, int] | None = goal
    while cell is not None:
        cells.append(cell)
        cell = parent[cell]
    cells.reverse()
    return cells


def _escape_to_safe(
    grid: ExplorationGrid, safe: np.ndarray, start: tuple[int, int]
) -> list[tuple[int, int]] | None:
    """Shortest path through FREE cells from an unsafe start cell to the nearest safe cell."""
    queue = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

    while queue:
        c, r = queue.popleft()
        if grid.in_bounds(c, r) and safe[r, c]:
            return _reconstruct(parent, (c, r))
        for dc, dr in BFS_MOVES:
            nc, nr = c + dc, r + dr
            if not grid.in_bounds(nc, nr) or (nc, nr) in parent:
                continue
            if grid.grid[nr, nc] != FREE:
                continue
            parent[(nc, nr)] = (c, r)
            queue.append((nc, nr))

    return None


def bfs_to_frontier(
    grid: ExplorationGrid,
    safe: np.ndarray,
    start_xy: Sequence[float],
) -> list[tuple[float, float]] | None:
    """
    Shortest 8-connected path over safe cells from `start_xy` to the nearest frontier cell.
    Diagonal moves may not cut obstacle corners. If the robot starts inside the inflation
    margin, prepends the shortest FREE-cell step back into the safe region.
    Returns the path as world points (start first), or None if no frontier is reachable.
    """
    frontier_cells = {grid.world_to_grid(x, y) for x, y in grid.get_frontiers()}
    if not frontier_cells:
        return None

    start = grid.world_to_grid(*start_xy)
    prefix: list[tuple[int, int]] = []
    if not (grid.in_bounds(*start) and safe[start[1], start[0]]):
        escape = _escape_to_safe(grid, safe, start)
        if escape is None:
            return None
        prefix = escape[:-1]
        start = escape[-1]

    queue = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

    found = None
    while queue:
        c, r = queue.popleft()
        if (c, r) in frontier_cells:
            found = (c, r)
            break
        for dc, dr in BFS_MOVES:
            nc, nr = c + dc, r + dr
            if not grid.in_bounds(nc, nr):
                continue
            if (nc, nr) in parent or not safe[nr, nc]:
                continue
            if dc != 0 and dr != 0 and not (safe[r, nc] and safe[nr, c]):
                continue  # prevent cutting obstacle corners
            parent[(nc, nr)] = (c, r)
            queue.append((nc, nr))

    if found is None:
        return None

    cells = prefix + _reconstruct(parent, found)
    return [(float(start_xy[0]), float(start_xy[1]))] + [
        grid.grid_to_world(c, r) for c, r in cells[1:]
    ]


def _nearest_index(path: Sequence[tuple[float, float]], pos: Sequence[float]) -> int:
    """Index of the point on `path` closest to `pos`."""
    pts = np.asarray(path, dtype=float)
    d = pts - np.asarray(pos[:2], dtype=float)
    return int(np.argmin(np.hypot(d[:, 0], d[:, 1])))


def lookahead_point(
    path: Sequence[tuple[float, float]],
    pos: Sequence[float],
    lookahead: float = 0.25,
) -> tuple[float, float]:
    """Point along `path` at least `lookahead` metres ahead of the robot, or the path end."""
    px, py = float(pos[0]), float(pos[1])
    i_start = _nearest_index(path, (px, py))
    for pt in path[i_start:]:
        if np.hypot(pt[0] - px, pt[1] - py) >= lookahead:
            return pt
    return path[-1]


def path_is_safe(
    grid: ExplorationGrid,
    safe: np.ndarray,
    path: Sequence[tuple[float, float]],
    pos: Sequence[float],
) -> bool:
    """True if every remaining point on `path` ahead of the robot is still in `safe`."""
    i_start = _nearest_index(path, pos)
    for x, y in path[i_start + 1 :]:
        c, r = grid.world_to_grid(x, y)
        if not grid.in_bounds(c, r) or not safe[r, c]:
            return False
    return True


def nearby_obstacles(
    grid: ExplorationGrid, xy: Sequence[float], max_dist: float = 0.15
) -> list[dict]:
    """Return the closest occupied cell in each quadrant as a cylinder, used to compute APF reusing the code from previous scenarios"""
    pts = grid.get_occupied_positions()  # (N, 2) all occupied cells, in metres
    if len(pts) == 0:
        return []

    # Offset and distance to every occupied cell
    d = pts - np.asarray(xy[:2], dtype=float)
    dist = np.hypot(d[:, 0], d[:, 1])

    # Keep only the close ones
    near = dist <= max_dist
    pts, d, dist = pts[near], d[near], dist[near]

    # Quadrant of each point around the robot
    quadrant = (d[:, 0] >= 0).astype(int) + 2 * (d[:, 1] >= 0).astype(int)

    obstacles = []
    for q in range(4):
        points_in_quadrant = np.nonzero(quadrant == q)[0]
        if len(points_in_quadrant) == 0:
            continue
        closest_point = points_in_quadrant[
            np.argmin(dist[points_in_quadrant])
        ]  # the closest of them
        obstacles.append(
            {
                "type": "cylinder",
                "kind": "obstacle",
                "radius": grid.res / 2,
                "center": (
                    float(pts[closest_point, 0]),
                    float(pts[closest_point, 1]),
                    0.0,
                ),
            }
        )
    return obstacles


def objective_done(
    grid: ExplorationGrid, safe: np.ndarray, objective_xy: Sequence[float]
) -> bool:
    """True when the objective must be replaced: explored, or no longer safe"""
    c, r = grid.world_to_grid(*objective_xy)

    # no longer safe (or outside the memory)
    if not grid.in_bounds(c, r) or not safe[r, c]:
        return True

    # still a frontier? (at least one UNKNOWN neighbour among the 4)
    for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if grid.get_state(c + dc, r + dr) == UNKNOWN:
            return False

    return True
