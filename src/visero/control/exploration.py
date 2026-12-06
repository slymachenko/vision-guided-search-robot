"""
Frontier exploration helpers for the search scenario: safe-cell mask, BFS to the nearest frontier, nearby obstacles for the APF controller and stuck detection.
"""

from collections import deque
from collections.abc import Iterable, Sequence
import numpy as np

from visero.config import INFLATION_MARGIN, ROBOT_RADIUS
from visero.geometry import wrap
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


def bfs_to_frontier(
    grid: ExplorationGrid,
    safe: np.ndarray,
    start_xy: Sequence[float],
    banned: Iterable[Sequence[float]] = (),
) -> list[tuple[float, float]] | None:
    """
    Shortest 8-connected path over safe cells from `start_xy` to the nearest frontier cell that is not banned. Diagonal moves may not cut
    obstacle corners. Returns the path as world points (start first), or None if no frontier is reachable.
    """
    frontier_cells = {grid.world_to_grid(x, y) for x, y in grid.get_frontiers()}
    banned_cells = {grid.world_to_grid(x, y) for x, y in banned}
    frontier_cells -= banned_cells

    start = grid.world_to_grid(*start_xy)

    queue = deque([start])
    parent = {start: None}

    # Breadth-first search
    found = None
    while queue:
        c, r = queue.popleft()
        if (c, r) in frontier_cells:
            found = (c, r)
            break
        for dc, dr in BFS_MOVES:
            nc, nr = c + dc, r + dr
            if not (0 <= nc < grid.width and 0 <= nr < grid.height):
                continue  # out of bound
            if (nc, nr) in parent or not safe[nr, nc]:
                continue  # already tried or unsafe
            if dc != 0 and dr != 0 and not (safe[r, nc] and safe[nr, c]):
                continue  # dangerous diagonal(obstacle cut)
            parent[(nc, nr)] = (c, r)
            queue.append((nc, nr))

    # Nothing reachable
    if found is None:
        return None

    # Walk back from the goal to the start
    cells = []
    cell = found
    while cell is not None:
        cells.append(cell)
        cell = parent[cell]
    cells.reverse()

    # Path in metres
    return [tuple(start_xy)] + [grid.grid_to_world(c, r) for c, r in cells[1:]]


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


class StuckDetector:
    """Says when the robot made no progress (moved or turned) over the last `window_s` seconds"""

    def __init__(
        self,
        dt: float,
        window_s: float = 2.0,
        min_move: float = 0.02,
        min_turn: float = np.deg2rad(30.0),
    ):
        self.window_steps = round(window_s / dt)
        self.min_move = min_move
        self.min_turn = min_turn
        self.reset()

    def reset(self) -> None:
        """Forget the history (call it when the objective changes)"""
        self.history = deque(maxlen=self.window_steps + 1)

    def update(self, pose: Sequence[float]) -> bool:
        """Add the current pose; return True if the robot is stuck"""
        self.history.append(np.array(pose[:3], dtype=float))
        if len(self.history) < self.history.maxlen:
            return False  # not enough history yet

        old, now = self.history[0], self.history[-1]
        moved = np.hypot(now[0] - old[0], now[1] - old[1])
        turned = abs(wrap(now[2] - old[2]))  # NET rotation, not the total
        return moved < self.min_move and turned < self.min_turn
