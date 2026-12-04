import numpy as np
from visero.env.arena import ROBOT_RADIUS
from visero.control.open_loop import wrap
from visero.env.exploration_grid import FREE, OCCUPIED, UNKNOWN
from collections import deque

# 8-connected moves (dcol, drow): 4 straight + 4 diagonal
BFS_MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]

def safe_mask(grid, inflation_radius=ROBOT_RADIUS + 0.02):
    occupied = grid.grid == OCCUPIED
    free = grid.grid == FREE
    r = int(np.ceil(inflation_radius / grid.res)) #inflation in cells

    h, w = occupied.shape
    padded = np.pad(occupied, r)
    inflated = np.zeros_like(occupied)

    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if np.hypot(dr, dc) * grid.res <= inflation_radius:
                inflated |= padded[r + dr : r + dr + h, r + dc : r + dc + w]

    return free & ~inflated


def bfs_to_frontier(grid, safe, start_xy, banned=()):
    frontier_cells = {grid.world_to_grid(x, y) for x, y in grid.get_frontiers()}
    banned_cells = {grid.world_to_grid(x, y) for x, y in banned}
    frontier_cells -= banned_cells

    start = grid.world_to_grid(*start_xy)

    queue = deque([start])
    parent = {start: None} 

    #LOOP
    found = None
    while queue:
        c,r = queue.popleft()
        if (c,r) in frontier_cells:
            found = (c,r)
            break
        for dc, dr in BFS_MOVES:
            nc,nr = c + dc, r + dr
            if not(0 <= nc < grid.width and 0 <= nr < grid.height):
                continue #out of bound
            if (nc, nr) in parent or not safe[nr, nc]:
                continue #already tried or unsafe
            if dc != 0 and dr != 0 and not (safe[r, nc] and safe[nr, c]):
                continue #dangerous diagonal(obstacle cut)
            parent[(nc, nr)] = (c, r)
            queue.append((nc, nr))

    #if nothing found
    if found is None:
        return None

    #path
    cells = []
    cell = found
    while cell is not None:
        cells.append(cell)
        cell = parent[cell]
    cells.reverse()

    #returns in meters
    return [tuple(start_xy)] + [grid.grid_to_world(c, r) for c, r in cells[1:]]

def nearby_obstacles(grid, xy, max_dist=0.15):
    """Return the closest occupied cell in each quadrant as a cylinder, used to compute APF reusing the code from previous scenarios"""
    pts = grid.get_occupied_positions()              # (N, 2) all occupied cells, in metres
    if len(pts) == 0:
        return []

    #compute every distance
    d = pts - np.asarray(xy[:2], dtype=float)
    dist = np.hypot(d[:, 0], d[:, 1])

    #keeping only the close
    near = dist <= max_dist
    pts, d, dist = pts[near], d[near], dist[near]

    #getting quadrants
    quadrant = (d[:, 0] >= 0).astype(int) + 2 * (d[:, 1] >= 0).astype(int)

    obstacles = []
    for q in range(4):
        points_in_quadrant = np.nonzero(quadrant == q)[0]
        if len(points_in_quadrant) == 0:
            continue
        closest_point = points_in_quadrant[np.argmin(dist[points_in_quadrant])] # the closest of them
        obstacles.append({
            "type": "cylinder",
            "kind": "obstacle",
            "radius": grid.res / 2,
            "center": (float(pts[closest_point, 0]), float(pts[closest_point, 1]), 0.0),
        })
    return obstacles


def objective_done(grid, safe, objective_xy):
    """True when the objective must be replaced: explored, or no longer safe."""
    c, r = grid.world_to_grid(*objective_xy)

    # no longer safe (or outside the memory)
    if not grid.in_bounds(c, r) or not safe[r, c]:
        return True

    # still a frontier? (at least one UNKNOWN neighbour among the 4)
    for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if grid.get_state(c + dc, r + dr) == UNKNOWN:
            return False

    return True

def point_to_start(p, q0):
    """Arena-frame point (x, y) -> start-frame point."""
    x0, y0, th0 = q0
    dx, dy = p[0] - x0, p[1] - y0
    c, s = np.cos(th0), np.sin(th0)
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def pose_to_start(q, q0):
    """Arena-frame pose (x, y, theta) -> start-frame pose."""
    x, y = point_to_start(q[:2], q0)
    return np.array([x, y, wrap(q[2] - q0[2])])

class StuckDetector:
    """Says when the robot made no progress (moved or turned) over the last `window_s` seconds."""

    def __init__(self, dt, window_s=2.0, min_move=0.02, min_turn=np.deg2rad(30.0)):
        self.window_steps = round(window_s / dt)
        self.min_move = min_move
        self.min_turn = min_turn
        self.reset()

    def reset(self):
        """Forget the history (call it when the objective changes)."""
        self.history = deque(maxlen=self.window_steps + 1)

    def update(self, pose):
        """Add the current pose; return True if the robot is stuck."""
        self.history.append(np.array(pose[:3], dtype=float))
        if len(self.history) < self.history.maxlen:
            return False # not enough history yet

        old, now = self.history[0], self.history[-1]
        moved = np.hypot(now[0] - old[0], now[1] - old[1])
        turned = abs(wrap(now[2] - old[2])) # NET rotation, not the total
        return moved < self.min_move and turned < self.min_turn