"""
Fixed-size 2D occupancy grid of the arena, with obstacles inflated by the robot radius.
Used by the A* planner and as the ground truth of the virtual camera.
"""

import numpy as np

from visero.config import ARENA_BOUNDS, GRID_RES, INFLATION_MARGIN, ROBOT_RADIUS
from visero.arena import dist_point_to_obstacle
from visero.mapping.cells import FREE, OCCUPIED


class OccupancyGrid:
    """Discretizes the 2D continuous arena into an inflated occupancy grid of FREE / OCCUPIED cells"""

    def __init__(
        self,
        bounds: tuple[float, float, float, float] = ARENA_BOUNDS,
        resolution: float = GRID_RES,
        inflation_radius: float = ROBOT_RADIUS + INFLATION_MARGIN,
    ):
        self.x_min, self.x_max, self.y_min, self.y_max = bounds
        self.res = resolution
        self.inflation_radius = inflation_radius

        self.width = int(np.ceil((self.x_max - self.x_min) / self.res))
        self.height = int(np.ceil((self.y_max - self.y_min) / self.res))
        self.grid = np.full((self.height, self.width), FREE, dtype=np.uint8)

    def populate(self, obstacles: list[dict]) -> None:
        """Mark cells occupied if their distance to any obstacle is <= inflation_radius"""
        x_coords = self.x_min + (np.arange(self.width) + 0.5) * self.res
        y_coords = self.y_min + (np.arange(self.height) + 0.5) * self.res
        xx, yy = np.meshgrid(x_coords, y_coords)
        points = np.stack([xx.ravel(), yy.ravel()], axis=1)

        occupied = np.zeros(len(points), dtype=bool)

        for obs in obstacles:
            if obs.get("kind") == "wall":
                cx, cy = obs["center"][0], obs["center"][1]
                hx = obs["size"][0] / 2.0 + self.inflation_radius
                hy = obs["size"][1] / 2.0 + self.inflation_radius
                in_wall = (
                    (points[:, 0] >= cx - hx)
                    & (points[:, 0] <= cx + hx)
                    & (points[:, 1] >= cy - hy)
                    & (points[:, 1] <= cy + hy)
                )
                occupied |= in_wall
            elif obs["type"] == "cylinder":
                cx, cy = obs["center"][0], obs["center"][1]
                thresh = obs["radius"] + self.inflation_radius
                dists_sq = (points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2
                occupied |= dists_sq <= thresh**2
            elif obs["type"] == "box":
                # Check distances for box obstacles
                for idx, pt in enumerate(points):
                    if (
                        not occupied[idx]
                        and dist_point_to_obstacle(pt, obs) <= self.inflation_radius
                    ):
                        occupied[idx] = True

        self.grid = (
            np.where(occupied, OCCUPIED, FREE)
            .reshape((self.height, self.width))
            .astype(np.uint8)
        )

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """World (x, y) -> (col, row), clipped to the grid"""
        col = int(np.clip((x - self.x_min) / self.res, 0, self.width - 1))
        row = int(np.clip((y - self.y_min) / self.res, 0, self.height - 1))
        return col, row

    def grid_to_world(self, col: int, row: int) -> tuple[float, float]:
        """(col, row) -> world coordinates of the cell centre"""
        x = self.x_min + (col + 0.5) * self.res
        y = self.y_min + (row + 0.5) * self.res
        return float(x), float(y)

    def is_free(self, col: int, row: int) -> bool:
        """True if the cell is inside the grid and FREE"""
        if 0 <= col < self.width and 0 <= row < self.height:
            return bool(self.grid[row, col] == FREE)
        return False

    def line_of_sight(self, p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        """Check if straight-line segment between p1 and p2 is collision-free"""
        dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if dist < 1e-4:
            return self.is_free(*self.world_to_grid(p1[0], p1[1]))

        n_samples = max(2, int(np.ceil(dist / (self.res * 0.5))))
        xs = np.linspace(p1[0], p2[0], n_samples)
        ys = np.linspace(p1[1], p2[1], n_samples)
        for x, y in zip(xs, ys):
            col, row = self.world_to_grid(x, y)
            if not self.is_free(col, row):
                return False
        return True
