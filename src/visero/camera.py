"""
Virtual forward-facing camera: ray-cast depth scan and line-of-sight target detection
on a ground-truth occupancy grid of the arena.
"""

from __future__ import annotations

import numpy as np

from visero.config import ARENA_BOUNDS, GRID_RES
from visero.geometry import wrap
from visero.mapping.cells import OCCUPIED
from visero.mapping.occupancy_grid import OccupancyGrid


class VirtualCamera:
    """
    Forward-facing camera with a horizontal field of view `fov` [rad] and a range
    `max_range` [m]. It senses the real world through a ground-truth occupancy grid, while
    the robot's decisions only use what it has written into its own memory.
    """

    def __init__(
        self,
        obstacles: list[dict],
        target: tuple[float, float] | np.ndarray,
        fov: float = np.deg2rad(70.0),
        max_range: float = 0.85,
        resolution: float = GRID_RES,
    ):
        self.fov = fov
        self.max_range = max_range
        self.target = target

        # Ground-truth grid, one cell larger than the arena on every side
        x_min, x_max, y_min, y_max = ARENA_BOUNDS
        r = resolution
        self.occupancy_grid = OccupancyGrid(
            bounds=(x_min - r, x_max + r, y_min - r, y_max + r),
            resolution=r,
            inflation_radius=0.0,
        )
        self.occupancy_grid.populate(obstacles)

        # The outer ring of cells stands for the arena walls (too thin to be rasterized)
        self.occupancy_grid.grid[0, :] = OCCUPIED
        self.occupancy_grid.grid[-1, :] = OCCUPIED
        self.occupancy_grid.grid[:, 0] = OCCUPIED
        self.occupancy_grid.grid[:, -1] = OCCUPIED

        self.n_rays = (
            int(np.ceil(self.fov * self.max_range / (0.8 * self.occupancy_grid.res)))
            + 1
        )  # arc/(max_d_rays) rounded up + 1(for the last closing ray)

    def scan(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Depth scan from pose q = (x, y, theta), in the frame of the real arena.

        Returns (angles, distances, hits): one ray per angle, the distance to the first
        occupied cell (max_range if nothing is hit) and whether the ray hit something.
        """
        x, y, theta = q
        rays_angles = np.linspace(
            theta - self.fov / 2, theta + self.fov / 2, self.n_rays
        )

        # Sample distances along every ray
        distance_steps = np.arange(0.0, self.max_range, self.occupancy_grid.res / 2)

        xs = x + np.outer(np.cos(rays_angles), distance_steps)
        ys = y + np.outer(np.sin(rays_angles), distance_steps)

        # Cells hit by the ray samples
        cols = np.floor(
            (xs - self.occupancy_grid.x_min) / self.occupancy_grid.res
        ).astype(int)
        rows = np.floor(
            (ys - self.occupancy_grid.y_min) / self.occupancy_grid.res
        ).astype(int)
        # Keep indices inside the grid
        cols = np.clip(cols, 0, self.occupancy_grid.width - 1)
        rows = np.clip(rows, 0, self.occupancy_grid.height - 1)

        occupied = self.occupancy_grid.grid[rows, cols] == OCCUPIED

        hits = occupied.any(axis=1)
        first = occupied.argmax(axis=1)

        distances = np.where(hits, distance_steps[first], self.max_range)

        return rays_angles, distances, hits

    def see_target(self, q: np.ndarray) -> tuple[float, float] | np.ndarray | None:
        """
        Target position if it is inside the field of view, within range and not hidden
        behind an obstacle (line of sight); otherwise None.
        """
        x, y, theta = q

        dx = self.target[0] - x
        dy = self.target[1] - y
        dist = np.hypot(dx, dy)

        if dist > self.max_range:
            return None

        bearing = np.arctan2(dy, dx)
        if abs(wrap(bearing - theta)) > self.fov / 2:
            return None

        steps = np.arange(0.0, dist, self.occupancy_grid.res / 2)

        xs = x + steps * np.cos(bearing)
        ys = y + steps * np.sin(bearing)

        # Cells hit by the ray samples
        cols = np.floor(
            (xs - self.occupancy_grid.x_min) / self.occupancy_grid.res
        ).astype(int)
        rows = np.floor(
            (ys - self.occupancy_grid.y_min) / self.occupancy_grid.res
        ).astype(int)
        # Keep indices inside the grid
        cols = np.clip(cols, 0, self.occupancy_grid.width - 1)
        rows = np.clip(rows, 0, self.occupancy_grid.height - 1)

        if np.sum(self.occupancy_grid.grid[rows, cols] == OCCUPIED) > 0:
            return None

        return self.target
