"""
Helpers shared by the simulation loops to measure a run.
"""

import numpy as np

from visero.config import ROBOT_SIZE
from visero.env.arena import check_collision


class CollisionCounter:
    """Counts collisions with the real world; a contact lasting several steps counts once."""

    def __init__(self, obstacles: list[dict], objective: dict):
        self.obstacles = obstacles
        self.objective = objective
        self.count = 0
        self._was_colliding = False

    def update(self, q: np.ndarray) -> None:
        """Check the pose q after a step and count a new contact."""
        is_col = check_collision(q, self.obstacles, self.objective, ROBOT_SIZE)
        if is_col and not self._was_colliding:
            self.count += 1
        self._was_colliding = is_col


def path_length(q_hist: np.ndarray) -> float:
    """Length of the travelled 2D path [m] from an (N, 3) pose history."""
    return float(np.sum(np.linalg.norm(np.diff(q_hist[:, :2], axis=0), axis=1)))
