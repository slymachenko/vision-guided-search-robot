"""
Typed results of the simulation loops and of one experiment run on one world.
"""

from dataclasses import dataclass
import numpy as np

from visero.arena import World
from visero.mapping.exploration_grid import ExplorationGrid


@dataclass
class RunResult:
    """Outcome and histories of one robot in one simulation run"""

    reached: bool  # close enough to the target and no collision
    collisions: int  # number of distinct contacts with obstacles / walls
    time: float  # driving time [s]
    path_length: float  # travelled 2D distance [m]
    final_distance: float  # final distance to the target centre [m]
    q_hist: np.ndarray  # (N, 3) poses (x, y, theta), including the start pose
    v_hist: np.ndarray  # (N-1,) realised linear velocity commands [m/s]
    w_hist: np.ndarray  # (N-1,) realised angular velocity commands [rad/s]


@dataclass
class DualResult:
    """Scenarios 1-2: open-loop and closed-loop robot in the same world"""

    open_loop: RunResult
    closed_loop: RunResult


@dataclass
class SearchResult(RunResult):
    """Scenario 3: search robot with limited perception"""

    outcome: str  # "reached", "fail", "not_found" or "timeout"
    target_detected: bool
    time_detected: float | None  # time when the camera first saw the target [s]
    n_bans: int  # number of frontier goals banned after getting stuck
    memory: ExplorationGrid  # explored map at the end of the run (start frame)


@dataclass
class BatchItem:
    """One world of an experiment: its definition, the real start pose and the result"""

    world: World
    q_start: np.ndarray  # real start pose of the robot(s), including any initial offset
    dt: float  # simulation time step [s]
    result: DualResult | SearchResult
    waypoints: list[tuple[float, float]] | None = (
        None  # A* plan of the open loop (scenarios 1-2)
    )

    @property
    def label(self) -> str:
        """Label of the world, e.g. 'fixed' or 'seed_3'"""
        return self.world.label
