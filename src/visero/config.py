from dataclasses import dataclass
from typing import Literal
import numpy as np

# Robot
ROBOT_SIZE: tuple[float, float, float] = (0.10, 0.08, 0.05)  # 10x8x5cm
ROBOT_RADIUS: float = float(0.5 * np.hypot(ROBOT_SIZE[0], ROBOT_SIZE[1]))

# Arena and target
ARENA_BOUNDS: tuple[float, float, float, float] = (
    0.0,
    2.0,
    0.0,
    2.0,
)  # 2x2m
TARGET_RADIUS: float = 0.02

# Simulation and control
DT: float = 0.05  # time step [s]
STOP_DISTANCE: float = 0.09  # robots stop when this close to the target centre [m]
REACH_TOLERANCE: float = 0.11  # final distance that still counts as "reached" [m]
APF_RADIUS_MARGIN: float = (
    0.008  # extra clearance added to ROBOT_RADIUS in the APF controller [m]
)

# Grids
GRID_RES: float = 0.025  # cell size [m]
INFLATION_MARGIN: float = (
    0.02  # safety margin added to ROBOT_RADIUS when inflating obstacles [m]
)

# Plots
PLOT_MARGIN: float = 0.05  # empty border around the arena in 2D plots [m]


# Scenarios
@dataclass(frozen=True)
class ScenarioConfig:
    """Uncertainties applied to the robot in one simulation scenario."""

    name: str
    kind: Literal["dual", "search"] = (
        "dual"  # open vs closed loop side by side, or search with the camera
    )
    k_v_err: float = 1.0  # linear velocity (actuation error)
    k_w_err: float = 1.0  # angular velocity (actuation error)
    initial_offset: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )  # real start pose - planned start pose (x, y, theta)
    noise_std: float = (
        0.0  # std of the position measurement noise of the closed loop [m]
    )


SCENARIOS: dict[int, ScenarioConfig] = {
    # Ideal conditions: perfect actuation, no offset, no noise
    1: ScenarioConfig(name="ideal"),
    # Realistic uncertainties, same physical imperfections for open and closed loop:
    # wheel drift / miscalibration, 3 cm x, -2 cm y, 4 deg start offset, 3 mm sensor noise
    2: ScenarioConfig(
        name="noisy",
        k_v_err=0.95,
        k_w_err=1.05,
        initial_offset=(0.03, -0.02, float(np.deg2rad(4.0))),
        noise_std=0.003,
    ),
    # Search with limited perception: same actuation errors as scenario 2
    3: ScenarioConfig(name="search", kind="search", k_v_err=0.95, k_w_err=1.05),
}
