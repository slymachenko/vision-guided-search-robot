"""
Robot model: unicycle kinematics and the actuation-error model.
"""

import numpy as np
import roboticstoolbox as rtb

from visero.config import DT


def make_unicycle(q_start: np.ndarray, dt: float = DT) -> rtb.Unicycle:
    """Unicycle kinematic model (Euler integration with step dt) initialised at q_start."""
    robot = rtb.Unicycle(dt=dt)
    robot.init(list(q_start))
    return robot


def actuate(
    u: np.ndarray | tuple[float, float],
    k_v_err: float = 1.0,
    k_w_err: float = 1.0,
) -> np.ndarray:
    """
    Realised velocity commands (v, omega) for commanded ones `u`.
    k_v_err = k_w_err = 1.0 is ideal actuation; other values model wheel drift / miscalibration.
    """
    return np.array([k_v_err * u[0], k_w_err * u[1]], dtype=float)
