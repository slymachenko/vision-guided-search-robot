import numpy as np


# Angles and frames
def wrap(angle: float) -> float:
    """Wrap angle into [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def rotation_2d(yaw: float) -> np.ndarray:
    """2x2 rotation matrix of angle `yaw` (local frame -> world frame)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def point_to_start(p: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Arena-frame point (x, y) -> frame of the start pose q0 = (x0, y0, theta0)."""
    x0, y0, th0 = q0
    dx, dy = p[0] - x0, p[1] - y0
    c, s = np.cos(th0), np.sin(th0)
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def pose_to_start(q: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Arena-frame pose (x, y, theta) -> frame of the start pose q0."""
    x, y = point_to_start(q[:2], q0)
    return np.array([x, y, wrap(q[2] - q0[2])])


# Obstacles
def box_corners(obs: dict) -> np.ndarray:
    """(4, 2) world coordinates of the corners of a (possibly rotated) box obstacle."""
    hx, hy = obs["size"][0] / 2.0, obs["size"][1] / 2.0
    rot = rotation_2d(float(obs.get("yaw", 0.0)))
    local_corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    return local_corners @ rot.T + np.array([obs["center"][0], obs["center"][1]])


def box_closest_offset(p: np.ndarray, obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Offset from the closest point of a box obstacle to the 2D point p.

    Returns (offset, rot): `offset` is expressed in the box frame and `rot` is the box rotation, so `rot @ offset` is the world-frame offset and `np.linalg.norm(offset)` the clearance distance.
    """
    center = np.array(obs["center"][:2], dtype=float)
    rot = rotation_2d(float(obs.get("yaw", 0.0)))
    half = np.array([obs["size"][0] / 2.0, obs["size"][1] / 2.0])
    p_local = rot.T @ (np.asarray(p[:2], dtype=float) - center)
    return p_local - np.clip(p_local, -half, half), rot
