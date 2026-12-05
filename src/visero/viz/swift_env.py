"""
Swift 3D visualization manager.
Handles scene loading, camera perspective, obstacle rendering and tab reuse across seeds, and draws the robots during a simulation through SwiftRenderer.
"""

from collections.abc import Sequence
import numpy as np
import spatialgeometry as sg
import spatialmath as sm
import swift
import time
import logging

from visero.config import ROBOT_SIZE, TARGET_RADIUS
from visero.env.arena import DEFAULT_WALLS

Color = tuple[float, float, float, float]

# Robot body colours
ORANGE: Color = (1.0, 0.5, 0.0, 1.0)  # open loop
BLUE: Color = (0.2, 0.5, 0.9, 1.0)  # closed loop / search robot

# Breadcrumb colours, by the trail tag the simulation reports for each robot
TRAIL_COLORS: dict[str, Color] = {
    "open_loop": (1.0, 0.5, 0.0, 0.6),
    "closed_loop": (0.2, 0.5, 0.9, 0.6),
    "explore": (0.1, 0.8, 0.3, 0.5),  # search robot, target not seen yet
    "target": (0.2, 0.5, 0.9, 0.6),  # search robot, heading to the seen target
}
CRUMB_EVERY = 6  # leave a breadcrumb every N simulation steps
CRUMB_RADIUS = 0.007  # [m]


def init_swift(
    walls: list[dict] = DEFAULT_WALLS,
    browser: str = "browser",
) -> dict:
    """
    Launch Swift in a single browser tab, configure the camera at 60 deg,
    and add static perimeter walls and a persistent target sphere.
    """
    env = swift.Swift()
    env.launch(realtime=True, browser=browser)

    # 1. Add static perimeter walls (persistent across all trials)
    for w in walls:
        wall_shape = sg.Cuboid(scale=list(w["size"]), color=(0.4, 0.4, 0.45, 1.0))
        wall_shape.T = sm.SE3(*w["center"]) * sm.SE3.Rz(w.get("yaw", 0.0))
        env.add(wall_shape)

    # 2. Add persistent target sphere (repositioned in each scenario)
    target_shape = sg.Sphere(radius=TARGET_RADIUS, color=(0.95, 0.1, 0.1, 1.0))
    target_shape.T = sm.SE3(0.0, 0.0, -1.0)  # Hidden initially
    env.add(target_shape)

    # 3. Position camera above the X-axis wall (y=0), elevated 2m, tilted 60 deg
    arena_center = np.array([1.0, 1.0, 0.0])
    cam_z = 2.0
    tilt_rad = np.deg2rad(60.0)
    dy = cam_z / np.tan(tilt_rad)  # ~1.155 m set-back
    cam_pos = [arena_center[0], arena_center[1] - dy, cam_z]
    env.set_camera_pose(cam_pos, arena_center.tolist())

    env.step(0.0)

    return {
        "env": env,
        "target_shape": target_shape,
        "dynamic_handles": [],  # Internal obstacles to clear between trials
    }


def load_scenario_in_swift(
    swift_state: dict,
    obstacles: list[dict],
    objective: dict,
) -> None:
    """
    Clear previous dynamic obstacles and load the new scenario into the existing Swift tab.
    """
    env = swift_state["env"]

    # Remove dynamic obstacles from the previous run
    for handle in swift_state["dynamic_handles"]:
        env.remove(handle)
    swift_state["dynamic_handles"].clear()

    # Add internal obstacles (skip perimeter walls since they are permanent)
    for ob in obstacles:
        if ob.get("kind") == "wall":
            continue

        color = (0.7, 0.35, 0.25, 1.0)
        yaw = float(ob.get("yaw", 0.0))

        if ob["type"] == "box":
            shape = sg.Cuboid(scale=list(ob["size"]), color=color)
        elif ob["type"] == "cylinder":
            shape = sg.Cylinder(radius=ob["radius"], length=ob["height"], color=color)
        else:
            continue

        shape.T = sm.SE3(*ob["center"]) * sm.SE3.Rz(yaw)
        handle = env.add(shape)
        swift_state["dynamic_handles"].append(handle)

    # Reposition target sphere
    swift_state["target_shape"].T = sm.SE3(*objective["center"])
    env.step(0.0)


def close_swift_env(swift_state: dict) -> None:
    """Close the Swift browser tab and shut down the WebSocket server cleanly."""
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)
    swift_state["env"].close()
    time.sleep(0.1)


def create_robot_marker(
    env: swift.Swift,
    color: tuple[float, float, float, float] = (0.2, 0.5, 0.9, 1.0),
    robot_size: tuple[float, float, float] = ROBOT_SIZE,
) -> sg.Cuboid:
    """Create a 3D visual cuboid for a robot and add it to Swift."""
    body = sg.Cuboid(scale=list(robot_size), color=color)
    env.add(body)
    return body


def update_robot_pose(
    robot_shape: sg.Cuboid,
    q: np.ndarray,
    robot_size: tuple[float, float, float] = ROBOT_SIZE,
) -> None:
    """Update the 3D pose of the robot body."""
    x, y, theta = q
    lz = robot_size[2]
    # Place robot bottom flush on the ground (z = lz / 2)
    robot_shape.T = sm.SE3(x, y, lz / 2.0) * sm.SE3.Rz(theta)


class SwiftRenderer:
    """
    Draws robots and their breadcrumb trails in a Swift tab while a simulation runs.

    The simulation loops only call begin() / on_step() / finish(); they never touch Swift
    directly, so they run headless when no renderer is passed. The renderer owns the Swift
    tab and the robot markers, which are reused across worlds via load_world().
    """

    def __init__(
        self,
        robot_colors: Sequence[Color],
        speed_factor: float = 1.0,
        browser: str = "browser",
    ):
        self.speed_factor = speed_factor
        self.state = init_swift(browser=browser)
        self.env = self.state["env"]
        self.markers = [create_robot_marker(self.env, color=c) for c in robot_colors]
        self._render_stride = 1
        self._vis_dt = 0.0

    def load_world(
        self, obstacles: list[dict], objective: dict, start_poses: Sequence[np.ndarray]
    ) -> None:
        """Replace the obstacles of the previous world and place every robot at its start pose."""
        load_scenario_in_swift(self.state, obstacles, objective)
        for marker, q in zip(self.markers, start_poses):
            update_robot_pose(marker, q)

    def begin(self, dt: float) -> None:
        """Called by the simulation before its first step, with the simulation time step."""
        self._render_stride = max(1, int(round(self.speed_factor / 2.0)))
        self._vis_dt = (dt * self._render_stride) / max(self.speed_factor, 1e-3)

    def on_step(
        self, step: int, poses: Sequence[np.ndarray], trails: Sequence[str | None]
    ) -> None:
        """
        Called after every simulation step with the pose of every robot (same order as
        robot_colors) and its trail tag (a TRAIL_COLORS key, or None for no breadcrumb).
        """
        if step % CRUMB_EVERY == 0:
            for q, trail in zip(poses, trails):
                if trail is not None:
                    crumb = sg.Sphere(
                        radius=CRUMB_RADIUS,
                        pose=sm.SE3(q[0], q[1], CRUMB_RADIUS),
                        color=TRAIL_COLORS[trail],
                    )
                    self.state["dynamic_handles"].append(self.env.add(crumb))

        if step % self._render_stride == 0:
            for marker, q in zip(self.markers, poses):
                update_robot_pose(marker, q, ROBOT_SIZE)
            self.env.step(self._vis_dt)

    def finish(self, poses: Sequence[np.ndarray]) -> None:
        """Called once after the last simulation step: final refresh of the robot poses."""
        for marker, q in zip(self.markers, poses):
            update_robot_pose(marker, q, ROBOT_SIZE)
        self.env.step(0.0)

    def close(self) -> None:
        """Close the Swift tab."""
        close_swift_env(self.state)
