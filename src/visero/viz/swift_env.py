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
from visero.arena import DEFAULT_WALLS
from visero.mapping.cells import FREE, OCCUPIED, UNKNOWN
from visero.mapping.exploration_grid import ExplorationGrid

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
FOV_COLOR: Color = (0.2, 0.75, 1.0, 1.0)
GRID_VIS_RES = 0.1  # [m] coarse tile size for exploration grid rendering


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
    Draws robots, their breadcrumb trails, and optionally camera FOV and exploration grid
    in a Swift tab while a simulation runs.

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
        self._start_pose: np.ndarray | None = None
        self._fov_shape: sg.Polyline | None = None
        self._grid_origin: sm.SE3 | None = None
        self._grid_tiles: dict[tuple[int, int], tuple[int, sg.Cuboid]] = {}
        self._grid_colors: dict[int, Color] = {}

    def load_world(
        self, obstacles: list[dict], objective: dict, start_poses: Sequence[np.ndarray]
    ) -> None:
        """Replace the obstacles of the previous world and place every robot at its start pose."""
        load_scenario_in_swift(self.state, obstacles, objective)
        for marker, q in zip(self.markers, start_poses):
            update_robot_pose(marker, q)
        self._start_pose = (
            np.asarray(start_poses[0], dtype=float) if len(start_poses) > 0 else None
        )
        self._fov_shape = None
        self._grid_origin = None
        self._grid_tiles.clear()

    def begin(
        self,
        dt: float,
        *,
        q_start: np.ndarray | None = None,
        fov: float | None = None,
        max_range: float | None = None,
        n_arc_markers: int = 7,
        grid_opacity: float = 0.7,
    ) -> None:
        """Called by the simulation before its first step, with optional search visuals."""
        if (fov is None) != (max_range is None):
            raise ValueError("fov and max_range must both be provided together.")

        self._render_stride = max(1, int(round(self.speed_factor / 2.0)))
        self._vis_dt = (dt * self._render_stride) / max(self.speed_factor, 1e-3)
        self._grid_colors = {
            FREE: (0.15, 0.75, 0.38, grid_opacity),
            OCCUPIED: (0.95, 0.28, 0.16, grid_opacity),
        }

        origin = (
            np.asarray(q_start, dtype=float)
            if q_start is not None
            else self._start_pose
        )
        self._grid_origin = (
            sm.SE3(origin[0], origin[1], 0.0) * sm.SE3.Rz(origin[2])
            if origin is not None
            else None
        )

        if fov is not None and max_range is not None:
            angles = np.linspace(-fov / 2.0, fov / 2.0, n_arc_markers)
            xs = np.concatenate(([0.0], max_range * np.cos(angles), [0.0]))
            ys = np.concatenate(([0.0], max_range * np.sin(angles), [0.0]))
            pts = np.vstack((xs, ys, np.full_like(xs, CRUMB_RADIUS)))
            pose = (
                self._grid_origin
                if self._grid_origin is not None
                else sm.SE3(0.0, 0.0, 0.0)
            )
            self._fov_shape = sg.Polyline(
                pts, linewidth=2.0, pose=pose, color=FOV_COLOR
            )
            self.state["dynamic_handles"].append(self.env.add(self._fov_shape))

    def _update_search_visuals(
        self, poses: Sequence[np.ndarray], grid: ExplorationGrid | None
    ) -> None:
        if self._fov_shape is not None and len(poses) > 0:
            x, y, theta = poses[0]
            self._fov_shape.T = sm.SE3(x, y, 0.0) * sm.SE3.Rz(theta)

        if grid is None or self._grid_origin is None:
            return

        rows, cols = np.nonzero(grid.grid != UNKNOWN)
        observed: dict[tuple[int, int], int] = {}
        for row, col in zip(rows, cols):
            state = int(grid.grid[row, col])
            cx, cy = grid.grid_to_world(int(col), int(row))
            key = (int(np.floor(cx / GRID_VIS_RES)), int(np.floor(cy / GRID_VIS_RES)))
            if key not in observed or state == OCCUPIED:
                observed[key] = state

        for (col, row), state in observed.items():
            existing = self._grid_tiles.get((col, row))
            if existing is not None:
                if existing[0] != state:
                    existing[1].color = self._grid_colors[state]
                    self._grid_tiles[(col, row)] = (state, existing[1])
                continue

            tile = sg.Cuboid(
                scale=[GRID_VIS_RES * 0.96, GRID_VIS_RES * 0.96, 0.002],
                pose=self._grid_origin
                * sm.SE3(
                    (col + 0.5) * GRID_VIS_RES, (row + 0.5) * GRID_VIS_RES, 0.003
                ),
                color=self._grid_colors[state],
            )
            self.state["dynamic_handles"].append(self.env.add(tile))
            self._grid_tiles[(col, row)] = (state, tile)

    def on_step(
        self,
        step: int,
        poses: Sequence[np.ndarray],
        trails: Sequence[str | None],
        *,
        grid: ExplorationGrid | None = None,
    ) -> None:
        """
        Called after every simulation step with the pose of every robot (same order as
        robot_colors), its trail tag (a TRAIL_COLORS key, or None for no breadcrumb),
        and optionally the current ExplorationGrid.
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
            self._update_search_visuals(poses, grid)
            self.env.step(self._vis_dt)

    def finish(
        self,
        poses: Sequence[np.ndarray],
        *,
        grid: ExplorationGrid | None = None,
    ) -> None:
        """Called once after the last simulation step: final refresh of the robot poses and search visuals."""
        for marker, q in zip(self.markers, poses):
            update_robot_pose(marker, q, ROBOT_SIZE)
        self._update_search_visuals(poses, grid)
        self.env.step(0.0)

    def close(self) -> None:
        """Close the Swift tab."""
        close_swift_env(self.state)
