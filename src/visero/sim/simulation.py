"""
Simulation loop supporting single and simultaneous dual-robot execution in Swift.
"""

import numpy as np
import spatialgeometry as sg
import spatialmath as sm

from visero.config import DT, REACH_TOLERANCE, ROBOT_RADIUS, ROBOT_SIZE, STOP_DISTANCE
from visero.control.closed_loop import compute_apf_control
from visero.env.arena import check_collision
from visero.env.swift_env import update_robot_pose
from visero.robot import actuate, make_unicycle
from visero.utils.geometry import point_to_start, pose_to_start


def run_dual_sim(
    q_start: np.ndarray,
    commands_ol: list[tuple[float, float, int]],
    obstacles: list[dict],
    objective: dict,
    q_start_real: np.ndarray | None = None,
    dt: float = DT,
    speed_factor: float = 1.0,
    k_v_err_ol: float = 1.0,
    k_w_err_ol: float = 1.0,
    k_v_err_cl: float = 1.0,
    k_w_err_cl: float = 1.0,
    noise_pos_std: float = 0.0,
    stop_distance: float = STOP_DISTANCE,
    max_steps: int = 1500,
    swift_state: dict | None = None,
    robot_ol_vis: sg.Cuboid | None = None,
    robot_cl_vis: sg.Cuboid | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Simulate both Open-Loop (orange) and Closed-Loop (blue) robots simultaneously
    in the same Swift environment.

    `rng` is the random generator used for the closed-loop position measurement noise.
    Pass a seeded generator (e.g. np.random.default_rng(seed)) for reproducible runs;
    if None, a fresh unseeded generator is created.
    """
    if rng is None:
        rng = np.random.default_rng()

    # 1. Initialize kinematics for both robots
    real_start = q_start if q_start_real is None else q_start_real

    robot_ol = make_unicycle(real_start, dt)
    robot_cl = make_unicycle(real_start, dt)

    target_xy = np.array(objective["center"][:2], dtype=float)
    env = swift_state["env"] if swift_state is not None else None

    # Flatten open-loop commands into step-by-step array
    ol_steps = []
    for v, w, n in commands_ol:
        ol_steps.extend([[v, w]] * n)

    # Histories and collision debouncing
    q_hist_ol = [robot_ol.q.copy()]
    q_hist_cl = [robot_cl.q.copy()]
    v_hist_ol, w_hist_ol = [], []
    v_hist_cl, w_hist_cl = [], []

    col_ol, col_cl = 0, 0
    was_col_ol, was_col_cl = False, False

    render_stride = max(1, int(round(speed_factor / 2.0)))
    vis_dt = (dt * render_stride) / max(speed_factor, 1e-3)

    ol_done = False
    cl_done = False

    for step in range(max_steps):
        # --- A. Open-Loop Step ---
        if not ol_done:
            if step < len(ol_steps):
                u_ol = actuate(ol_steps[step], k_v_err=k_v_err_ol, k_w_err=k_w_err_ol)
                v_hist_ol.append(u_ol[0])
                w_hist_ol.append(u_ol[1])
                robot_ol.step(u_ol)
                q_hist_ol.append(robot_ol.q.copy())

                # Check collision OL
                is_col_ol = check_collision(
                    robot_ol.q, obstacles, objective, ROBOT_SIZE
                )
                if is_col_ol and not was_col_ol:
                    col_ol += 1
                was_col_ol = is_col_ol

            if step >= len(ol_steps) - 1:
                ol_done = True

        # --- B. Closed-Loop Step (APF) ---
        if not cl_done:
            q_measured = robot_cl.q.copy()
            if noise_pos_std > 0.0:
                q_measured[:2] += rng.normal(0.0, noise_pos_std, size=2)

            dist_cl = float(np.linalg.norm(target_xy - q_measured[:2]))
            if dist_cl <= stop_distance:
                cl_done = True
            else:
                v_apf, w_apf, _ = compute_apf_control(
                    q_measured,
                    target_xy,
                    obstacles,
                    r_robot=ROBOT_RADIUS,
                    stop_dist=stop_distance,
                )
                u_cl = actuate([v_apf, w_apf], k_v_err=k_v_err_cl, k_w_err=k_w_err_cl)
                v_hist_cl.append(u_cl[0])
                w_hist_cl.append(u_cl[1])
                robot_cl.step(u_cl)
                q_hist_cl.append(robot_cl.q.copy())

                # Check collision CL
                is_col_cl = check_collision(
                    robot_cl.q, obstacles, objective, ROBOT_SIZE
                )
                if is_col_cl and not was_col_cl:
                    col_cl += 1
                was_col_cl = is_col_cl

        # --- C. Swift 3D Visualization ---
        if env is not None:
            # Leave breadcrumb trail every 6 steps
            if step % 6 == 0:
                if not ol_done:
                    c_ol = sg.Sphere(
                        radius=0.007,
                        pose=sm.SE3(robot_ol.q[0], robot_ol.q[1], 0.007),
                        color=(1.0, 0.5, 0.0, 0.6),
                    )
                    swift_state["dynamic_handles"].append(env.add(c_ol))
                if not cl_done:
                    c_cl = sg.Sphere(
                        radius=0.007,
                        pose=sm.SE3(robot_cl.q[0], robot_cl.q[1], 0.007),
                        color=(0.2, 0.5, 0.9, 0.6),
                    )
                    swift_state["dynamic_handles"].append(env.add(c_cl))

            if step % render_stride == 0:
                if robot_ol_vis is not None:
                    update_robot_pose(robot_ol_vis, robot_ol.q, ROBOT_SIZE)
                if robot_cl_vis is not None:
                    update_robot_pose(robot_cl_vis, robot_cl.q, ROBOT_SIZE)
                env.step(vis_dt)

        # Stop early if both robots have completed their task
        if ol_done and cl_done:
            break

    # Final visual refresh
    if env is not None:
        if robot_ol_vis is not None:
            update_robot_pose(robot_ol_vis, robot_ol.q, ROBOT_SIZE)
        if robot_cl_vis is not None:
            update_robot_pose(robot_cl_vis, robot_cl.q, ROBOT_SIZE)
        env.step(0.0)

    # Compile results
    q_arr_ol = np.array(q_hist_ol)
    q_arr_cl = np.array(q_hist_cl)
    final_dist_ol = float(np.linalg.norm(target_xy - robot_ol.q[:2]))
    final_dist_cl = float(np.linalg.norm(target_xy - robot_cl.q[:2]))

    return {
        "open_loop": {
            "reached": (final_dist_ol <= REACH_TOLERANCE) and (col_ol == 0),
            "collisions": col_ol,
            "time": len(v_hist_ol) * dt,
            "path_length": float(
                np.sum(np.linalg.norm(np.diff(q_arr_ol[:, :2], axis=0), axis=1))
            ),
            "final_distance": final_dist_ol,
            "q_hist": q_arr_ol,
            "v_hist": np.array(v_hist_ol),
            "w_hist": np.array(w_hist_ol),
        },
        "closed_loop": {
            "reached": (final_dist_cl <= REACH_TOLERANCE) and (col_cl == 0),
            "collisions": col_cl,
            "time": len(v_hist_cl) * dt,
            "path_length": float(
                np.sum(np.linalg.norm(np.diff(q_arr_cl[:, :2], axis=0), axis=1))
            ),
            "final_distance": final_dist_cl,
            "q_hist": q_arr_cl,
            "v_hist": np.array(v_hist_cl),
            "w_hist": np.array(w_hist_cl),
        },
    }


from visero.perception.camera import VirtualCamera
from visero.env.exploration_grid import ExplorationGrid
from visero.control.exploration import (
    safe_mask,
    bfs_to_frontier,
    nearby_obstacles,
    objective_done,
    StuckDetector,
)


def run_scenario3_sim(
    q_start,
    obstacles,
    objective,
    dt=DT,
    max_steps=4000,
    k_v_err=1.0,
    k_w_err=1.0,
    stop_distance=STOP_DISTANCE,
    recovery_timeout_s=3.0,
    speed_factor=1.0,
    swift_state=None,
    robot_vis=None,
):
    """
    Scenario 3: search with limited perception (virtual camera + exploration memory).
    - Sense: footprint + camera scan written into the memory (start frame); target remembered once seen.
    - Decide: target phase (APF to target), recovery (repulsion only), or exploration
      (nearest reachable frontier by BFS, APF to it, stuck detection + ban).
    - Act: actuate() with actuator errors, unicycle step, collision count against the real world.
    """
    # --- setup ---
    robot = make_unicycle(q_start, dt)
    q0 = np.array(q_start, dtype=float)  # start pose = origin of the memory

    camera = VirtualCamera(obstacles, objective["center"][:2])
    memory = ExplorationGrid()
    stuck = StuckDetector(dt)

    target_xy = None  # target position (start frame), once seen
    step_detected = None
    goal = None  # current frontier objective (start frame, metres)
    banned = []  # banned objectives (start frame, metres)
    retried = False  # already cleared the bans once?
    recovery_steps = 0  # consecutive steps spent in recovery
    outcome = "max_steps"  # "reached" / "not_found" / "max_steps"

    q_hist = [robot.q.copy()]
    v_hist, w_hist = [], []
    collisions = 0
    was_colliding = False

    env = swift_state["env"] if swift_state is not None else None
    render_stride = max(1, round(speed_factor / 2.0))
    vis_dt = (dt * render_stride) / max(speed_factor, 1e-3)

    for step in range(max_steps):
        # --- 1. sense ---
        pose = pose_to_start(robot.q, q0)  # robot pose in the start frame
        memory.mark_free_disk(pose[0], pose[1], ROBOT_RADIUS)

        angles, distances, hits = camera.scan(
            robot.q
        )  # camera works in the arena frame
        memory.update_from_scan(pose, angles - q0[2], distances, hits)

        if target_xy is None:
            seen = camera.see_target(robot.q)
            if seen is not None:
                target_xy = point_to_start(seen, q0)  # remember it, in the start frame
                step_detected = step

        # --- 2. decide ---
        obs = nearby_obstacles(memory, pose[:2])

        if target_xy is not None:
            # TARGET PHASE: straight to the target, with stop_distance
            if np.hypot(*(target_xy - pose[:2])) <= stop_distance:
                outcome = "reached"
                break
            v, w, _ = compute_apf_control(pose, target_xy, obs, stop_dist=stop_distance)

        else:
            safe = safe_mask(memory)
            c, r = memory.world_to_grid(pose[0], pose[1])

            if not safe[r, c] and recovery_steps * dt < recovery_timeout_s:
                # RECOVERY: repulsion only -> aim at a point away from the nearby obstacles
                recovery_steps += 1
                push = np.zeros(2)
                for o in obs:
                    away = pose[:2] - np.array(o["center"][:2])
                    push += away / max(np.hypot(*away), 1e-6)
                if np.hypot(*push) < 1e-9:
                    v, w = 0.0, 0.0
                else:
                    escape_xy = pose[:2] + 0.3 * push / np.hypot(*push)
                    v, w, _ = compute_apf_control(pose, escape_xy, obs, stop_dist=0.0)

            else:
                # EXPLORATION
                if safe[r, c]:
                    recovery_steps = 0

                if goal is not None and objective_done(memory, safe, goal):
                    goal = None
                    stuck.reset()

                if goal is None:
                    path = bfs_to_frontier(memory, safe, pose[:2], banned)
                    if path is None and not retried:
                        banned = []  # last attempt: forget the bans
                        retried = True
                        path = bfs_to_frontier(memory, safe, pose[:2], banned)
                    if path is None:
                        outcome = "not_found"
                        break
                    goal = path[-1]
                    retried = False

                v, w, _ = compute_apf_control(pose, np.array(goal), obs, stop_dist=0.0)

                if stuck.update(pose):
                    banned.append(goal)
                    goal = None
                    stuck.reset()

        # --- 3. act ---
        u = actuate([v, w], k_v_err=k_v_err, k_w_err=k_w_err)
        v_hist.append(u[0])
        w_hist.append(u[1])
        robot.step(u)
        q_hist.append(robot.q.copy())

        # collision check against the REAL world (metrics only, never used to decide)
        is_col = check_collision(robot.q, obstacles, objective, ROBOT_SIZE)
        if is_col and not was_colliding:
            collisions += 1
        was_colliding = is_col

        # --- 4. Swift visualization (optional) ---
        if env is not None:
            if step % 6 == 0:
                color = (
                    (0.2, 0.5, 0.9, 0.6)
                    if target_xy is not None
                    else (0.1, 0.8, 0.3, 0.5)
                )
                crumb = sg.Sphere(
                    radius=0.007,
                    pose=sm.SE3(robot.q[0], robot.q[1], 0.007),
                    color=color,
                )
                swift_state["dynamic_handles"].append(env.add(crumb))
            if step % render_stride == 0:
                if robot_vis is not None:
                    update_robot_pose(robot_vis, robot.q, ROBOT_SIZE)
                env.step(vis_dt)

    # Final visual refresh
    if env is not None:
        if robot_vis is not None:
            update_robot_pose(robot_vis, robot.q, ROBOT_SIZE)
        env.step(0.0)

    # --- results ---
    true_target = np.array(objective["center"][:2], dtype=float)
    q_arr = np.array(q_hist)
    final_dist = float(np.linalg.norm(true_target - robot.q[:2]))

    return {
        "outcome": outcome,
        "reached": outcome == "reached" and collisions == 0,
        "target_detected": target_xy is not None,
        "time_detected": step_detected * dt if step_detected is not None else None,
        "collisions": collisions,
        "time": len(v_hist) * dt,
        "path_length": float(
            np.sum(np.linalg.norm(np.diff(q_arr[:, :2], axis=0), axis=1))
        ),
        "final_distance": final_dist,
        "n_bans": len(banned),
        "q_hist": q_arr,
        "v_hist": np.array(v_hist),
        "w_hist": np.array(w_hist),
        "memory": memory,
    }
