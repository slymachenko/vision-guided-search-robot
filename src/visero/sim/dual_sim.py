"""
Scenarios 1 and 2: open-loop and closed-loop robot simulated side by side in the same world.
"""

import numpy as np

from visero.config import DT, REACH_TOLERANCE, ROBOT_RADIUS, STOP_DISTANCE
from visero.control.closed_loop import compute_apf_control
from visero.robot import actuate, make_unicycle
from visero.sim.metrics import CollisionCounter, path_length
from visero.viz.swift_env import SwiftRenderer
from visero.sim.results import DualResult, RunResult


def run_dual_sim(
    q_start: np.ndarray,
    commands_ol: list[tuple[float, float, int]],
    obstacles: list[dict],
    objective: dict,
    q_start_real: np.ndarray | None = None,
    dt: float = DT,
    k_v_err_ol: float = 1.0,
    k_w_err_ol: float = 1.0,
    k_v_err_cl: float = 1.0,
    k_w_err_cl: float = 1.0,
    noise_pos_std: float = 0.0,
    stop_distance: float = STOP_DISTANCE,
    max_steps: int = 1500,
    rng: np.random.Generator | None = None,
    renderer: SwiftRenderer | None = None,
) -> DualResult:
    """
    Simulate the Open-Loop (orange) and Closed-Loop (blue) robots simultaneously.

    - Open loop replays the precomputed turn-drive-turn `commands_ol`.
    - Closed loop runs the APF controller on noisy position measurements.
    Both start at `q_start_real` (defaults to `q_start`) and share the actuation errors.

    `rng` is the random generator used for the closed-loop position measurement noise.
    Pass a seeded generator (e.g. np.random.default_rng(seed)) for reproducible runs;
    if None, a fresh unseeded generator is created.

    `renderer` (optional) draws the run, e.g. a viz.swift_env.SwiftRenderer with two robot
    markers (open loop first); without it the simulation runs headless.
    """
    if rng is None:
        rng = np.random.default_rng()

    # 1. Initialize kinematics for both robots
    real_start = q_start if q_start_real is None else q_start_real

    robot_ol = make_unicycle(real_start, dt)
    robot_cl = make_unicycle(real_start, dt)

    target_xy = np.array(objective["center"][:2], dtype=float)

    # Flatten open-loop commands into step-by-step array
    ol_steps = []
    for v, w, n in commands_ol:
        ol_steps.extend([[v, w]] * n)

    # Histories and collision debouncing
    q_hist_ol = [robot_ol.q.copy()]
    q_hist_cl = [robot_cl.q.copy()]
    v_hist_ol, w_hist_ol = [], []
    v_hist_cl, w_hist_cl = [], []

    col_ol = CollisionCounter(obstacles, objective)
    col_cl = CollisionCounter(obstacles, objective)

    if renderer is not None:
        renderer.begin(dt)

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
                col_ol.update(robot_ol.q)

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
                col_cl.update(robot_cl.q)

        # --- C. Visualization (optional): breadcrumbs only for robots still moving ---
        if renderer is not None:
            renderer.on_step(
                step,
                [robot_ol.q, robot_cl.q],
                [None if ol_done else "open_loop", None if cl_done else "closed_loop"],
            )

        # Stop early if both robots have completed their task
        if ol_done and cl_done:
            break

    if renderer is not None:
        renderer.finish([robot_ol.q, robot_cl.q])

    # Compile results
    q_arr_ol = np.array(q_hist_ol)
    q_arr_cl = np.array(q_hist_cl)
    final_dist_ol = float(np.linalg.norm(target_xy - robot_ol.q[:2]))
    final_dist_cl = float(np.linalg.norm(target_xy - robot_cl.q[:2]))

    return DualResult(
        open_loop=RunResult(
            reached=(final_dist_ol <= REACH_TOLERANCE) and (col_ol.count == 0),
            collisions=col_ol.count,
            time=len(v_hist_ol) * dt,
            path_length=path_length(q_arr_ol),
            final_distance=final_dist_ol,
            q_hist=q_arr_ol,
            v_hist=np.array(v_hist_ol),
            w_hist=np.array(w_hist_ol),
        ),
        closed_loop=RunResult(
            reached=(final_dist_cl <= REACH_TOLERANCE) and (col_cl.count == 0),
            collisions=col_cl.count,
            time=len(v_hist_cl) * dt,
            path_length=path_length(q_arr_cl),
            final_distance=final_dist_cl,
            q_hist=q_arr_cl,
            v_hist=np.array(v_hist_cl),
            w_hist=np.array(w_hist_cl),
        ),
    )
