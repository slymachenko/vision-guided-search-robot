"""
Scenario 3: search for the target with limited perception (virtual camera + exploration memory).
"""

import numpy as np

from visero.config import DT, ROBOT_RADIUS, STOP_DISTANCE
from visero.control.closed_loop import compute_apf_control
from visero.control.exploration import (
    bfs_to_frontier,
    lookahead_point,
    nearby_obstacles,
    objective_done,
    path_is_safe,
    safe_mask,
)
from visero.mapping.exploration_grid import ExplorationGrid
from visero.camera import VirtualCamera
from visero.robot import actuate, make_unicycle
from visero.sim.metrics import CollisionCounter, path_length
from visero.sim.results import SearchResult
from visero.geometry import point_to_start, pose_to_start
from visero.viz.swift_env import SwiftRenderer


def run_search_sim(
    q_start: np.ndarray,
    obstacles: list[dict],
    objective: dict,
    dt: float = DT,
    max_steps: int = 4000,
    k_v_err: float = 1.0,
    k_w_err: float = 1.0,
    stop_distance: float = STOP_DISTANCE,
    renderer: SwiftRenderer | None = None,
) -> SearchResult:
    """
    Scenario 3: search with limited perception (virtual camera + exploration memory).
    - Sense: footprint + camera scan written into the memory (start frame); target remembered once seen.
    - Decide: target phase (T-APF to target) or exploration (BFS path to nearest reachable
      frontier, tracked smoothly via a lookahead point with T-APF).
    - Act: actuate() with actuator errors, unicycle step, collision count against the real world.

    `renderer` (optional) draws the run, e.g. a viz.swift_env.SwiftRenderer with one robot
    marker; without it the simulation runs headless.
    """
    # setup
    robot = make_unicycle(q_start, dt)
    q0 = np.array(q_start, dtype=float)  # start pose = origin of the memory

    camera = VirtualCamera(obstacles, objective["center"][:2])
    memory = ExplorationGrid()

    target_xy = None  # target position (start frame), once seen
    step_detected = None
    path = None  # current BFS path to a frontier (start frame, metres)
    outcome = "max_steps"  # "reached" / "not_found" / "max_steps"

    q_hist = [robot.q.copy()]
    v_hist, w_hist = [], []
    collisions = CollisionCounter(obstacles, objective)

    if renderer is not None:
        renderer.begin(
            dt,
            q_start=q0,
            fov=camera.fov,
            max_range=camera.max_range,
            n_arc_markers=min(7, camera.n_rays),
        )

    for step in range(max_steps):
        # 1. sense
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

        # 2. decide
        obs = nearby_obstacles(memory, pose[:2])

        if target_xy is not None:
            # TARGET PHASE: straight to the target, with stop_distance
            if np.hypot(*(target_xy - pose[:2])) <= stop_distance:
                outcome = "reached"
                break
            v, w, _ = compute_apf_control(pose, target_xy, obs, stop_dist=stop_distance)

        else:
            # EXPLORATION: BFS path to the nearest frontier, followed smoothly with T-APF
            safe = safe_mask(memory)

            if (
                path is None
                or objective_done(memory, safe, path[-1])
                or not path_is_safe(memory, safe, path, pose[:2])
            ):
                path = bfs_to_frontier(memory, safe, pose[:2])
                if path is None:
                    outcome = "not_found"
                    break

            carrot = lookahead_point(path, pose[:2])
            delta = np.asarray(carrot) - pose[:2]
            dist = float(np.hypot(*delta))
            if dist < 1e-6:
                v, w = 0.0, 1.5
            else:
                aim = pose[:2] + delta / dist
                v, w, _ = compute_apf_control(pose, aim, obs, stop_dist=0.0)

        # 3. act
        u = actuate([v, w], k_v_err=k_v_err, k_w_err=k_w_err)
        v_hist.append(u[0])
        w_hist.append(u[1])
        robot.step(u)
        q_hist.append(robot.q.copy())

        # collision check against the REAL world (metrics only, never used to decide)
        collisions.update(robot.q)

        # 4. visualization (optional)
        if renderer is not None:
            renderer.on_step(
                step,
                [robot.q],
                ["target" if target_xy is not None else "explore"],
                grid=memory,
            )

    if renderer is not None:
        renderer.finish([robot.q], grid=memory)

    # results
    true_target = np.array(objective["center"][:2], dtype=float)
    q_arr = np.array(q_hist)
    final_dist = float(np.linalg.norm(true_target - robot.q[:2]))

    return SearchResult(
        outcome=outcome,
        reached=outcome == "reached" and collisions.count == 0,
        target_detected=target_xy is not None,
        time_detected=step_detected * dt if step_detected is not None else None,
        collisions=collisions.count,
        time=len(v_hist) * dt,
        path_length=path_length(q_arr),
        final_distance=final_dist,
        q_hist=q_arr,
        v_hist=np.array(v_hist),
        w_hist=np.array(w_hist),
        memory=memory,
    )
