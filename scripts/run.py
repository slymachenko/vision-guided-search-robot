"""
Main entry point for robot simulation.

Scenarios 1 and 2 run Open-Loop (orange) and Closed-Loop (blue) side-by-side in Swift;
scenario 3 runs the search with limited perception (virtual camera).

Usage:
    python scripts/run.py -s 2 -n 10 --speed-factor 5.0     # 10 random arenas
    python scripts/run.py -s 1 --fixed -p 1.0               # the fixed arena
"""

import argparse
import time
from pathlib import Path

import numpy as np

from visero.env.arena import get_fixed_scenario, generate_random_scenario
from visero.env.swift_env import (
    init_swift,
    load_scenario_in_swift,
    create_robot_marker,
    update_robot_pose,
    close_swift_env,
)
from visero.control.planner import plan_path
from visero.control.open_loop import plan_open_loop
from visero.sim.simulation import run_dual_sim, run_scenario3_sim
from visero.sim.analysis import (
    plot_trajectories_2d,
    plot_metrics_comparison,
    plot_scenario3_2d,
)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if value < 0.0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the robot simulation in Swift and save the analysis figures.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-s",
        "--scenario",
        type=int,
        choices=(1, 2, 3),
        required=True,
        help="Simulation scenario: 1 = ideal, 2 = noisy (actuation errors, start offset, "
        "sensor noise), 3 = search with limited perception (virtual camera)",
    )
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Run only the fixed arena instead of random arenas",
    )
    parser.add_argument(
        "-n",
        "--n-seeds",
        type=_positive_int,
        default=5,
        help="Number of random arenas (seeds 0..N-1); ignored with --fixed",
    )
    parser.add_argument(
        "--speed-factor",
        type=_positive_float,
        default=3.0,
        help="Swift playback speed-up (1.0 = real time)",
    )
    parser.add_argument(
        "-p",
        "--pause-between",
        type=_non_negative_float,
        default=2.0,
        help="Pause in seconds after each arena, to observe the final pose",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("outputs/figures"),
        help="Directory where the figures are saved",
    )
    return parser.parse_args()


def run_scenario3(args):
    print("RUNNING SCENARIO 3: SEARCH WITH LIMITED PERCEPTION (virtual camera)")

    swift_state = init_swift()
    env = swift_state["env"]
    robot_vis = create_robot_marker(env, color=(0.2, 0.5, 0.9, 1.0))
    k_v_err, k_w_err = 0.95, 1.05  # same actuation errors as scenario 2

    try:
        if args.fixed:
            q_start, obstacles, objective = get_fixed_scenario()
            scenarios = [("fixed", q_start, obstacles, objective)]
        else:
            scenarios = []
            for s in range(args.n_seeds):
                q_start, obstacles, objective = generate_random_scenario(seed=s)
                scenarios.append((f"seed_{s}", q_start, obstacles, objective))

        batch_results = []
        for label, q_start, obstacles, objective in scenarios:
            print(f"\n--- Loading {label} ---")
            load_scenario_in_swift(swift_state, obstacles, objective)
            update_robot_pose(robot_vis, q_start)

            res = run_scenario3_sim(
                q_start,
                obstacles,
                objective,
                k_v_err=k_v_err,
                k_w_err=k_w_err,
                speed_factor=args.speed_factor,
                swift_state=swift_state,
                robot_vis=robot_vis,
            )
            batch_results.append(
                {
                    "label": label,
                    "q_start": q_start,
                    "obstacles": obstacles,
                    "objective": objective,
                    "result": res,
                    "dt": 0.05,
                }
            )

            seen = (
                f"{res['time_detected']:.2f}s"
                if res["time_detected"] is not None
                else "never"
            )
            print(
                f"  Outcome: {res['outcome']} | Reached: {res['reached']} | Target seen: {seen} | "
                f"Time: {res['time']:.2f}s | Path: {res['path_length']:.2f}m | "
                f"Collisions: {res['collisions']} | Bans: {res['n_bans']} | "
                f"Final Dist: {res['final_distance']:.4f}m"
            )
            time.sleep(args.pause_between)

        prefix = "scenario_3_" + ("fixed" if args.fixed else "random_batch")
        plot_scenario3_2d(batch_results, save_path=str(args.out / f"{prefix}_maps.png"))

    except KeyboardInterrupt:
        print("\nSimulation stopped by user.")
    finally:
        close_swift_env(swift_state)


def main():
    args = parse_args()

    # Scenario 3 has its own pipeline and starts its own Swift instance
    if args.scenario == 3:
        run_scenario3(args)
        return

    print(f"RUNNING SCENARIO {args.scenario}: DUAL ROBOT (Open-Loop vs Closed-Loop)")

    swift_state = init_swift()
    env = swift_state["env"]

    # Visual robot markers: orange (open loop) and blue (closed loop)
    robot_ol_vis = create_robot_marker(env, color=(1.0, 0.5, 0.0, 1.0))
    robot_cl_vis = create_robot_marker(env, color=(0.2, 0.5, 0.9, 1.0))

    # Parameter configuration based on SCENARIO
    if args.scenario == 1:
        # Ideal conditions: perfect actuation, no offset
        k_v_err_ol, k_w_err_ol = 1.0, 1.0
        k_v_err_cl, k_w_err_cl = 1.0, 1.0
        initial_offset = np.array([0.0, 0.0, 0.0])
        noise_std = 0.0
    elif args.scenario == 2:
        # Realistic uncertainties: actuation errors, start offset, sensor noise
        # - Open loop suffers wheel drift/miscalibration
        # - Closed loop has same physical imperfections
        k_v_err_ol, k_w_err_ol = k_v_err_cl, k_w_err_cl = (
            0.95,
            1.05,
        )
        initial_offset = np.array(
            [0.03, -0.02, np.deg2rad(4.0)]
        )  # 3cm x, -2cm y, 4 deg yaw offset
        noise_std = 0.003  # 3 mm sensor measurement noise

    try:
        # Each world carries a seed: it generates the random arena and also seeds the
        # measurement-noise generator, so every run is reproducible.
        scenarios = []
        if args.fixed:
            q_start, obstacles, objective = get_fixed_scenario()
            scenarios.append(("fixed", 0, q_start, obstacles, objective))
        else:
            for s in range(args.n_seeds):
                q_start, obstacles, objective = generate_random_scenario(seed=s)
                scenarios.append((f"seed_{s}", s, q_start, obstacles, objective))

        batch_results = []
        for label, seed, q_start, obstacles, objective in scenarios:
            print(f"\n--- Loading {label} ---")
            load_scenario_in_swift(swift_state, obstacles, objective)

            # 1. Plan path for Open Loop with A* and Line-of-Sight
            _, waypoints = plan_path(q_start, objective["center"][:2], obstacles)
            commands_ol = plan_open_loop(q_start, waypoints)

            # 2. Start both robots at the same initial pose (with optional offset for realism)
            q_start_real = q_start + initial_offset
            update_robot_pose(robot_ol_vis, q_start_real)
            update_robot_pose(robot_cl_vis, q_start_real)

            # 3. Run both robots simultaneously in Swift
            print("Simulating Open-Loop (orange) and Closed-Loop (blue) in Swift...")
            results = run_dual_sim(
                q_start=q_start,
                commands_ol=commands_ol,
                obstacles=obstacles,
                objective=objective,
                q_start_real=q_start_real,
                speed_factor=args.speed_factor,
                k_v_err_ol=k_v_err_ol,
                k_w_err_ol=k_w_err_ol,
                k_v_err_cl=k_v_err_cl,
                k_w_err_cl=k_w_err_cl,
                noise_pos_std=noise_std,
                swift_state=swift_state,
                robot_ol_vis=robot_ol_vis,
                robot_cl_vis=robot_cl_vis,
                rng=np.random.default_rng(seed),
            )

            res_ol = results["open_loop"]
            res_cl = results["closed_loop"]

            batch_results.append(
                {
                    "label": label,
                    "q_start": q_start_real,
                    "obstacles": obstacles,
                    "objective": objective,
                    "waypoints": waypoints,
                    "open_loop": res_ol,
                    "closed_loop": res_cl,
                }
            )

            print("\nRESULTS SUMMARY:")
            print(
                f"  Open-Loop (Orange)  -> Reached: {res_ol['reached']} | "
                f"Collisions: {res_ol['collisions']} | Time: {res_ol['time']:.2f}s | "
                f"Path: {res_ol['path_length']:.2f}m | Final Dist: {res_ol['final_distance']:.4f}m"
            )
            print(
                f"  Closed-Loop (Blue)  -> Reached: {res_cl['reached']} | "
                f"Collisions: {res_cl['collisions']} | Time: {res_cl['time']:.2f}s | "
                f"Path: {res_cl['path_length']:.2f}m | Final Dist: {res_cl['final_distance']:.4f}m"
            )

            time.sleep(args.pause_between)

        # Batch analysis and plots
        prefix = f"scenario_{args.scenario}_" + (
            "fixed" if args.fixed else "random_batch"
        )
        plot_trajectories_2d(
            batch_results, save_path=str(args.out / f"{prefix}_trajectories.png")
        )
        plot_metrics_comparison(
            batch_results, dt=0.05, save_path=str(args.out / f"{prefix}_metrics.png")
        )

    except KeyboardInterrupt:
        print("\nSimulation stopped by user.")
    finally:
        close_swift_env(swift_state)


if __name__ == "__main__":
    main()
