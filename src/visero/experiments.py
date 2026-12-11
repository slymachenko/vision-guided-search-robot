"""
Experiment runner: builds the worlds, runs a scenario on each of them (optionally drawn in
Swift), prints a summary per world and saves the analysis figures.

This is the package entry point used by scripts/run.py:

    worlds = make_worlds(fixed=False, n_seeds=5)
    items = run_experiment(2, worlds, speed_factor=3.0)
    save_figures(items, 2, Path("outputs/figures"), fixed=False)
"""

import numpy as np
from collections.abc import Sequence
from pathlib import Path
import time

from visero.config import DT, SCENARIOS, ScenarioConfig
from visero.control.open_loop import plan_open_loop
from visero.control.planner import plan_path
from visero.arena import World, generate_random_scenario, get_fixed_scenario
from visero.sim.dual_sim import run_dual_sim
from visero.sim.results import BatchItem, DualResult, SearchResult
from visero.sim.search_sim import run_search_sim
from visero.viz.swift_env import SwiftRenderer

TITLES = {
    "dual": "DUAL ROBOT (Open-Loop vs Closed-Loop)",
    "search": "SEARCH WITH LIMITED PERCEPTION (virtual camera)",
}


def make_worlds(fixed: bool, seed: int, n_seeds: int) -> list[World]:
    """The fixed arena (seed 0), or random arenas for seeds <seed>..<seed>+n_seeds-1."""
    if fixed:
        q_start, obstacles, objective = get_fixed_scenario()
        return [World("fixed", 0, q_start, obstacles, objective)]
    worlds = []
    for s in range(seed, seed + n_seeds):
        q_start, obstacles, objective = generate_random_scenario(seed=s)
        worlds.append(World(f"seed_{s}", s, q_start, obstacles, objective))
    return worlds


def run_world(
    cfg: ScenarioConfig, world: World, renderer: SwiftRenderer | None = None
) -> BatchItem:
    """
    Run one scenario on one world and return its BatchItem.
    `renderer` is an optional viz.swift_env.SwiftRenderer (one marker for "search",
    two for "dual": open loop first); without it the run is headless.
    """
    if cfg.kind == "search":
        if renderer is not None:
            renderer.load_world(world.obstacles, world.objective, [world.q_start])
        result = run_search_sim(
            world.q_start,
            world.obstacles,
            world.objective,
            dt=DT,
            k_v_err=cfg.k_v_err,
            k_w_err=cfg.k_w_err,
            renderer=renderer,
        )
        return BatchItem(world=world, q_start=world.q_start, dt=DT, result=result)

    # 1. Plan path for Open Loop with A* and Line-of-Sight
    _, waypoints = plan_path(
        world.q_start, world.objective["center"][:2], world.obstacles
    )
    commands_ol = plan_open_loop(world.q_start, waypoints)

    # 2. Start both robots at the same initial pose (with optional offset for realism)
    q_start_real = world.q_start + np.array(cfg.initial_offset)
    if renderer is not None:
        renderer.load_world(
            world.obstacles, world.objective, [q_start_real, q_start_real]
        )
        print("Simulating Open-Loop (orange) and Closed-Loop (blue) in Swift...")

    # 3. Run both robots simultaneously; open and closed loop share the same imperfections.
    #    The world seed also seeds the measurement noise, so every run is reproducible.
    result = run_dual_sim(
        q_start=world.q_start,
        commands_ol=commands_ol,
        obstacles=world.obstacles,
        objective=world.objective,
        q_start_real=q_start_real,
        dt=DT,
        k_v_err_ol=cfg.k_v_err,
        k_w_err_ol=cfg.k_w_err,
        k_v_err_cl=cfg.k_v_err,
        k_w_err_cl=cfg.k_w_err,
        noise_pos_std=cfg.noise_std,
        rng=np.random.default_rng(world.seed),
        renderer=renderer,
    )
    return BatchItem(
        world=world, q_start=q_start_real, dt=DT, result=result, waypoints=waypoints
    )


def print_summary(item: BatchItem) -> None:
    """Print the metrics of one world."""
    res = item.result
    if isinstance(res, SearchResult):
        seen = f"{res.time_detected:.2f}s" if res.time_detected is not None else "never"
        print(
            f"  Outcome: {res.outcome} | Reached: {res.reached} | Target seen: {seen} | "
            f"Time: {res.time:.2f}s | Path: {res.path_length:.2f}m | "
            f"Collisions: {res.collisions} | Bans: {res.n_bans} | "
            f"Final Dist: {res.final_distance:.4f}m"
        )
        return

    assert isinstance(res, DualResult)
    print("\nRESULTS SUMMARY:")
    for name, r in (
        ("Open-Loop (Orange) ", res.open_loop),
        ("Closed-Loop (Blue) ", res.closed_loop),
    ):
        print(
            f"  {name} -> Reached: {r.reached} | "
            f"Collisions: {r.collisions} | Time: {r.time:.2f}s | "
            f"Path: {r.path_length:.2f}m | Final Dist: {r.final_distance:.4f}m"
        )


def run_experiment(
    scenario: int,
    worlds: Sequence[World],
    *,
    speed_factor: float = 3.0,
    pause_between: float = 2.0,
    visualize: bool = True,
) -> list[BatchItem]:
    """
    Run scenario `scenario` (a key of config.SCENARIOS) on every world and print a summary
    per world. With `visualize`, the runs are drawn in one Swift tab, with a pause of
    `pause_between` seconds after each world; the tab is closed at the end, also when the
    run is interrupted (KeyboardInterrupt propagates to the caller).
    """
    cfg = SCENARIOS[scenario]
    print(f"RUNNING SCENARIO {scenario}: {TITLES[cfg.kind]}")

    renderer = None
    if visualize:
        # Imported here so headless runs do not need Swift
        from visero.viz.swift_env import BLUE, ORANGE, SwiftRenderer

        colors = [BLUE] if cfg.kind == "search" else [ORANGE, BLUE]
        renderer = SwiftRenderer(robot_colors=colors, speed_factor=speed_factor)

    items = []
    try:
        for world in worlds:
            print(f"\n--- Loading {world.label} ---")
            item = run_world(cfg, world, renderer)
            items.append(item)
            print_summary(item)
            if visualize:
                time.sleep(pause_between)
    finally:
        if renderer is not None:
            renderer.close()

    dual_results = [
        item.result for item in items if isinstance(item.result, DualResult)
    ]
    if dual_results:
        print(f"\nBATCH SUMMARY ({len(dual_results)} runs):")
        for name, runs in (
            ("Open-Loop", [result.open_loop for result in dual_results]),
            ("Closed-Loop", [result.closed_loop for result in dual_results]),
        ):
            successes = sum(run.reached for run in runs)
            collision_free = sum(run.collisions == 0 for run in runs)
            total = len(runs)
            avg_time = sum(run.time for run in runs) / total
            avg_path_length = sum(run.path_length for run in runs) / total
            print(
                f"  {name}: Success {successes}/{total} "
                f"({100 * successes / total:.1f}%) | "
                f"Collision-free {collision_free}/{total} "
                f"({100 * collision_free / total:.1f}%) | "
                f"Avg time {avg_time:.2f}s | "
                f"Avg path length {avg_path_length:.2f}m"
            )

    search_results = [
        item.result for item in items if isinstance(item.result, SearchResult)
    ]
    if search_results:
        total = len(search_results)
        successes = sum(result.reached for result in search_results)
        detected = [
            result.time_detected
            for result in search_results
            if result.time_detected is not None
        ]
        mean_detection = sum(detected) / len(detected) if detected else None
        mean_time = sum(result.time for result in search_results) / total
        mean_path_length = sum(result.path_length for result in search_results) / total
        total_collisions = sum(result.collisions for result in search_results)

        detection_text = (
            f"{mean_detection:.2f}s ({len(detected)}/{total} detected)"
            if mean_detection is not None
            else f"n/a (0/{total} detected)"
        )
        print(f"\nSEARCH BATCH SUMMARY ({total} runs):")
        print(
            f"  Success: {successes}/{total} ({100 * successes / total:.1f}%) | "
            f"Total collisions: {total_collisions} | "
            f"Mean time before detection: {detection_text} | "
            f"Mean total time: {mean_time:.2f}s | "
            f"Mean path length: {mean_path_length:.2f}m"
        )

    return items


def save_figures(
    items: Sequence[BatchItem], scenario: int, out_dir: Path, fixed: bool
) -> list[Path]:
    """Save the analysis figures of an experiment into `out_dir` and return their paths."""
    from visero.viz.plots import (
        plot_metrics_comparison,
        plot_scenario3_2d,
        plot_scenario3_metrics,
        plot_trajectories_2d,
    )

    out_dir = Path(out_dir)
    prefix = f"scenario_{scenario}_" + ("fixed" if fixed else "random_batch")
    if SCENARIOS[scenario].kind == "search":
        paths = [out_dir / f"{prefix}_maps.png", out_dir / f"{prefix}_metrics.png"]
        plot_scenario3_2d(items, save_path=str(paths[0]))
        plot_scenario3_metrics(items, dt=items[0].dt, save_path=str(paths[1]))
        return paths

    paths = [out_dir / f"{prefix}_trajectories.png", out_dir / f"{prefix}_metrics.png"]
    plot_trajectories_2d(items, save_path=str(paths[0]))
    plot_metrics_comparison(items, dt=items[0].dt, save_path=str(paths[1]))
    return paths
