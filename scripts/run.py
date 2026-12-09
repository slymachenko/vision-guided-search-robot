"""
CLI of the robot simulation.

Scenarios 1 and 2 run Open-Loop (orange) and Closed-Loop (blue) side-by-side in Swift;
scenario 3 runs the search with limited perception (virtual camera).

Usage:
    python scripts/run.py -s 2 -n 10 --speed-factor 5.0     # 10 random arenas
    python scripts/run.py -s 1 --fixed -p 1.0               # the fixed arena
    python scripts/run.py -s 3 --headless                   # no Swift viewer, figures only
"""

import argparse
from pathlib import Path

from visero.experiments import make_worlds, run_experiment, save_figures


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
        "--seed",
        type=int,
        default=0,
        help="Starting seed for random arenas (default: 0); ignored with --fixed",
    )
    parser.add_argument(
        "-n",
        "--n-seeds",
        type=_positive_int,
        default=5,
        help="Number of random arenas (seeds <seed>..<seed>+N-1); ignored with --fixed",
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
        "--headless",
        action="store_true",
        help="Run without the Swift viewer (no browser, no pauses); only print metrics and save figures",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("outputs/figures"),
        help="Directory where the figures are saved",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    worlds = make_worlds(fixed=args.fixed, seed=args.seed, n_seeds=args.n_seeds)

    try:
        items = run_experiment(
            args.scenario,
            worlds,
            speed_factor=args.speed_factor,
            pause_between=args.pause_between,
            visualize=not args.headless,
        )
    except KeyboardInterrupt:
        print("\nSimulation stopped by user.")
        return

    save_figures(items, args.scenario, args.out, fixed=args.fixed)


if __name__ == "__main__":
    main()
