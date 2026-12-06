# Vision Guided Search Robot

[Project Proposal: Vision Guided Search Robot](docs/project_proposal_vision_guided_search_robot.md)

## Setup

> [!NOTE]
> The repository also includes a Conda environment specification in [`environment.yaml`](environment.yaml):
>
> ```bash
> conda env create -f environment.yml
> conda activate visero
> ```

Install the package with its dependencies:

```bash
pip install -e .
```

## Usage

Run the simulation using desired configuration:

```bash
# Run 10 random arenas (seeds 0-9) in the noisy scenario at 5x speed
python scripts/run.py -s 2 -n 10 --speed-factor 5.0

# Run on the fixed arena with a 1-second pause between worlds
python scripts/run.py -s 1 --fixed -p 1.0

# Scenario 3 (search with limited perception), figures saved to a custom directory
python scripts/run.py -s 3 --fixed --out outputs/figures/run_01
```

| Option | Default | Meaning |
| --- | --- | --- |
| `-s`, `--scenario {1,2,3}` | required | 1 = ideal, 2 = noisy, 3 = search with limited perception |
| `--fixed` | off | Run only the fixed arena instead of random arenas |
| `-n`, `--n-seeds N` | 5 | Number of random arenas (seeds 0..N-1); ignored with `--fixed` |
| `--speed-factor X` | 3.0 | Swift playback speed-up (1.0 = real time) |
| `-p`, `--pause-between S` | 2.0 | Pause in seconds after each arena |
| `-o`, `--out DIR` | `outputs/figures` | Directory where the figures are saved |

## Repository Structure

```bash
├── pyproject.toml
├── README.md
├── project_proposal_vision_guided_search_robot.md
├── scripts
│   └── run.py  # CLI: argparse + calls visero.experiments
└── src
    └── visero
        ├── config.py  # Shared constants + scenario configs
        ├── geometry.py  # 2D geometry helpers
        ├── arena.py  # World, obstacles, collision detection, fixed and random scenarios
        ├── robot.py  # Unicycle model factory + actuation-error model
        ├── camera.py  # Virtual camera: ray-cast scan + target detection
        ├── experiments.py  # Package entry point: make_worlds, run_experiment, save_figures
        ├── mapping/
        │   ├── cells.py  # CellState (UNKNOWN / FREE / OCCUPIED) shared by all grids
        │   ├── occupancy_grid.py # Fixed arena grid with inflated obstacles (planner, camera ground truth)
        │   └── exploration_grid.py # Memory grid of the search robot
        ├── control/
        │   ├── planner.py  # A* path planning on the occupancy grid + LOS pruning
        │   ├── open_loop.py  # Open-loop turn-drive-turn planner
        │   ├── closed_loop.py  # Closed-loop go-to-point + APF obstacle avoidance controller
        │   └── exploration.py  # Frontier exploration: safe mask, BFS to frontier, stuck detection
        ├── sim/  # headless simulation loops
        │   ├── dual_sim.py  # Open and closed loop side by side
        │   ├── search_sim.py  # Search with limited perception
        │   ├── metrics.py  # Collision counter, path length
        │   └── results.py  # Results related dataclasses
        └── viz/
            ├── swift_env.py  # Swift 3D scene + SwiftRenderer used by the simulation loops
            └── plots.py  # Matplotlib plots and metrics
```
