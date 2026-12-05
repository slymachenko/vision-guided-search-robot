# sim2real-vision-search

## Our Project Idea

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

```
├── pyproject.toml
├── README.md
├── scripts
│   └── run                       # Entry point for simulation running
└── src
    └── visero
        ├── control/
        │   ├── planner.py        # A* path planning on 2D occupancy grid + LOS pruning
        │   ├── open_loop.py      # Open-loop turn-drive-turn planner and actuation model
        │   └── closed_loop.py    # Closed-loop go-to-point + APF obstacle avoidance controller
        ├── env/
        │   ├── arena.py          # Arena geometry, obstacle definitions, collision detection and scenario generation
        │   └── swift_env.py      # Swift 3D visualization manager
        └── sim/
            ├── simulation.py     # Open and closed-loop simulation of the robot in the arena, simultaneously
            └── analysis.py       # Matplotlib plots and metrics
```
