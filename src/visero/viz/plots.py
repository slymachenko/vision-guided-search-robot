"""
Plotting and performance analysis module (matplotlib).
Generates 2D arena reconstructions and comparative metric charts from experiment results.
"""

import os
from collections.abc import Sequence
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Polygon
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.transforms import Affine2D

from visero.config import ARENA_BOUNDS, DT, PLOT_MARGIN, STOP_DISTANCE, TARGET_RADIUS
from visero.geometry import box_corners
from visero.mapping.cells import UNKNOWN
from visero.sim.results import BatchItem

# Axis limits of the 2D arena plots
X_LIM = (ARENA_BOUNDS[0] - PLOT_MARGIN, ARENA_BOUNDS[1] + PLOT_MARGIN)
Y_LIM = (ARENA_BOUNDS[2] - PLOT_MARGIN, ARENA_BOUNDS[3] + PLOT_MARGIN)


def draw_arena_2d(
    ax: Axes, obstacles: list[dict], objective: dict, q_start: np.ndarray | None = None
) -> None:
    """Draw perimeter walls, box obstacles (with yaw), cylinders and target on a 2D axis."""
    for obs in obstacles:
        if obs["type"] == "cylinder":
            cx, cy = obs["center"][0], obs["center"][1]
            ax.add_patch(Circle((cx, cy), obs["radius"], color="tab:red", alpha=0.5))
        elif obs["type"] == "box":
            world_corners = box_corners(obs)
            is_wall = obs.get("kind") == "wall"
            color = "0.2" if is_wall else "tab:gray"
            alpha = 0.9 if is_wall else 0.6
            ax.add_patch(Polygon(world_corners, closed=True, color=color, alpha=alpha))

    # Target
    tx, ty = objective["center"][0], objective["center"][1]
    tr = objective.get("radius", TARGET_RADIUS)
    ax.add_patch(Circle((tx, ty), tr, color="red", zorder=5))
    ax.plot(tx, ty, "r*", markersize=10, zorder=6, label="Target")

    # Start pose
    if q_start is not None:
        ax.plot(q_start[0], q_start[1], "ko", markersize=6, zorder=6, label="Start")
        # Direction arrow
        dx = 0.08 * np.cos(q_start[2])
        dy = 0.08 * np.sin(q_start[2])
        ax.arrow(
            q_start[0], q_start[1], dx, dy, head_width=0.03, color="black", zorder=6
        )


def plot_trajectories_2d(
    batch_results: Sequence[BatchItem],
    save_path: str = "outputs/figures/trajectories.png",
) -> None:
    """
    Save 2D trajectory reconstructions comparing Open-Loop (orange) vs Closed-Loop (blue).
    Supports single runs or grid layouts for multiple random seeds.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n = len(batch_results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for idx, item in enumerate(batch_results):
        ax = axes[idx]
        obstacles = item.world.obstacles
        objective = item.world.objective
        q_start = item.q_start
        res_ol = item.result.open_loop
        res_cl = item.result.closed_loop
        waypoints = item.waypoints

        # 1. Draw arena layout
        draw_arena_2d(ax, obstacles, objective, q_start)

        # 2. Draw planned A* waypoints
        if waypoints is not None and len(waypoints) > 0:
            wp = np.array(waypoints)
            ax.plot(
                wp[:, 0],
                wp[:, 1],
                "g--o",
                markersize=3,
                lw=1.0,
                alpha=0.5,
                label="A* Plan",
            )

        # 3. Draw executed trajectories
        q_ol = res_ol.q_hist
        q_cl = res_cl.q_hist
        ax.plot(
            q_ol[:, 0],
            q_ol[:, 1],
            color="tab:orange",
            lw=1.8,
            linestyle="--",
            label="Open-Loop",
        )
        ax.plot(
            q_cl[:, 0],
            q_cl[:, 1],
            color="tab:blue",
            lw=1.8,
            linestyle="-",
            label="Closed-Loop",
        )

        label = item.label
        status_ol = "OK" if res_ol.reached else "FAIL"
        status_cl = "OK" if res_cl.reached else "FAIL"

        ax.set_title(
            f"[{label}] OL: {status_ol} (d={res_ol.final_distance:.2f}m) | CL: {status_cl} (d={res_cl.final_distance:.2f}m)",
            fontsize=8.5,
        )
        ax.set_aspect("equal")
        ax.set_xlim(*X_LIM)
        ax.set_ylim(*Y_LIM)
        ax.set_axisbelow(True)
        ax.grid(True, color="0.9", linestyle=":")
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.5)

    # Hide unused subplots
    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 2D trajectory plot: {save_path}")


def plot_metrics_comparison(
    batch_results: Sequence[BatchItem],
    dt: float = DT,
    save_path: str = "outputs/figures/metrics.png",
) -> None:
    """Save quantitative comparison charts between Open-Loop and Closed-Loop."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    labels = [item.label for item in batch_results]
    x = np.arange(len(labels))
    width = 0.35

    # Extract metrics
    dist_ol = [item.result.open_loop.final_distance for item in batch_results]
    dist_cl = [item.result.closed_loop.final_distance for item in batch_results]

    col_ol = [item.result.open_loop.collisions for item in batch_results]
    col_cl = [item.result.closed_loop.collisions for item in batch_results]

    len_ol = [item.result.open_loop.path_length for item in batch_results]
    len_cl = [item.result.closed_loop.path_length for item in batch_results]

    fig, axs = plt.subplot_mosaic(
        [
            ["dist", "len"],
            ["v", "v"],
            ["w", "w"],
            ["theta", "theta"],
        ],
        figsize=(12, 10),
        gridspec_kw={"height_ratios": [1.3, 1, 1, 1]},
    )

    # 1. Final distance from target center
    axs["dist"].bar(x - width / 2, dist_ol, width, label="Open-Loop", color="tab:orange")
    axs["dist"].bar(x + width / 2, dist_cl, width, label="Closed-Loop", color="tab:blue")
    axs["dist"].axhline(
        STOP_DISTANCE,
        color="red",
        linestyle=":",
        label=f"Stop Target ({STOP_DISTANCE}m)",
    )
    axs["dist"].set_title("Final Distance to Target Center")
    axs["dist"].set_ylabel("Distance [m]")
    axs["dist"].set_xticks(x)
    axs["dist"].set_xticklabels(labels)
    axs["dist"].legend(fontsize=8)
    axs["dist"].grid(True, axis="y", color="0.9")

    # 2. Path length traveled
    ol = axs["len"].bar(x - width / 2, len_ol, width, label="Open-Loop", color="tab:orange")
    cl = axs["len"].bar(x + width / 2, len_cl, width, label="Closed-Loop", color="tab:blue")
    axs["len"].bar_label(ol, labels=col_ol, padding=2, fontsize=8)
    axs["len"].bar_label(cl, labels=col_cl, padding=2, fontsize=8)
    axs["len"].margins(y=0.15)
    axs["len"].set_title("Trajectory Length (collisions on top)")
    axs["len"].set_ylabel("Meters [m]")
    axs["len"].set_xticks(x)
    axs["len"].set_xticklabels(labels)
    axs["len"].legend(fontsize=8)
    axs["len"].grid(True, axis="y", color="0.9")

    # 3. Control inputs v(t), w(t) and orientation theta(t) for trial 0
    if len(batch_results) > 0:
        res0_ol = batch_results[0].result.open_loop
        res0_cl = batch_results[0].result.closed_loop

        t_ol = np.arange(len(res0_ol.v_hist)) * dt
        t_cl = np.arange(len(res0_cl.v_hist)) * dt
        tq_ol = np.arange(len(res0_ol.q_hist)) * dt
        tq_cl = np.arange(len(res0_cl.q_hist)) * dt

        # 3a. Linear velocity v(t)
        axs["v"].plot(
            t_ol,
            res0_ol.v_hist,
            color="tab:orange",
            linestyle="--",
            label="v OL (turn-drive)",
        )
        axs["v"].plot(
            t_cl, res0_cl.v_hist, color="tab:blue", label="v CL (smooth APF)"
        )
        axs["v"].set_title(f"Linear Velocity v(t) - {labels[0]}")
        axs["v"].set_ylabel("Velocity [m/s]")

        # 3b. Angular velocity w(t)
        axs["w"].plot(
            t_ol,
            res0_ol.w_hist,
            color="tab:orange",
            linestyle="--",
            label="w OL (turn-drive)",
        )
        axs["w"].plot(
            t_cl, res0_cl.w_hist, color="tab:blue", label="w CL (smooth APF)"
        )
        axs["w"].set_title(f"Angular Velocity w(t) - {labels[0]}")
        axs["w"].set_ylabel("Velocity [rad/s]")

        # 3c. Orientation theta(t) wrapped in [-pi, pi]
        th_ol = np.arctan2(np.sin(res0_ol.q_hist[:, 2]), np.cos(res0_ol.q_hist[:, 2]))
        th_cl = np.arctan2(np.sin(res0_cl.q_hist[:, 2]), np.cos(res0_cl.q_hist[:, 2]))
        axs["theta"].plot(
            tq_ol,
            th_ol,
            color="tab:orange",
            linestyle="--",
            label="θ OL (turn-drive)",
        )
        axs["theta"].plot(
            tq_cl,
            th_cl,
            color="tab:blue",
            label="θ CL (smooth APF)",
        )
        axs["theta"].set_title(f"Orientation θ(t) - {labels[0]}")
        axs["theta"].set_ylabel("Angle [rad]")
        axs["theta"].set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        axs["theta"].set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])

        for key in ("v", "w", "theta"):
            axs[key].legend(fontsize=8)
            axs[key].grid(True, color="0.9")
        axs["theta"].set_xlabel("Time [s]")

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved metrics summary plot: {save_path}")


def plot_scenario3_2d(
    batch_results: Sequence[BatchItem],
    save_path: str = "outputs/figures/scenario3_maps.png",
) -> None:
    """
    Save one panel per arena: explored memory (grey unknown, white free, black occupied),
    real obstacles, robot path (green exploring, blue after the target was seen), start and target.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n = len(batch_results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for idx, item in enumerate(batch_results):
        ax = axes[idx]
        res = item.result
        q0 = np.asarray(item.q_start, dtype=float)
        memory = res.memory

        # 1. Memory as an image, placed in the start frame and rotated/translated into the arena frame
        cmap = ListedColormap(["0.75", "white", "black"])  # UNKNOWN, FREE, OCCUPIED
        to_arena = Affine2D().rotate(q0[2]).translate(q0[0], q0[1]) + ax.transData
        ax.imshow(
            memory.grid,
            origin="lower",
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
            extent=(memory.x_min, memory.x_max, memory.y_min, memory.y_max),
            transform=to_arena,
            zorder=0,
        )

        # 2. Real obstacles, start and target on top
        draw_arena_2d(ax, item.world.obstacles, item.world.objective, q0)

        # 3. Robot path: green while exploring, blue after detection
        q = res.q_hist
        if res.time_detected is not None:
            k = int(round(res.time_detected / item.dt))
        else:
            k = len(q)
        ax.plot(
            q[: k + 1, 0],
            q[: k + 1, 1],
            color="tab:green",
            lw=1.6,
            label="Exploring",
            zorder=4,
        )
        if k < len(q):
            ax.plot(
                q[k:, 0],
                q[k:, 1],
                color="tab:blue",
                lw=1.6,
                label="Approaching",
                zorder=4,
            )
            ax.plot(
                q[k, 0],
                q[k, 1],
                "o",
                color="tab:blue",
                markersize=6,
                zorder=6,
                label="Target seen",
            )

        status = "OK" if res.reached else res.outcome.upper()
        seen = f"{res.time_detected:.1f}s" if res.time_detected is not None else "never"
        ax.set_title(
            f"[{item.label}] {status} | seen {seen} | total {res.time:.1f}s | coll {res.collisions}",
            fontsize=8.5,
        )
        ax.set_aspect("equal")
        ax.set_xlim(*X_LIM)
        ax.set_ylim(*Y_LIM)
        ax.legend(fontsize=7, loc="lower right")

    for ax in axes[n:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_scenario3_metrics(
    batch_results: Sequence[BatchItem],
    dt: float = DT,
    save_path: str = "outputs/figures/scenario3_metrics.png",
) -> None:
    """Save quantitative metrics and velocity profiles for Scenario 3 (search)."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    labels = [item.label for item in batch_results]
    x = np.arange(len(labels))
    width = 0.5

    lengths = [item.result.path_length for item in batch_results]
    cols = [item.result.collisions for item in batch_results]
    mapped_area = [
        float(np.sum(item.result.memory.grid != UNKNOWN)) * (item.result.memory.res**2)
        for item in batch_results
    ]
    t_exp = [
        item.result.time_detected
        if item.result.time_detected is not None
        else item.result.time
        for item in batch_results
    ]
    t_app = [item.result.time - te for item, te in zip(batch_results, t_exp)]

    fig, axs = plt.subplot_mosaic(
        [
            ["len", "area", "time"],
            ["v", "v", "v"],
            ["w", "w", "w"],
            ["theta", "theta", "theta"],
        ],
        figsize=(12, 10),
        gridspec_kw={"height_ratios": [1.3, 1, 1, 1]},
    )

    # 1. Trajectory length + collisions
    bars = axs["len"].bar(x, lengths, width, color="tab:blue")
    axs["len"].bar_label(bars, labels=cols, padding=2, fontsize=8)
    axs["len"].margins(y=0.15)
    axs["len"].set_title("Trajectory Length (collisions on top)")
    axs["len"].set_ylabel("Meters [m]")

    # 2. Total mapped area
    axs["area"].bar(x, mapped_area, width, color="tab:orange")
    axs["area"].set_title("Mapped Area")
    axs["area"].set_ylabel("Area [m²]")

    # 3. Mission time (Exploring + Approaching stacked)
    axs["time"].bar(x, t_exp, width, label="Exploring", color="tab:green")
    axs["time"].bar(
        x, t_app, width, bottom=t_exp, label="Approaching", color="tab:blue"
    )
    axs["time"].set_title("Mission Time")
    axs["time"].set_ylabel("Time [s]")
    axs["time"].legend(fontsize=8)

    for key in ("len", "area", "time"):
        axs[key].set_xticks(x)
        axs[key].set_xticklabels(labels)
        axs[key].grid(True, axis="y", color="0.9")

    # 4. Velocity profiles v(t), w(t) and orientation theta(t) for trial 0
    if len(batch_results) > 0:
        res0 = batch_results[0].result
        t = np.arange(len(res0.v_hist)) * dt
        tq = np.arange(len(res0.q_hist)) * dt

        axs["v"].plot(t, res0.v_hist, color="tab:blue", label="v(t)")
        axs["v"].set_title(f"Linear Velocity v(t) - {labels[0]}")
        axs["v"].set_ylabel("Velocity [m/s]")

        axs["w"].plot(t, res0.w_hist, color="tab:blue", label="w(t)")
        axs["w"].set_title(f"Angular Velocity w(t) - {labels[0]}")
        axs["w"].set_ylabel("Velocity [rad/s]")

        th = np.arctan2(np.sin(res0.q_hist[:, 2]), np.cos(res0.q_hist[:, 2]))
        axs["theta"].plot(tq, th, color="tab:blue", label="θ(t)")
        axs["theta"].set_title(f"Orientation θ(t) - {labels[0]}")
        axs["theta"].set_ylabel("Angle [rad]")
        axs["theta"].set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        axs["theta"].set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])

        for key in ("v", "w", "theta"):
            if res0.time_detected is not None:
                axs[key].axvline(
                    res0.time_detected,
                    color="tab:red",
                    linestyle="--",
                    label=f"Target seen ({res0.time_detected:.1f}s)",
                )
            axs[key].legend(fontsize=8)
            axs[key].grid(True, color="0.9")
        axs["theta"].set_xlabel("Time [s]")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")
