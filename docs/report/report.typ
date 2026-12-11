#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Vision Guided Search Robot],
  authors: (
    (
      name: "Github: slymachenko, FedePance, NathaFerrari",
    ),
  ),
  figure-supplement: [Fig.],
)

= Introduction

This project studies how a small differential-drive robot can reach, and later search for, a target in a cluttered indoor arena, as a first step towards a low-cost physical robot with a single camera. Two _dual_ scenarios compare open- and closed-loop control with full knowledge of the world. The third, _exploration_, describes the situation where robot must discover obstacles and target.

= System Overview

We built the system using Python and Swift simulator. The arena is a $2 times 2$ m walled square with box and cylinder obstacles and a target. The system provides a fixed layout and seeded random layouts. The $10 times 8$ cm robot follows the unicycle model, integrated with the Euler method at $Delta t = 50$ ms:
$ dot(x) = v cos theta, quad dot(y) = v sin theta, quad dot(theta) = omega . $
Imperfect actuation scales the commands to $(k_v v, k_omega omega)$. A run succeeds if the robot ends within 11 cm of the target center without any collision.

= Dual Scenarios

== Open Loop: Plan, Then Replay

The arena is rasterised into a 2.5 cm occupancy grid whose obstacles are inflated by the robot radius plus a 2 cm margin. A\* search finds a shortest grid path, line-of-sight pruning reduces it to a few waypoints, and these are converted into turn-then-drive commands. The commands are computed once and never corrected.

== Closed Loop: Potential Fields

At every step, the target pulls the feedback robot and nearby obstacles push it away. With $d_g$ the distance to the target and $hat(bold(u))_g$ the unit vector towards it, the attractive force is

$ bold(F)_"att" = k_"att" min(1, d_g) hat(bold(u))_g $

Obstacle $i$ acts only if its clearance $d_i$ (distance from the robot center to its surface, minus the robot radius) is below the influence distance $d_0$. The repulsive magnitude follows from the potential $1/2 k_"rep" (1\/d_i - 1\/d_0)^2$ and is capped:

$ m_i = min(k_"rep" / d_i^2 (1 / d_i - 1 / d_0), 3 k_"att") $

It acts along the outward normal $hat(bold(n))_i$ and along the tangent $hat(bold(t))_i$ that points towards the target side:

$ bold(F) = bold(F)_"att" + sum_(d_i < d_0) m_i (hat(bold(n))_i + alpha hat(bold(t))_i) $

The tangential part makes the robot slide around an obstacle instead of getting stuck. The direction $theta_d$ gives the heading error $e = op("wrap")(theta_d - theta)$, from which the unicycle commands are

$
  omega & = "clip"(k_h e, omega_"max"), \
      v & = v_"max" min(1, norm(bold(F))) max(0, cos e),
$

where sat limits the magnitude. The robot thus turns in place when facing away from $bold(F)$. We use $k_"att" = 1$, $k_"rep" = 0.003$, $d_0 = 5$ cm, $alpha = 0.7$, $k_h = 3$, $v_"max" = 0.3$ m/s and $omega_"max" = 1.8$ rad/s. With these gains $m_i$ reaches its cap at $d_i approx 4.5$ cm, so repulsion switches on sharply.

== Results

The _ideal_ scenario has no disturbances. The _noisy_ one sets $k_v = 0.95$ and $k_omega = 1.05$, offsets the start pose by $(3 "cm", -2 "cm", 4 degree)$, and adds 3 mm noise (standard deviation) to the position measured by the closed loop. @tab:dual summarizes 100 random arenas.

#figure(
  caption: [Dual scenarios over 100 random arenas],
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),
    inset: (x: 4pt, y: 3pt),
    stroke: (x, y) => if y <= 1 { (top: 0.5pt) },
    table.header(
      [],
      table.cell(colspan: 2)[*Ideal*],
      table.cell(colspan: 2)[*Noisy*],
      [*Metric*],
      [Open],
      [Closed],
      [Open],
      [Closed],
    ),
    [Success (%)], [94], [96], [0], [100],
    [Collision-free (%)], [94], [100], [56], [100],
    [Mean time (s)], [7.7], [14.44], [7.7], [12.91],
    [Mean path length (m)], [1.58], [1.67], [1.5], [1.7],
    table.hline(stroke: 0.5pt),
  ),
) <tab:dual>

Without disturbances both methods work well with open loop being faster. With disturbances, open-loop errors accumulate and no run succeeds, while feedback absorbs them. The four closed-loop failures in the ideal case are collision-free deadlocks, the local minima typical of potential fields.

= Exploration Scenario

Here the obstacles, target position and arena size are unknown. The robot repeats a _sense--decide--act_ cycle at every time step, with the actuation errors of the noisy scenario.

== Virtual Camera

Swift provides no native camera sensor, so one is emulated geometrically with a $70 degree$ field of view and 0.85 m range. It casts 53 rays through a hidden ground-truth grid and returns, for each ray, the distance to the first occupied cell. The target is detected only if it is within range, inside the field of view, and not hidden behind an obstacle. No images are rendered or processed.

== Memory Map

Observations are accumulated in an occupancy grid with 2.5 cm cells, each _unknown_, _free_ or _occupied_. Cells crossed by a ray become free, ray end points on obstacles become occupied, and the area under the robot is also marked free. The map is expressed in the frame of the start pose and grows as needed, so no prior arena dimensions are required.

== Frontier-Based Exploration

The central idea is to drive towards the boundary of the known world. A _frontier_ is a free cell adjacent to an unknown one: looking from there is likely to reveal new space. The decision logic is:

+ *Select.* A cell is _safe_ if it is free and farther than about 8.4 cm from every occupied cell. A breadth-first search over safe cells, without cutting obstacle corners, returns the frontier reachable in the fewest grid moves.
+ *Drive.* The potential-field controller steers to that goal. It sees only the memory map: the nearest occupied cell within 15 cm in each of four quadrants acts as a small obstacle. The goal is replaced once it stops being a safe frontier.
+ *Approach.* As soon as the camera sees the final target, its position is stored, exploration ends, and the robot drives to it, stopping within 9 cm from it.

Only the _goal_ of the search path is passed to the controller, not the path itself, so the robot can stall behind an obstacle. There is a Stuck detection safeguard to help: if the robot moves less than 2 cm in 3 s, the current goal is banned and another is selected. When no admissible frontier remains, the bans are cleared once. If there is still none, the target is declared not found. A run is also capped at 200 s.

== Results

#figure(
  grid(
    columns: 2,
    image("scenario_3_fixed_maps.png"), image("scenario_3_random_map.png"),
  ),
  caption: [Exploration runs. White: known free; black: observed obstacle surfaces; grey: unknown. True obstacles are overlaid for reference and are not visible to the robot.],
) <fig:explore>

The target was found and reached without collision in the fixed arena and in all 100 random arenas (@tab:explore). The robot stops exploring once the target is visible, leaving parts of the map unknown (@fig:explore).

#figure(
  caption: [Exploration scenario],
  table(
    columns: (1.5fr, 1fr, 1fr),
    align: (left, center, center),
    inset: (x: 4pt, y: 3pt),
    stroke: none,
    table.hline(stroke: 0.5pt),
    table.header([*Metric*], [*Fixed arena*], [*Random (mean)*]),
    table.hline(stroke: 0.5pt),
    [Success], [1 / 1], [99 / 100],
    [Collisions], [0], [0],
    [Time to detection (s)], [40.28], [25.88],
    [Total time (s)], [48.25], [33.44],
    [Path length (m)], [4.28], [2.57],
    table.hline(stroke: 0.5pt),
  ),
) <tab:explore>

Search dominates the task: about third of the time passes before the target is first seen. Total time ranged from 16 s to 107 s. At least 17 random runs had to ban a goal, so stuck detection is more than a rare fallback.

= Limitations and Conclusion

The most important simplification is that the exploring robot is given its _exact_ pose: actuation errors impact its motion but not its localisation or map. The camera is also noise-free and random obstacles are well spaced. Potential fields implementation while mitigating some problems, still give no guarantee against local minima.

Future work could test using the BFS result not only to select the goal but also as the main path, with the potential field applied over a receding window along it, and compare this with the current goal-only approach in success rate, time, path length and goal bans. Other next steps include tackling limits of current solution by introducing perception noise and possibly moving to Gazebo in order to model camera noise.
