"""
2D exploration grid for Scenario 3: incremental map memory shared between
perception (writes) and exploration / pathfinding (reads).

Coordinates:
- Positions are in the robot START frame: (0, 0) is where the robot was born.
  Converting simulator poses to that frame is the caller's job.
- The arena size is unknown: the grid starts around the first written point and grows
  automatically whenever a cell outside the current bounds is written.
- Indexing is grid[row, col] with row <-> y, col <-> x; methods take (col, row).
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class CellState(IntEnum):
    """Possible states for each cell in the grid."""

    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2


UNKNOWN = CellState.UNKNOWN
FREE = CellState.FREE
OCCUPIED = CellState.OCCUPIED


class ExplorationGrid:
    """Dynamically-expanding 2D grid of UNKNOWN / FREE / OCCUPIED cells."""

    def __init__(self, resolution: float = 0.025, initial_margin: float = 1.25, grow_pad: float = 0.5):
        if resolution <= 0 or initial_margin < 0 or grow_pad < 0:
            raise ValueError("resolution must be positive, margins non-negative.")
        self.res = float(resolution)
        self.initial_margin = float(initial_margin)  # extent created around the first point [m]
        self.grow_pad = float(grow_pad)  # extra space added on each growth [m]
        self.reset()

    def reset(self) -> None:
        """Empty grid: every position reads as UNKNOWN."""
        # Global integer index of the cell at column 0 / row 0. Cells are fixed in the
        # world (cell k covers [k*res, (k+1)*res)), so growing never shifts them.
        self._c0 = 0
        self._r0 = 0
        self.width = 0
        self.height = 0
        self.grid = np.empty((0, 0), dtype=np.uint8)
        self._update_limits()

    def _update_limits(self) -> None:
        """World limits of the grid [m] (read-only info, derived from integer indices)."""
        self.x_min = self._c0 * self.res
        self.y_min = self._r0 * self.res
        self.x_max = (self._c0 + self.width) * self.res
        self.y_max = (self._r0 + self.height) * self.res

    # ------------------------------------------------------------------ #
    # Coordinates
    # ------------------------------------------------------------------ #
    def _global_index(self, v: float) -> int:
        # small epsilon so points exactly on a cell border are always assigned the same way
        return int(np.floor(v / self.res + 1e-9))

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """World (x, y) -> (col, row). Not clipped: check with in_bounds()."""
        return self._global_index(x) - self._c0, self._global_index(y) - self._r0

    def grid_to_world(self, col: int, row: int) -> tuple[float, float]:
        """(col, row) -> world (x, y) of the cell centre."""
        return (
            float((self._c0 + col + 0.5) * self.res),
            float((self._r0 + row + 0.5) * self.res),
        )

    def in_bounds(self, col: int, row: int) -> bool:
        """Return True if (col, row) is inside the grid."""
        return 0 <= col < self.width and 0 <= row < self.height

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #
    def get_state(self, col: int, row: int) -> CellState:
        """State of cell (col, row), or UNKNOWN if out of bounds."""
        if not self.in_bounds(col, row):
            return CellState.UNKNOWN
        return CellState(int(self.grid[row, col]))

    def get_state_at(self, x: float, y: float) -> CellState:
        """State of the cell containing world point (x, y), or UNKNOWN if out of bounds."""
        return self.get_state(*self.world_to_grid(x, y))

    def get_frontiers(self) -> np.ndarray:
        """Return (N, 2) world coordinates of FREE cells adjacent (4-connected) to UNKNOWN cells."""
        free_mask = self.grid == CellState.FREE
        unknown_mask = self.grid == CellState.UNKNOWN

        has_unknown_neighbor = np.zeros_like(free_mask, dtype=bool)
        has_unknown_neighbor[1:, :] |= unknown_mask[:-1, :] #or with shifted matrix
        has_unknown_neighbor[:-1, :] |= unknown_mask[1:, :]
        has_unknown_neighbor[:, 1:] |= unknown_mask[:, :-1]
        has_unknown_neighbor[:, :-1] |= unknown_mask[:, 1:]

        rows, cols = np.nonzero(free_mask & has_unknown_neighbor)
        return self._cells_to_world(cols, rows)

    def get_occupied_positions(self) -> np.ndarray:
        """Return (M, 2) world coordinates of all OCCUPIED cells."""
        rows, cols = np.nonzero(self.grid == CellState.OCCUPIED)
        return self._cells_to_world(cols, rows)

    def _cells_to_world(self, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
        if len(cols) == 0:
            return np.empty((0, 2), dtype=float)
        xs = (self._c0 + cols + 0.5) * self.res
        ys = (self._r0 + rows + 0.5) * self.res
        return np.column_stack((xs, ys))

    # ------------------------------------------------------------------ #
    # Write (world coordinates, grid grows if needed)
    # ------------------------------------------------------------------ #
    def set_free(self, x: float, y: float) -> None:
        """Mark the cell containing (x, y) as FREE unless it is already OCCUPIED."""
        self.ensure_bounds(x, x, y, y)
        col, row = self.world_to_grid(x, y)
        if self.grid[row, col] != CellState.OCCUPIED:
            self.grid[row, col] = CellState.FREE

    def set_occupied(self, x: float, y: float) -> None:
        """Mark the cell containing (x, y) as OCCUPIED."""
        self.ensure_bounds(x, x, y, y)
        col, row = self.world_to_grid(x, y)
        self.grid[row, col] = CellState.OCCUPIED

    def ensure_bounds(self, min_x: float, max_x: float, min_y: float, max_y: float) -> None:
        """
        Make sure the rectangle [min_x, max_x] x [min_y, max_y] is inside the grid.
        Useful to grow once before writing many cells (e.g. a whole camera scan).
        Existing cells keep their values; new cells are UNKNOWN.
        """
        # Needed cell range in global integer indices (inclusive)
        c_lo, c_hi = self._global_index(min_x), self._global_index(max_x)
        r_lo, r_hi = self._global_index(min_y), self._global_index(max_y)

        if self.width == 0:
            m = int(np.ceil(self.initial_margin / self.res))
            self._c0, self._r0 = c_lo - m, r_lo - m
            self.width = c_hi - c_lo + 1 + 2 * m
            self.height = r_hi - r_lo + 1 + 2 * m
            self.grid = np.full((self.height, self.width), CellState.UNKNOWN, dtype=np.uint8)
            self._update_limits()
            return

        if (
            c_lo >= self._c0
            and c_hi < self._c0 + self.width
            and r_lo >= self._r0
            and r_hi < self._r0 + self.height
        ):
            return

        p = int(np.ceil(self.grow_pad / self.res))
        add_left = (self._c0 - c_lo + p) if c_lo < self._c0 else 0
        add_bottom = (self._r0 - r_lo + p) if r_lo < self._r0 else 0
        add_right = (c_hi - (self._c0 + self.width - 1) + p) if c_hi >= self._c0 + self.width else 0
        add_top = (r_hi - (self._r0 + self.height - 1) + p) if r_hi >= self._r0 + self.height else 0

        new_w = self.width + add_left + add_right
        new_h = self.height + add_bottom + add_top
        new_grid = np.full((new_h, new_w), CellState.UNKNOWN, dtype=np.uint8)
        new_grid[add_bottom : add_bottom + self.height, add_left : add_left + self.width] = self.grid

        self._c0 -= add_left
        self._r0 -= add_bottom
        self.width = new_w
        self.height = new_h
        self.grid = new_grid
        self._update_limits()
