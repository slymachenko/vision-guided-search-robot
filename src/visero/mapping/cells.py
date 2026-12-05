"""
Cell states shared by every grid in visero (planning grid, camera ground truth,
exploration memory), so a cell value means the same thing everywhere.
"""

from enum import IntEnum


class CellState(IntEnum):
    """Possible states for each cell in a grid."""

    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2


UNKNOWN = CellState.UNKNOWN
FREE = CellState.FREE
OCCUPIED = CellState.OCCUPIED
