"""Sudoku solver: bitmask constraint tracking + backtracking with the
minimum-remaining-values heuristic.

A grid is a 9x9 list of lists of ints, 0 meaning empty.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

Grid = List[List[int]]

_ALL = 0x1FF  # bits 0..8 represent digits 1..9


MAX_NODES = 2_000_000  # search budget; far above what real puzzles need


class SolverBudgetExceeded(RuntimeError):
    """The search took too many steps (pathological input)."""


class InvalidGrid(ValueError):
    """The grid has the wrong shape, out-of-range values, or conflicting givens."""

    def __init__(self, message: str, conflicts: Optional[list] = None):
        super().__init__(message)
        self.conflicts = conflicts or []


def _box(r: int, c: int) -> int:
    return (r // 3) * 3 + c // 3


def normalize(grid: Sequence[Sequence[int]]) -> Grid:
    """Return a clean copy of ``grid`` or raise InvalidGrid on bad shape/values."""
    if len(grid) != 9 or any(len(row) != 9 for row in grid):
        raise InvalidGrid("Grid must be 9x9.")
    out: Grid = []
    for row in grid:
        new_row = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 9:
                raise InvalidGrid("Cells must be integers from 0 (empty) to 9.")
            new_row.append(v)
        out.append(new_row)
    return out


def find_conflicts(grid: Sequence[Sequence[int]]) -> list:
    """List ``[row, col]`` of every given that repeats in its row, column or box."""
    bad = set()
    units: dict = {}
    for r in range(9):
        for c in range(9):
            v = grid[r][c]
            if v:
                for key in (("r", r, v), ("c", c, v), ("b", _box(r, c), v)):
                    units.setdefault(key, []).append((r, c))
    for cells in units.values():
        if len(cells) > 1:
            bad.update(cells)
    return [list(p) for p in sorted(bad)]


def _setup(grid: Grid):
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    for r in range(9):
        for c in range(9):
            v = grid[r][c]
            if v:
                bit = 1 << (v - 1)
                rows[r] |= bit
                cols[c] |= bit
                boxes[_box(r, c)] |= bit
    return rows, cols, boxes


def _search(grid: Grid, rows, cols, boxes, limit: int, found: list, budget: list) -> None:
    """Fill ``grid`` in place; append a copy to ``found`` per solution until ``limit``."""
    budget[0] -= 1
    if budget[0] < 0:
        raise SolverBudgetExceeded("Puzzle is too hard to solve in the allotted effort.")
    best = None
    best_mask = 0
    best_count = 10
    for r in range(9):
        for c in range(9):
            if grid[r][c] == 0:
                mask = _ALL & ~(rows[r] | cols[c] | boxes[_box(r, c)])
                count = bin(mask).count("1")
                if count < best_count:
                    best, best_mask, best_count = (r, c), mask, count
                    if count <= 1:
                        break
        if best_count <= 1:
            break

    if best is None:
        found.append([row[:] for row in grid])
        return
    if best_count == 0:
        return

    r, c = best
    b = _box(r, c)
    mask = best_mask
    while mask and len(found) < limit:
        bit = mask & -mask
        mask ^= bit
        grid[r][c] = bit.bit_length()
        rows[r] |= bit
        cols[c] |= bit
        boxes[b] |= bit
        _search(grid, rows, cols, boxes, limit, found, budget)
        rows[r] ^= bit
        cols[c] ^= bit
        boxes[b] ^= bit
        grid[r][c] = 0


def solutions(grid: Sequence[Sequence[int]], limit: int = 2) -> List[Grid]:
    """Return up to ``limit`` distinct solutions. Raises InvalidGrid on bad input."""
    g = normalize(grid)
    conflicts = find_conflicts(g)
    if conflicts:
        raise InvalidGrid("Some given digits conflict with each other.", conflicts)
    rows, cols, boxes = _setup(g)
    found: List[Grid] = []
    _search(g, rows, cols, boxes, limit, found, [MAX_NODES])
    return found


def solve(grid: Sequence[Sequence[int]]) -> Optional[Grid]:
    """Return one solution, or None if the puzzle has none."""
    found = solutions(grid, limit=1)
    return found[0] if found else None


def count_solutions(grid: Sequence[Sequence[int]], limit: int = 2) -> int:
    return len(solutions(grid, limit=limit))


def is_complete_and_valid(grid: Sequence[Sequence[int]]) -> bool:
    """True when every cell is 1-9 and no unit repeats a digit."""
    try:
        g = normalize(grid)
    except InvalidGrid:
        return False
    if any(v == 0 for row in g for v in row):
        return False
    return not find_conflicts(g)
