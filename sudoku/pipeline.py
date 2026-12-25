"""Photo bytes -> detected grid -> solution, as a JSON-friendly dict."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np

from . import vision
from .classifier import DigitClassifier
from .solver import InvalidGrid, SolverBudgetExceeded, find_conflicts, solutions

LOW_CONFIDENCE = 0.70  # digits below this are flagged for the user to double-check


@dataclass
class Reading:
    grid: list  # 9x9 ints, 0 = empty
    confidence: list  # 9x9 floats, 0.0 for empty cells
    corners: list  # 4x2 floats in the (possibly downscaled) decoded image


@lru_cache(maxsize=1)
def get_classifier() -> DigitClassifier:
    return DigitClassifier()


def read_board(img_bgr: np.ndarray, clf: Optional[DigitClassifier] = None) -> Reading:
    """Locate the board in ``img_bgr`` and read its printed digits."""
    clf = clf or get_classifier()
    corners = vision.find_board_corners(img_bgr)
    if corners is None:
        raise vision.BoardNotFound(
            "Could not find a Sudoku grid. Use a photo where the whole grid is visible and in focus."
        )
    board = vision.warp_board(img_bgr, corners)
    cells = vision.extract_cells(board)

    grid = np.zeros(81, dtype=int)
    conf = np.zeros(81, dtype=float)
    idx = [i for i, c in enumerate(cells) if c is not None]
    if idx:
        digits, probs = clf.predict(np.stack([cells[i] for i in idx]))
        for i, d, p in zip(idx, digits, probs):
            if d != 0:
                grid[i] = int(d)
                conf[i] = float(p)
    return Reading(
        grid=grid.reshape(9, 9).tolist(),
        confidence=np.round(conf, 3).reshape(9, 9).tolist(),
        corners=np.round(corners, 1).tolist(),
    )


def solve_grid(grid) -> dict:
    """Solve a 9x9 grid and describe the outcome.

    status:
      solved     exactly one solution
      multiple   several solutions exist (one is returned; check the digits)
      unsolvable no solution (some digit is probably misread)
      conflict   given digits clash with each other (misread digit)
      too_hard   search budget exceeded
      invalid    malformed grid
    """
    try:
        g = [[int(v) for v in row] for row in grid]
    except (TypeError, ValueError):
        return {"status": "invalid", "message": "Grid must be 9x9 integers.", "solution": None, "conflicts": []}

    givens = sum(1 for row in g for v in row if v)
    try:
        found = solutions(g, limit=2)
    except InvalidGrid as exc:
        return {
            "status": "conflict" if exc.conflicts else "invalid",
            "message": str(exc),
            "solution": None,
            "conflicts": exc.conflicts,
        }
    except SolverBudgetExceeded as exc:
        return {"status": "too_hard", "message": str(exc), "solution": None, "conflicts": []}

    if not found:
        return {
            "status": "unsolvable",
            "message": "No solution exists. One or more digits were probably misread; correct them and solve again.",
            "solution": None,
            "conflicts": find_conflicts(g),
        }
    if len(found) > 1:
        return {
            "status": "multiple",
            "message": (
                "This grid has more than one solution"
                + (" (too few digits were detected)." if givens < 17 else ". A digit may be missing or misread.")
                + " One valid completion is shown."
            ),
            "solution": found[0],
            "conflicts": [],
        }
    return {"status": "solved", "message": "Solved.", "solution": found[0], "conflicts": []}


def solve_image(data: bytes, clf: Optional[DigitClassifier] = None) -> dict:
    """Full pipeline for an uploaded image. Raises ImageError / BoardNotFound."""
    img = vision.decode_image(data)
    reading = read_board(img, clf)
    result = solve_grid(reading.grid)
    result["grid"] = reading.grid
    result["confidence"] = reading.confidence
    result["low_confidence"] = [
        [r, c]
        for r in range(9)
        for c in range(9)
        if reading.grid[r][c] and reading.confidence[r][c] < LOW_CONFIDENCE
    ]
    result["givens"] = sum(1 for row in reading.grid for v in row if v)
    return result
