from pathlib import Path

import numpy as np
import pytest

from sudoku import pipeline, vision
from sudoku.solver import is_complete_and_valid

from .grids import CLEAN_PRINT, NEWSPAPER

SAMPLES = Path(__file__).parent.parent / "app" / "static" / "samples"


def _solve(name):
    return pipeline.solve_image((SAMPLES / name).read_bytes())


@pytest.mark.parametrize("name,truth", [("puzzle_book.jpg", CLEAN_PRINT), ("newspaper.jpg", NEWSPAPER)])
def test_real_photos_are_read_exactly_and_solved(name, truth):
    res = _solve(name)
    assert res["grid"] == truth
    assert res["status"] == "solved"
    assert is_complete_and_valid(res["solution"])
    for r in range(9):
        for c in range(9):
            if truth[r][c]:
                assert res["solution"][r][c] == truth[r][c]


def test_blank_image_has_no_board():
    blank = np.full((400, 400, 3), 255, np.uint8)
    with pytest.raises(vision.BoardNotFound):
        pipeline.read_board(blank)


def test_noise_image_has_no_board():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)
    with pytest.raises(vision.BoardNotFound):
        pipeline.read_board(noise)


def test_undecodable_bytes_are_rejected():
    with pytest.raises(vision.ImageError):
        vision.decode_image(b"this is not an image")
    with pytest.raises(vision.ImageError):
        vision.decode_image(b"")


def test_solve_grid_reports_conflicts():
    bad = [row[:] for row in CLEAN_PRINT]
    bad[0][2] = 8
    res = pipeline.solve_grid(bad)
    assert res["status"] == "conflict"
    assert [0, 0] in res["conflicts"] and [0, 2] in res["conflicts"]


def test_solve_grid_reports_multiple_solutions():
    sparse = [row[:] for row in CLEAN_PRINT]
    sparse[0][0] = 0  # drop a given
    for r in range(9):
        for c in range(9):
            if (r + c) % 3 == 0:
                sparse[r][c] = 0
    res = pipeline.solve_grid(sparse)
    assert res["status"] == "multiple"
    assert is_complete_and_valid(res["solution"])
