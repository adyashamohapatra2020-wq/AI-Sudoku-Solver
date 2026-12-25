import pytest

from sudoku.solver import (
    InvalidGrid,
    count_solutions,
    find_conflicts,
    is_complete_and_valid,
    solve,
)

# The "Puzzle 1 / Easy" board from the dataset photo (_10_654435.jpeg).
EASY = [
    [8, 1, 0, 0, 0, 3, 0, 0, 4],
    [0, 0, 5, 0, 4, 1, 0, 0, 0],
    [0, 3, 0, 0, 0, 8, 0, 1, 0],
    [0, 0, 9, 1, 0, 0, 4, 7, 0],
    [0, 4, 0, 0, 5, 0, 0, 6, 0],
    [0, 8, 1, 0, 0, 4, 5, 0, 0],
    [0, 6, 0, 9, 0, 0, 0, 8, 0],
    [0, 0, 0, 3, 1, 0, 7, 0, 0],
    [3, 0, 0, 4, 0, 0, 0, 9, 6],
]

# Widely used "hard for brute force" puzzle.
HARD = [
    [0, 0, 0, 0, 0, 0, 0, 1, 2],
    [0, 0, 0, 0, 3, 5, 0, 0, 0],
    [0, 0, 0, 6, 0, 0, 0, 7, 0],
    [7, 0, 0, 0, 0, 0, 3, 0, 0],
    [0, 0, 0, 4, 0, 0, 8, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 2, 0, 0, 0, 0],
    [0, 8, 0, 0, 0, 0, 0, 4, 0],
    [0, 5, 0, 0, 0, 0, 6, 0, 0],
]


def test_solves_easy_puzzle_and_keeps_givens():
    sol = solve(EASY)
    assert sol is not None
    assert is_complete_and_valid(sol)
    for r in range(9):
        for c in range(9):
            if EASY[r][c]:
                assert sol[r][c] == EASY[r][c]


def test_easy_puzzle_has_unique_solution():
    assert count_solutions(EASY) == 1


def test_hard_puzzle_solves_quickly():
    sol = solve(HARD)
    assert sol is not None and is_complete_and_valid(sol)


def test_does_not_mutate_input():
    snapshot = [row[:] for row in EASY]
    solve(EASY)
    assert EASY == snapshot


def test_empty_grid_has_many_solutions():
    assert count_solutions([[0] * 9 for _ in range(9)], limit=2) == 2


def test_conflicting_givens_are_rejected_with_locations():
    bad = [row[:] for row in EASY]
    bad[0][2] = 8  # second 8 in row 0
    with pytest.raises(InvalidGrid) as e:
        solve(bad)
    assert [0, 0] in e.value.conflicts and [0, 2] in e.value.conflicts


def test_unsolvable_but_consistent_grid_returns_none():
    # No direct conflicts, but cell (0,8) has no candidate left.
    g = [[0] * 9 for _ in range(9)]
    g[0][:8] = [1, 2, 3, 4, 5, 6, 7, 8]
    g[1][8] = 9
    assert find_conflicts(g) == []
    assert solve(g) is None


@pytest.mark.parametrize(
    "bad",
    [
        [[0] * 9 for _ in range(8)],
        [[0] * 8 for _ in range(9)],
        [[10] + [0] * 8] + [[0] * 9 for _ in range(8)],
        [[-1] + [0] * 8] + [[0] * 9 for _ in range(8)],
        [["a"] + [0] * 8] + [[0] * 9 for _ in range(8)],
    ],
)
def test_bad_shapes_and_values_are_rejected(bad):
    with pytest.raises(InvalidGrid):
        solve(bad)
