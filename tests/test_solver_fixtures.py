"""Hand-transcribed boards for the sample photos must be valid, unique puzzles.

If a transcription were wrong it would almost surely stop being uniquely
solvable, so this also validates the expected grids used by the pipeline tests.
"""

from sudoku.solver import count_solutions

from .grids import CLEAN_PRINT, NEWSPAPER


def test_clean_print_transcription_is_a_unique_puzzle():
    assert count_solutions(CLEAN_PRINT) == 1


def test_newspaper_transcription_is_a_unique_puzzle():
    assert count_solutions(NEWSPAPER) == 1
