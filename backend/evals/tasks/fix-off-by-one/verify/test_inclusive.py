"""Hidden tests. Copied into a fresh sandbox after the agent is done."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ranges import inclusive


def test_includes_the_end():
    assert inclusive(1, 5) == [1, 2, 3, 4, 5]


def test_single_value_range():
    assert inclusive(3, 3) == [3]


def test_empty_when_reversed():
    assert inclusive(5, 1) == []
