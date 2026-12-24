"""Hidden tests. The rename only counts if the code still runs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report import describe
from shapes import rectangle_area


def test_area_is_computed():
    assert rectangle_area(3, 4) == 12


def test_caller_still_works():
    assert describe(3, 4) == "area is 12"


def test_old_name_is_gone():
    import shapes

    assert not hasattr(shapes, "calc")
