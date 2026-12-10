"""`display` with a date format directive (VFVUVT open log l.47: `display "Fieldwork start: " %td field_start`).

Expected values are worked by hand from the daily-date origin (0 = 01jan1960), not read from a log.
"""

import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose import commands  # noqa: E402,F401


def show(tmp_path, *lines):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    for line in lines:
        it.dispatch(line)
    return out.getvalue()


@pytest.mark.parametrize("value, text", [
    (0, "01jan1960"),            # the origin, day padded to two digits
    (-32, "30nov1959"),          # before the origin: 31 days of December, then one more
    (60, "01mar1960"),           # 1960 is a leap year: Jan 31 + Feb 29 = 60 days, so day 60 is 1 March
    (22000, "26mar2020"),        # 21,915 days to 01jan2020, then 85 more (31 + 29 + 25)
    (22000.75, "26mar2020"),     # a fraction belongs to the day that contains it
])
def test_td_prints_the_day_with_no_padding(tmp_path, value, text):
    assert show(tmp_path, f"scalar d = {value}", 'display "start: " %td d') == f"start: {text}\n"
    assert show(tmp_path, f"display %td {value}") == f"{text}\n"


def test_the_format_applies_to_the_next_expression_only(tmp_path):
    assert show(tmp_path, "scalar d = 0", "display %td d \" \" d") == "01jan1960 0\n"


def test_missing_prints_its_missing_label(tmp_path):
    assert show(tmp_path, "display %td .") == ".\n"


@pytest.mark.parametrize("line", ["display %tdDD/NN/CCYY 22000",   # a date mask: not built
                                  "display %tc 1000",              # a clock format: not built
                                  "display %21x 1",                # a hex format: not built
                                  "display %td \"2020\" + \"x\""])  # a string with a date format
def test_other_formats_refuse_instead_of_a_syntax_error(tmp_path, line):
    with pytest.raises(Unsupported):
        show(tmp_path, line)


def test_numeric_formats_are_unchanged(tmp_path):
    assert show(tmp_path, "display %9.2f 3.14159") == "     3.14\n"
    assert show(tmp_path, "display \"b \" %5.1f 2") == "b   2.0\n"
