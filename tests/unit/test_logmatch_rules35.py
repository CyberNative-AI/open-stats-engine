"""Headline-only comparison of numerical-zero coefficient rows."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import logmatch as L  # noqa: E402

DUST = "     1.treat |          0   2.47e-10     0.00   1.000    -5.51e-10    5.51e-10"
ZERO = "     1.treat |          0          0     0.00   1.000            0           0"


def _log(row, second="age | .05 .03 1.67 0.100 -.01 .11", echo="regress y x"):
    return f". {echo}\n{row}\n{second}\n\n. log close\n"


def _compare(expected, actual):
    rows = L.match_logs(expected, actual, exit_code=0)
    return rows[0], L.summarize(rows)


def test_both_sides_must_have_shape_and_only_headline_skips_cells():
    row, score = _compare(_log(DUST), _log(ZERO))
    assert (row["cls"], row["ok"], row["strict"]) == ("MATCH", True, False)
    assert score["matched"] == 1
    assert score["matched_strict"] == 0
    assert score["numerical_zero_cells_set_aside"] == 3


@pytest.mark.parametrize("different", [
    ZERO.replace("          0     0.00", "      .0123     0.00"),
    ZERO.replace("|          0", "|      0.000"),
    ZERO.replace("          0     0.00", "    2.0e-08     0.00"),
    ZERO.replace("          0     0.00", "    1.0e-08     0.00"),
    ZERO.replace("          0     0.00", "    .000001     0.00"),
    ZERO.replace("1.000", "0.900"),
    "      1.treat |          0  (omitted)",
    "      1.treat |          0  (base)",
    ZERO + " extra",
])
def test_one_sided_shapes_keep_comparing_every_cell(different):
    for expected, actual in [(DUST, different), (different, DUST)]:
        row, score = _compare(_log(expected), _log(actual))
        assert row["cls"] == "WRONG"
        assert score["numerical_zero_cells_set_aside"] == 0


def test_labels_other_rows_and_echo_stay_compared():
    row, _ = _compare(_log(DUST), _log(ZERO.replace("1.treat", "2.treat")))
    assert row["cls"] == "WRONG"
    row, _ = _compare(_log(DUST), _log(ZERO, second="age | .09 .03 1.67 0.100 -.01 .11"))
    assert row["cls"] == "WRONG" and "age |" in row["why"]
    row, score = _compare(_log(DUST), _log(ZERO, echo="regress y z"))
    assert row["cls"] == "NOT_RUN"
    assert score["numerical_zero_cells_set_aside"] == 0
