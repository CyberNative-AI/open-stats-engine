"""frmttable, statmat() store() sfmt(f,...): one invented 2x8 matrix, laid out by the rules one deposited display shows.

Invented values and names. What each expected cell pins:
  * every cell prints with 2 decimals under sfmt(f) and no sdec();
  * 0.305 prints 0.30: the stored double is just below the decimal tie, and the deposit shows the same case;
  * each column is as wide as its own longest cell (6, 4, then 5 for the rest), not a common width;
  * a cell sits centred in its column plus one space each side, extra space on the right: 0.51 under 123.46 starts
    one column later, not level with it (left) and not two later (right or decimal-aligned);
  * no row or column names are printed for a matrix with default names;
  * one rule above and one below, both as long as the row (56 here, the full line at linesize 57), no note line;
    one empty line before the top rule and one after the bottom rule.
The width is chosen to fill the line exactly, because that is the only width the deposited log shows for this command.

A second target takes the first three columns, a table narrower than the line. The package author's frmttable help
shows that shape (statmat only, default names, unequal widths, narrower than the line) with the rule two wider than
the row; the full-width rule above is capped at the line. Rows and rule are each centred in linesize-1, extra space on
the right: the row (21) starts after 17 spaces, the rule (23) after 16.
"""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

GRID = [
    [123.456, 0.305, 12.343, 33.3333, 4.4, 61.919, 0.7, 99.0],
    [0.5123, 1.0, 5.678, 0.0444, 18.06, 2.2, 70.7, 1.111],
]
def _sfmt(n):
    return ",".join(["f"] * n)


CALL = f"frmttable, statmat(qz_grid) store(qz_shown) sfmt({_sfmt(8)})"
RULE = "-" * 56
EXPECTED = [
    "",
    RULE,
    " 123.46  0.30  12.34  33.33  4.40   61.92  0.70   99.00 ",
    "  0.51   1.00  5.68   0.04   18.06  2.20   70.70  1.11  ",
    RULE,
    "",
]


def _setup(it, grid, name="qz_grid"):
    it.dispatch(f"matrix {name} = J({len(grid)},{len(grid[0])},.)")
    for i, row in enumerate(grid, 1):
        for j, v in enumerate(row, 1):
            it.dispatch(f"matrix {name}[{i},{j}] = {v!r}")


def _lines(it):
    return [line.rstrip() for line in it.transcript.getvalue().splitlines()]


@pytest.fixture
def it(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.set_width(56)  # harness --linesize 57 path: printed width 56
    return it


def test_setup_runs_and_prints_nothing(it):
    _setup(it, GRID)
    assert it.matrices["qz_grid"].a.tolist() == GRID
    assert it.transcript.getvalue() == ""


def test_expected_lines_fill_the_line():
    assert all(len(line) == 56 for line in EXPECTED[1:-1])


NARROW_CALL = "frmttable, statmat(qz_grid) store(qz_shown) sfmt(f,f,f)"
NARROW_EXPECTED = [
    "",
    " " * 16 + "-" * 23,
    " " * 17 + " 123.46  0.30  12.34 ",
    " " * 17 + "  0.51   1.00  5.68  ",
    " " * 16 + "-" * 23,
    "",
]


@pytest.mark.xfail(raises=Unsupported, strict=True, reason="unequal or narrower tables refuse until the shared layout is ruled for frmttable")
def test_narrower_display_centres_rows_and_rule(it):
    _setup(it, [row[:3] for row in GRID])
    it.dispatch(NARROW_CALL)
    assert _lines(it) == [line.rstrip() for line in NARROW_EXPECTED]


@pytest.mark.xfail(raises=Unsupported, strict=True, reason="unequal or narrower tables refuse until the shared layout is ruled for frmttable")
def test_display_matches_the_witnessed_layout(it):
    _setup(it, GRID)
    it.dispatch(CALL)
    assert _lines(it) == [line.rstrip() for line in EXPECTED]


@pytest.mark.parametrize("change", [
    "near_full",     # a row of linesize-2: rule+2 passes the line, and the cap is witnessed only at full width
    "wider",         # a ninth column passes the line: how frmttable wraps is not witnessed
    "negative",      # no negative cell in the evidence
    "missing",       # an unfilled J() cell: what prints is not witnessed
    "rownames",      # recorded row names: whether they print is not witnessed
    "fc",            # any sfmt other than f
    "short_sfmt",    # fewer sfmt entries than columns
    "sdec",          # any further option
    "using",         # a file target
])
def test_unwitnessed_forms_refuse_without_output(it, tmp_path, change):
    grid, call = [row[:] for row in GRID], CALL
    if change == "near_full":
        grid[0][0] = 12.343
    elif change == "wider":
        grid, call = [row + [5.5] for row in grid], CALL.replace(_sfmt(8), _sfmt(9))
    elif change == "negative":
        grid[1][3] = -0.0444
    elif change == "fc":
        call = CALL.replace("sfmt(f,", "sfmt(fc,")
    elif change == "short_sfmt":
        call = CALL.replace(_sfmt(8), _sfmt(7))
    elif change == "sdec":
        call = CALL + " sdec(2)"
    elif change == "using":
        call = CALL.replace("frmttable,", 'frmttable using "qz_out.doc",')
    _setup(it, grid)
    if change == "missing":
        it.dispatch("matrix qz_grid = J(2,8,1.5)")
        it.dispatch("matrix qz_grid[2,8] = .")
    if change == "rownames":
        it.dispatch("matrix rownames qz_grid = top bottom")
    before = it.matrices["qz_grid"].a.copy()
    with pytest.raises(Unsupported):
        it.dispatch(call)
    assert it.transcript.getvalue() == ""
    assert (it.matrices["qz_grid"].a == before).all() or change == "missing"
    assert not list(tmp_path.iterdir())
