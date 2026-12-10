"""tabstat with statistics in rows and variables in columns, on the estimation sample of the previous fit.

Expected tables for the direct cases are written by hand. The fit cases take the sample from an independent numpy
complete-case mask, never from the engine's e(sample), and the wrong-sample control shows that the table moves when
the sample is taken from all rows instead."""
import io
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

STATS = "format(%10.2f) stats(N mean sd min max)"


def session(variables, width=116):
    # 116 is PMKHRH's printed width: the rule above its log header, no `set linesize`.
    out = io.StringIO()
    it = Interp(out=out)
    it.set_width(width)
    it.ds = Dataset([Variable(name, "double", np.asarray(values, dtype=np.float64)) for name, values in variables])
    return it, out


def half_up(value):
    # Exact binary value, as C printf rounds it: 57/120 is 0.47499999999999998 and prints 0.47.
    return str(Decimal(float(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def test_prints_statistics_in_rows_and_keeps_variable_missing_per_column():
    it, out = session([
        ("keep", [1, 1, 1, 1, 0, 1]),
        ("a", [1, 2, 3, 4, 100, 6]),
        ("b", [2, M.SYSMISS, 4, 8, 50, 10]),
    ])
    it.dispatch(f"tabstat a b if keep==1, {STATS}")
    assert out.getvalue() == (
        "\n"
        "   Stats |          a          b\n"
        "---------+----------------------\n"
        "       N |       5.00       4.00\n"
        "    Mean |       3.20       6.00\n"
        "      SD |       1.92       3.65\n"
        "     Min |       1.00       2.00\n"
        "     Max |       6.00      10.00\n"
        "--------------------------------\n"
    )


def test_splits_at_nine_variables_and_the_last_panel_is_as_wide_as_its_cells():
    names = [f"v{i:02d}" for i in range(11)]
    it, out = session([(name, [1, 2, 3, 4]) for name in names])
    it.dispatch(f"tabstat {' '.join(names)}, {STATS}")
    lines = out.getvalue().split("\n")
    panels = [i for i, line in enumerate(lines) if line.startswith("   Stats |")]
    assert len(panels) == 2
    first, second = lines[panels[0]:panels[0] + 8], lines[panels[1]:panels[1] + 8]
    assert [len(line) for line in first[:2] + first[2:7]] == [109] * 7
    assert first[1] == "-" * 9 + "+" + "-" * 99 and first[7] == "-" * 109
    assert second[0] == "   Stats |        v09        v10"
    assert second[1] == "-" * 9 + "+" + "-" * 22 and second[7] == "-" * 32
    assert lines[panels[1] - 1] == ""


def test_long_names_are_cut_to_eight_characters():
    it, out = session([("logexports", [1, 2, 3]), ("treatflag", [0, 1, 1])])
    it.dispatch(f"tabstat logexports treatflag, {STATS}")
    assert out.getvalue().split("\n")[1] == "   Stats |   logexp~s   treatf~g"


@pytest.mark.parametrize("statement, reason", [
    # A narrow unlabelled group column now pads to 8; nototal is still refused under by().
    ("a, stats(N mean sd min max) format(%10.2f) by(g) nototal", "tabstat by()"),
    ("a [fw=g], stats(N mean sd min max) format(%10.2f)", "tabstat with weights"),
    ("a, stats(N mean) format(%10.2f)", "option format has no witnessed layout"),
    ("a, stats(N mean sd min max) format(%10.2g)", "fixed-decimal"),
    ("a if g==3, stats(N mean sd min max) format(%10.2f)", "fewer than two observations"),
    ("a if g==2, stats(N mean sd min max) format(%10.2f)", "fewer than two observations"),
    ("a if a == 1e20, stats(N mean sd min max) format(%10.2f)", "no observations"),
])
def test_refusals_stop_before_any_output(statement, reason):
    it, out = session([("a", [1, 2, 3, M.SYSMISS]), ("g", [1, 1, 2, 3])])
    with pytest.raises((Unsupported, StataError)) as raised:
        it.dispatch(f"tabstat {statement}")
    assert reason in str(raised.value) or reason in getattr(raised.value, "what", "")
    assert out.getvalue() == ""


@pytest.mark.parametrize("width", [80, 100, 108, 109, 119, 120])
def test_other_widths_have_no_witnessed_split(width):
    it, out = session([("a", [1, 2, 3])], width=width)
    with pytest.raises(Unsupported, match="110 to 118"):
        it.dispatch(f"tabstat a, {STATS}")
    assert out.getvalue() == ""


@pytest.mark.parametrize("width", [110, 118])
def test_band_edges_print_the_same_panel(width):
    it, out = session([("a", [1, 2, 3])], width=width)
    it.dispatch(f"tabstat a, {STATS}")
    assert out.getvalue().split("\n")[1] == "   Stats |          a"


def test_without_format_the_statistics_stay_in_columns():
    # No format(): the ungrouped statistics-in-columns table, not these panels.
    it, out = session([("a", [1, 2, 3])])
    it.dispatch("tabstat a, stats(N mean sd min max)")
    assert out.getvalue().split("\n")[1].split() == ["variable", "|", "N", "mean", "sd", "min", "max"]


def fit_data():
    rng = np.random.default_rng(20261128)
    n = 120
    cname = np.repeat(np.arange(1.0, 11.0), 12)
    problem = (rng.random(n) < 0.15 + 0.07 * cname).astype(float)  # a country effect, so sigma_u is positive
    jobs = rng.normal(5, 3, n)
    age = rng.integers(18, 70, n).astype(float)
    extra = rng.normal(size=n)
    news = rng.integers(0, 5, n).astype(float)
    # Rows the fit drops: a missing regressor in three rows and a missing country key in one.
    news[[5, 17, 77]] = M.SYSMISS
    cname[40] = M.SYSMISS
    extra[[5, 8, 90]] = M.SYSMISS  # 5 is also outside the fit, 8 and 90 stay inside it
    return [("problem", problem), ("jobs", jobs), ("age", age), ("news", news), ("extra", extra), ("cname", cname)]


FIT = "xtreg problem jobs age news, i(cname)"


def expected_columns(variables, mask):
    columns = []
    for name, values in variables:
        if name == "cname":
            continue
        x = np.asarray(values)[mask]
        x = x[x < M.SYSMISS]
        columns.append([f"{len(x):.2f}", half_up(x.mean()), half_up(x.std(ddof=1)), half_up(x.min()), half_up(x.max())])
    return columns


def printed_columns(text):
    rows = [line.split("|")[1].split() for line in text.split("\n") if line[:9].strip() in ("N", "Mean", "SD", "Min", "Max")]
    return [list(column) for column in zip(*rows)]


def test_summary_after_a_fit_uses_the_cells_the_fit_used_and_a_wrong_sample_differs():
    variables = fit_data()
    complete = np.ones(120, dtype=bool)
    for name, values in variables:
        if name in ("problem", "jobs", "age", "news", "cname"):
            complete &= np.asarray(values) < M.SYSMISS
    assert complete.sum() == 116

    it, out = session(variables)
    it.dispatch(FIT)
    assert it.e["N"] == 116
    it.dispatch("generate fitrows = e(sample)")
    assert np.array_equal(it.ds.var("fitrows").data == 1, complete)
    out.seek(0)
    out.truncate()
    it.dispatch(f"tabstat problem jobs age news extra if fitrows, {STATS}")
    in_sample = printed_columns(out.getvalue())
    assert in_sample == expected_columns(variables, complete)

    out.seek(0)
    out.truncate()
    it.dispatch(f"tabstat problem jobs age news extra, {STATS}")
    all_rows = printed_columns(out.getvalue())
    assert all_rows == expected_columns(variables, np.ones(120, dtype=bool))
    # Same variables, wrong rows: the counts of the four fit variables and the extra column all move.
    assert [column[0] for column in in_sample] == ["116.00"] * 4 + ["114.00"]
    assert [column[0] for column in all_rows] == ["120.00", "120.00", "120.00", "117.00", "117.00"]
    assert in_sample != all_rows


def test_stale_sample_is_refused_not_guessed():
    variables = fit_data()
    it, _ = session(variables)
    it.dispatch(FIT)
    it.dispatch("drop if age > 60")
    with pytest.raises(Unsupported, match="dropped, added or reordered"):
        it.dispatch("generate fitrows = e(sample)")
