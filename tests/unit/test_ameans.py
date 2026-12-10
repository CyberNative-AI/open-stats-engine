"""ameans under `bysort`. The authors' real data and log (3EDO2Y, doi:10.7910/DVN/3EDO2Y, CC0 1.0, retrieved
2026-11-24) are the oracle: every by-prefixed ameans block must reproduce byte for byte (skipped when the
cache does not hold the two files). The arithmetic is checked apart from the engine: exact Decimal sums and
Student-t quantiles taken from the printed tables in the literature, not from scipy."""
import io
import os
import re
import sys
from decimal import Decimal, getcontext

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.commands.means import ameans_stats  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

getcontext().prec = 60

# t(0.975, df) from the standard tables (not computed here).
T975 = {2: Decimal("4.302652729911275"), 3: Decimal("3.182446305284263"), 9: Decimal("2.262157162798205")}


def independent(xs):
    """Arithmetic, geometric, harmonic mean with 95% limits, by Decimal arithmetic and tabulated t."""
    xs = [Decimal(x) for x in xs]
    n = len(xs)
    t = T975[n - 1]

    def ci(zs):
        m = sum(zs) / n
        se = (sum((z - m) ** 2 for z in zs) / (n - 1) / n).sqrt()
        return m, t * se

    ma, ha = ci(xs)
    ml, hl = ci([z.ln() for z in xs])
    mi, hi = ci([1 / z for z in xs])
    return [(ma, ma - ha, ma + ha), (ml.exp(), (ml - hl).exp(), (ml + hl).exp()),
            (1 / mi, 1 / (mi + hi), 1 / (mi - hi))]


@pytest.mark.parametrize("xs", [[1, 2, 4], [1, 1, 2, 5], [2, 3, 3, 4, 4, 4, 5, 5, 1, 3]])
def test_against_independent(xs):
    n, got = ameans_stats(np.array(xs, dtype=np.float64))
    want = independent(xs)
    assert n == len(xs)
    for g, w in zip(got, want):
        for a, b in zip(g, w):
            assert abs(a - float(b)) < 1e-9 * max(1.0, abs(float(b)))  # scipy's t quantile is good to ~1e-11


def test_geometric_of_1_2_4_is_2():
    _, got = ameans_stats(np.array([1.0, 2.0, 4.0]))
    assert got[1][0] == pytest.approx(2.0, rel=1e-14)
    assert got[2][0] == pytest.approx(12 / 7, rel=1e-14)      # harmonic mean of 1,2,4


def mk(vals, cond, labels=None, vl=""):
    vs = [Variable("x", "double", np.asarray(vals, dtype=np.float64)),
          Variable("cond", "double", np.asarray(cond, dtype=np.float64), vlabel=vl)]
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs, value_labels=labels or {})
    it.set_width(39)
    return it, out


def test_by_layout_and_numbers():
    it, out = mk([1, 2, 4, 3, 3, 5, 2], [1, 1, 1, 2, 2, 2, 2], {"c": {1.0: "Low", 2.0: "High"}}, "c")
    it.dispatch("bysort cond: ameans x")
    lines = out.getvalue().split("\n")
    assert lines[0:4] == ["", "-" * 39, "-> cond = Low", ""]
    assert lines[4] == "    Variable |    Type             Obs        Mean       [95% Conf. Interval]"
    assert lines[5] == "-------------+---------------------------------------------------------------"
    row = re.match(r"^ {11}x \| Arithmetic {12}3 {4}2\.333333 +(-?[\d.]+) +([\d.]+) $", lines[6])
    assert row, lines[6]
    want = independent([1, 2, 4])
    assert float(row.group(1)) == pytest.approx(float(want[0][1]), abs=1e-5)
    assert float(row.group(2)) == pytest.approx(float(want[0][2]), abs=1e-5)
    assert lines[7].startswith("             |  Geometric            3           2 ")
    assert lines[8].startswith("             |   Harmonic            3    1.714286 ")
    assert lines[9] == "-" * 77
    assert lines[10:13] == ["", "-" * 39, "-> cond = High"]


def test_by_group_rule_after_setting_printed_width():
    it, out = mk([1, 2, 3, 4], [1, 1, 2, 2])
    it.dispatch("set linesize 90")
    it.dispatch("bysort cond: ameans x")
    assert [line for line in out.getvalue().splitlines() if line == "-" * 90] == ["-" * 90] * 2


def test_group_with_no_values_prints_dots():
    it, out = mk([M.SYSMISS, M.SYSMISS, 2, 4, 5], [1, 1, 2, 2, 2])
    it.dispatch("bysort cond: ameans x")
    assert re.search(r"x \| Arithmetic {12}0 {11}\. {15}\. {10}\. \n", out.getvalue())


def test_nonpositive_is_refused():
    it, out = mk([1, 0, 3, 4, 5], [1] * 5)
    with pytest.raises(Unsupported):
        it.dispatch("bysort cond: ameans x")


def test_several_variables_and_level_refused():
    it, out = mk([1, 2, 3], [1, 1, 1])
    for cmd in ("bysort cond: ameans x cond", "bysort cond: ameans x, level(90)", "ameans"):
        with pytest.raises(Unsupported):
            it.dispatch(cmd)


# --- the authors' data -------------------------------------------------------------------------------------------

CACHE = os.environ.get("OSE_CACHE", os.path.expanduser("~/.cache/open-stats-engine")) + "/dataverse/"
DTA, LOG = CACHE + "3333325.orig", CACHE + "3333327"


@pytest.mark.skipif(not (os.path.exists(DTA) and os.path.exists(LOG)), reason="3EDO2Y files not cached")
def test_real_data_blocks_match_log_text():
    from ose.dta import read_dta
    log = open(LOG, encoding="latin-1").read().replace("\r", "").split("\n")
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = read_dta(DTA)
    it.set_width(104)
    cmds = [i for i, l in enumerate(log) if re.match(r"^\. bysort \w+: ameans", l)]
    assert len(cmds) == 9
    for i in cmds:
        out.seek(0)
        out.truncate()
        cmd = log[i][2:].rstrip()
        it.dispatch(cmd)
        got = out.getvalue().split("\n")
        # the log block runs from the line after the command to the last table rule; the runner adds the final blank
        j = i + 1
        want = []
        while j < len(log) and not log[j].startswith(". "):
            want.append(log[j])
            j += 1
        while want and want[-1] == "":
            want.pop()
        while got and got[-1] == "":
            got.pop()
        assert got == want, cmd


# --- mean, over() ------------------------------------------------------------------------------------------------

def mk_mean(vals, cond, name="rating_score_a", labels=None, vl=""):
    vs = [Variable(name, "double", np.asarray(vals, dtype=np.float64)),
          Variable("arm", "double", np.asarray(cond, dtype=np.float64), vlabel=vl)]
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs, value_labels=labels or {})
    return it, out


def test_mean_over_against_independent():
    """N = 10 so that t has 9 df (tabulated 2.262157162798205); se = sqrt(S/(n(n-1))) of each group."""
    xs = [1, 2, 4, 5, 3, 3, 2, 5, 4, 1]
    gs = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
    it, out = mk_mean(xs, gs, labels={"c": {1.0: "Low", 2.0: "High"}}, vl="c")
    it.dispatch("mean rating_score_a, over(arm)")
    lines = out.getvalue().split("\n")
    # title in 34 columns, "Number of obs" in 16, "=", N right-aligned in 11
    assert lines[1].split() == ["Mean", "estimation", "Number", "of", "obs", "=", "10"]
    assert (len(lines[1]), lines[1].index("Number"), lines[1].index("=")) == (62, 34, 50)
    assert lines[3:5] == ["    _subpop_1: arm = Low", "    _subpop_2: arm = High"]
    rows = [l for l in lines if re.match(r"^ +_subpop_\d \|", l) and "." in l.split("|")[1]]
    assert len(rows) == 2
    for row, grp in zip(rows, ([1, 2, 4, 5], [3, 3, 2, 5, 4, 1])):
        d = [Decimal(v) for v in grp]
        n = len(d)
        m = sum(d) / n
        se = (sum((v - m) ** 2 for v in d) / (n * (n - 1))).sqrt()
        got = [float(z) for z in row.split("|")[1].split()]
        want = [m, se, m - T975[9] * se, m + T975[9] * se]
        for a, b in zip(got, want):
            assert a == pytest.approx(float(b), abs=6e-7 * max(1.0, abs(float(b))))


@pytest.mark.skipif(not (os.path.exists(DTA) and os.path.exists(LOG)), reason="3EDO2Y files not cached")
def test_real_data_mean_blocks_match_log_text():
    from ose.dta import read_dta
    log = open(LOG, encoding="latin-1").read().replace("\r", "").split("\n")
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = read_dta(DTA)
    it.set_width(104)
    cmds = [i for i, l in enumerate(log) if re.match(r"^\. mean \w+( if \w+==\d)?, over\(\w+\)$", l)]
    assert len(cmds) == 9
    diffs = []
    for i in cmds:
        out.seek(0)
        out.truncate()
        it.dispatch(log[i][2:].rstrip())
        got = out.getvalue().split("\n")
        want, j = [], i + 1
        while not log[j].startswith(". "):
            want.append(log[j])
            j += 1
        while want[-1] == "":
            want.pop()
        while got[-1] == "":
            got.pop()
        assert len(got) == len(want), log[i]
        diffs += [(g, w) for g, w in zip(got, want) if g != w]
    # Open (docs/estimators/ameans.md): across the nine blocks exactly one printed number differs, by one unit in
    # its last digit (a mean whose double sits just below a decimal tie). Every other byte agrees.
    assert len(diffs) == 1
    g, w = diffs[0]
    d = [(a, b) for a, b in zip(g.split(), w.split()) if a != b]
    assert len(g) == len(w) and len(g.split()) == len(w.split()) and len(d) == 1
    a, b = d[0]
    assert a[:-1] == b[:-1] and int(b[-1]) - int(a[-1]) == 1


@pytest.mark.parametrize("cmd", ["mean rating_score_a", "mean rating_score_a, over(arm) level(90)",
                                 "mean rating_score_a arm, over(arm)",
                                 "bysort arm: mean rating_score_a, over(arm)"])
def test_mean_unwitnessed_forms_refused(cmd):
    it, out = mk_mean([1, 2, 3, 4, 5, 1], [1, 1, 1, 2, 2, 2])
    with pytest.raises(Unsupported):
        it.dispatch(cmd)


def test_postestimation_after_mean_is_refused_not_rc301():
    it = Interp(out=io.StringIO())
    it.e = {"cmd": "mean", "N": 10.0, "df_r": 9.0}
    for cmd in ("lincom a-b", "testparm a"):
        with pytest.raises(Unsupported):
            it.dispatch(cmd)
