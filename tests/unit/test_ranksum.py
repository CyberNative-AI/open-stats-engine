"""ranksum v [if], by(g): two-sample Wilcoxon rank-sum (Mann-Whitney) test, invented data only.

The numbers are checked apart from the engine: exact `Fraction` midranks and tie sums written out in the test (no
scipy, no engine code), and scipy.stats.mannwhitneyu (asymptotic, no continuity correction) for z and p. The
authors' blocks are replayed in tests/unit/logderived/test_ranksum_logs.py."""
import io
import math
import os
import re
import sys
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats as SS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.commands.ranksum import _cut, ranksum_stats  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.fmt import gnum  # noqa: E402
from ose.interp import Interp  # noqa: E402

BY = "Treatment_Arm_Indicator"        # 23 characters: abbreviated in the stub and on the H0 line
Y = "Outcome_Score_Total"            # 19 characters


def mk(y, g, extra=(), vlabel="", labels=None, yname=Y, gname=BY):
    vs = [Variable(yname, "double", np.asarray(y, dtype=np.float64)),
          Variable(gname, "double", np.asarray(g, dtype=np.float64), vlabel=vlabel)]
    vs += [Variable(n, "double", np.asarray(v, dtype=np.float64)) for n, v in extra]
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs, value_labels=labels or {})
    return it, out


def sample(seed, n0, n1, levels, shift=0.0):
    """Integer-valued scores in 1..levels (heavy ties) for two groups, from a fixed LCG (no numpy RNG)."""
    state = seed

    def nxt():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        return (state >> 33) / 2 ** 31

    x0 = [1 + int(nxt() * levels) for _ in range(n0)]
    x1 = [min(levels, 1 + int((nxt() + shift) * levels)) for _ in range(n1)]
    return x0, x1


def reference(x0, x1):
    """Exact (Fraction) rank sums, variances and z from the textbook definitions."""
    pooled = sorted(x0 + x1)
    pos = {}
    for v in set(pooled):
        first = pooled.index(v) + 1
        last = len(pooled) - pooled[::-1].index(v)
        pos[v] = Fraction(first + last, 2)                 # midrank = mean of the ranks the tie group occupies
    r1 = sum(pos[v] for v in x0)
    r2 = sum(pos[v] for v in x1)
    n1, n2 = len(x0), len(x1)
    N = n1 + n2
    t = [pooled.count(v) for v in set(pooled)]
    unadj = Fraction(n1 * n2 * (N + 1), 12)
    ties = -Fraction(n1 * n2 * sum(k ** 3 - k for k in t), 12 * N * (N - 1))
    return {"r1": r1, "r2": r2, "e1": Fraction(n1 * (N + 1), 2), "unadj": unadj, "ties": ties, "var": unadj + ties}


@pytest.mark.parametrize(("seed", "n0", "n1", "levels", "shift"),
                         [(1, 120, 137, 5, 0.0), (2, 250, 90, 7, 0.25), (3, 102, 99, 3, -0.2), (4, 300, 310, 1000, 0.1)])
def test_numbers_against_exact_reference_and_scipy(seed, n0, n1, levels, shift):
    x0, x1 = sample(seed, n0, n1, levels, shift)
    ref = reference(x0, x1)
    st = ranksum_stats(np.array(x0 + x1, dtype=np.float64), np.array([0.0] * n0 + [1.0] * n1))
    assert st["sum"][0] == float(ref["r1"]) and st["sum"][1] == float(ref["r2"])
    assert st["exp"][0] == float(ref["e1"])
    assert st["unadj"] == pytest.approx(float(ref["unadj"]), rel=1e-14)
    assert st["ties"] == pytest.approx(float(ref["ties"]), rel=1e-12, abs=1e-12)
    assert st["var"] == pytest.approx(float(ref["var"]), rel=1e-14)
    z = float(ref["r1"] - ref["e1"]) / math.sqrt(float(ref["var"]))
    assert st["z"] == pytest.approx(z, rel=1e-12, abs=1e-12)
    mw = SS.mannwhitneyu(x0, x1, use_continuity=False, method="asymptotic", alternative="two-sided")
    assert st["p"] == pytest.approx(float(mw.pvalue), rel=1e-9)
    # scipy's U is the group-1 rank sum minus n1(n1+1)/2
    assert float(mw.statistic) == pytest.approx(float(ref["r1"]) - n0 * (n0 + 1) / 2, abs=1e-9)


def test_no_ties_has_no_adjustment():
    st = ranksum_stats(np.arange(1.0, 241.0)[::-1], np.array([0.0] * 100 + [1.0] * 140))
    assert st["ties"] == 0 and st["var"] == st["unadj"] == 100 * 140 * 241 / 12


def test_printed_layout():
    x0, x1 = sample(5, 130, 120, 6, 0.15)
    it, out = mk(x0 + x1, [0] * 130 + [1] * 120)
    it.dispatch(f"ranksum {Y}, by({BY})")
    lines = out.getvalue().split("\n")
    ref = reference(x0, x1)
    assert lines[:3] == ["", "Two-sample Wilcoxon rank-sum (Mann–Whitney) test", ""]
    assert lines[3] == "Treatment_~r |      Obs    Rank sum    Expected"
    assert re.fullmatch(r"-{13}\+-{33}", lines[4]) and lines[4] == lines[7]
    assert lines[3].index("|") == lines[4].index("+") == 13
    assert re.fullmatch(r" {11}0 \|      130 +\S+ +\S+", lines[5])
    assert re.fullmatch(r" {11}1 \|      120 +\S+ +\S+", lines[6])
    assert re.fullmatch(r" {4}Combined \|      250 +\S+ +\S+", lines[8])
    assert lines[5].split()[3] == gnum(float(ref["r1"]), 10)
    assert lines[10].startswith("Unadjusted variance") and lines[11].startswith("Adjustment for ties")
    assert lines[12] == " " * 21 + "-" * 10 and lines[13].startswith("Adjusted variance")
    assert all(len(lines[i]) == 31 for i in (10, 11, 12, 13))
    assert lines[15] == "H0: Outcom~l(Treatm~r==0) = Outcom~l(Treatm~r==1)"
    assert re.fullmatch(r" {9}z = [ -]\d\.\d{3}", lines[16])
    assert re.fullmatch(r"Prob > \|z\| = \d\.\d{4}", lines[17])
    assert lines[19:21] == ["Note: Exact p-value is not computed by default for sample sizes > 200.",
                            "      Use option exact to compute it."]
    z = float((ref["r1"] - ref["e1"])) / math.sqrt(float(ref["var"]))
    assert float(lines[16].split("=")[1]) == pytest.approx(z, abs=5.1e-4)
    assert it.r["N_1"] == 130 and it.r["N_2"] == 120 and it.r["group1"] == 0
    assert it.r["sum_obs"] == float(ref["r1"]) and it.r["sum_exp"] == float(ref["e1"])
    assert it.r["Var_a"] == pytest.approx(float(ref["var"]), rel=1e-14)


def test_number_format_rule():
    """%10.0g: at most nine characters of digits and point, then fewer decimals; large integers whole."""
    for x, want in [(361524.5, "361524.5"), (301122.0, "301122"), (21093400.0, "21093400"),
                    (-41277.3194, "-41277.319"), (-212844.906, "-212844.91"), (20104772.836, "20104773"),
                    (0.5, ".5"), (1234.5678912, "1234.5679")]:
        assert gnum(x, 10) == want


def test_if_and_missing_rows_dropped():
    x0, x1 = sample(6, 140, 130, 5, 0.1)
    n = 270
    y = x0 + x1 + [4.0] * 30 + [M.SYSMISS, 2.0]
    g = [0] * 140 + [1] * 130 + [0] * 15 + [1] * 15 + [0, M.SYSMISS]
    keep = [1] * n + [0] * 30 + [1, 1]
    it, out = mk(y, g, extra=[("keep", keep)])
    it.dispatch(f"ranksum {Y} if keep==1, by({BY})")
    ref = reference(x0, x1)
    assert it.r["N_1"] == 140 and it.r["N_2"] == 130 and it.r["sum_obs"] == float(ref["r1"])


@pytest.mark.parametrize("cmd", [
    f"ranksum {Y}, by({BY}) exact", f"ranksum {Y}, by({BY}) porder", f"ranksum {Y}, by({BY}) exact porder",
    f"ranksum {Y}", f"ranksum {Y} {Y}, by({BY})", f"ranksum {Y}, by({BY} {Y})",
    f"bysort {BY}: ranksum {Y}, by({BY})", f"ranksum {Y} [fweight=w], by({BY})", f"ranksum {Y} [pweight=w], by({BY})",
])
def test_unwitnessed_forms_refused_before_printing(cmd):
    x0, x1 = sample(7, 130, 130, 5)
    it, out = mk(x0 + x1, [0] * 130 + [1] * 130, extra=[("w", [1] * 260)])
    with pytest.raises(Unsupported):
        it.dispatch(cmd)
    assert out.getvalue() == ""


def test_sample_size_200_or_fewer_refused():
    for n0, n1 in ((100, 100), (60, 40), (120, 80)):
        x0, x1 = sample(8, n0, n1, 5)
        it, out = mk(x0 + x1, [0] * n0 + [1] * n1)
        with pytest.raises(Unsupported, match="observations"):
            it.dispatch(f"ranksum {Y}, by({BY})")
        assert out.getvalue() == ""
    x0, x1 = sample(8, 104, 97, 5)              # 201: the note's "> 200" holds
    it, out = mk(x0 + x1, [0] * 104 + [1] * 97)
    it.dispatch(f"ranksum {Y}, by({BY})")
    assert "Note: Exact p-value" in out.getvalue()


def test_group_shapes_refused():
    x0, x1 = sample(9, 130, 130, 5)
    y = x0 + x1
    cases = [([0] * 130 + [1] * 129 + [2], "3 groups"), ([0] * 260, "1 group"), ([1] * 130 + [2] * 130, "values other"),
             ([0] * 130 + [0.5] * 130, "values other"), ([-1] * 130 + [1] * 130, "values other")]
    for g, why in cases:
        it, out = mk(y, g)
        with pytest.raises(Unsupported):
            it.dispatch(f"ranksum {Y}, by({BY})")
        assert out.getvalue() == "", why
    it, out = mk(y, [0] * 130 + [1] * 130, vlabel="arm", labels={"arm": {0.0: "control", 1.0: "treated"}})
    with pytest.raises(Unsupported, match="value labels"):
        it.dispatch(f"ranksum {Y}, by({BY})")


def test_short_by_name_and_string_variables_refused():
    x0, x1 = sample(10, 130, 130, 5)
    it, out = mk(x0 + x1, [0] * 130 + [1] * 130, gname="arm")
    with pytest.raises(Unsupported, match="12 characters"):
        it.dispatch(f"ranksum {Y}, by(arm)")
    it, out = mk(x0 + x1, [0] * 130 + [1] * 130, gname="Twelve_chars")
    with pytest.raises(Unsupported, match="12 characters"):
        it.dispatch(f"ranksum {Y}, by(Twelve_chars)")
    it, out = mk(x0 + x1, [0] * 130 + [1] * 130)
    it.ds.vars[0] = Variable(Y, "str4", np.array(["a"] * 260, dtype=object))
    with pytest.raises(Unsupported, match="string"):
        it.dispatch(f"ranksum {Y}, by({BY})")
    it, out = mk(x0 + x1, [0] * 130 + [1] * 130)
    it.ds.vars[1] = Variable(BY, "str4", np.array(["a"] * 130 + ["b"] * 130, dtype=object))
    with pytest.raises(Unsupported, match="string"):
        it.dispatch(f"ranksum {Y}, by({BY})")


def test_unknown_option_is_a_stata_error_not_a_guess():
    from ose.errors import StataError
    x0, x1 = sample(11, 130, 130, 5)
    it, out = mk(x0 + x1, [0] * 130 + [1] * 130)
    with pytest.raises(StataError, match="not allowed"):
        it.dispatch(f"ranksum {Y}, by({BY}) level(90)")
    assert out.getvalue() == ""


def test_abbreviation():
    # no other column shares head and tail: first width-2 characters, '~', last character
    assert _cut("Short", 12, ["Short"]) == "Short"
    assert _cut("Treatment_Arm_Indicator", 12, ["Treatment_Arm_Indicator"]) == "Treatment_~r"
    assert _cut("Treatment_Arm_Indicator", 8, ["Treatment_Arm_Indicator"]) == "Treatm~r"
    assert _cut("Exactly12chr", 12, ["Exactly12chr"]) == "Exactly12chr"
    assert _cut("Thirteen_chars", 12, ["Thirteen_chars"]) == "Thirteen_c~s"


def test_other_columns_force_a_longer_tail():
    # a column with the same head and the same last character: one more character of the tail is kept
    cols = ["Treatment_Arm_Indicator", "Treatment_Arm_Indicatir"]
    assert _cut("Treatment_Arm_Indicator", 12, cols) == "Treatment~or"
    assert _cut("Treatment_Arm_Indicator", 8, cols) == "Treat~or"
    assert _cut("Treatment_Arm_Indicatir", 12, cols) == "Treatment~ir"
    # different tails: nothing collides, the short form stays
    assert _cut("Treatment_Arm_Indicator", 12, ["Treatment_Arm_Indicator", "Treatment_Arm_Indicatox"]) == "Treatment_~r"


def test_short_colliding_column_refused():
    # a column that shares head and tail but is short enough to print whole: that rendering is unwitnessed
    with pytest.raises(Unsupported, match="ranksum: cannot abbreviate"):
        _cut("Treat_Indicator", 8, ["Treat_Indicator", "Treat_r"])


def test_non_ascii_name_refused():
    with pytest.raises(Unsupported, match="non-ASCII"):
        _cut("Gruppenzugeh\u00f6rigkeit_Test", 12, [])
