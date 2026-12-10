"""Two-sample and paired t tests.

Oracle: the authors' data and log of 5T2U2K (doi:10.7910/DVN/5T2U2K, CC0 1.0, retrieved 2026-11-24), four tables
that must reproduce byte for byte (skipped when the cache does not hold the two files). The arithmetic is checked
apart from the engine: exact Decimal sums for means, sds and the pooled standard error, and on 2 degrees of freedom
the closed-form Student-t distribution F(t) = 1/2 + t / (2 sqrt(2 + t^2)), so no p-value comes from scipy."""
import io
import math
import os
import re
import sys
from decimal import Decimal, getcontext

import numpy as np
import pytest
from scipy.stats import ttest_rel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.commands.ttest import ttest_by_stats  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

getcontext().prec = 60


def mk(vals, grp, labels=None, vl=""):
    vs = [Variable("y", "double", np.asarray(vals, dtype=np.float64)),
          Variable("grp", "double", np.asarray(grp, dtype=np.float64), vlabel=vl)]
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs, value_labels=labels or {})
    return it, out


def dec_stats(a, b):
    a, b = [Decimal(x) for x in a], [Decimal(x) for x in b]

    def ms(z):
        m = sum(z) / len(z)
        return m, sum((v - m) ** 2 for v in z) / (len(z) - 1)

    (m1, v1), (m2, v2) = ms(a), ms(b)
    n1, n2 = len(a), len(b)
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    se = (sp2 * (Decimal(1) / n1 + Decimal(1) / n2)).sqrt()
    return m1 - m2, se, (m1 - m2) / se


def test_two_df_closed_form():
    # groups {1, 3} and {2, 6}: df = 2, so F(t) has a closed form.
    st = ttest_by_stats(np.array([1.0, 3.0, 2.0, 6.0]), np.array([0.0, 0.0, 1.0, 1.0]))
    diff, se, t = dec_stats([1, 3], [2, 6])
    assert st["df"] == 2
    assert st["diff"] == pytest.approx(float(diff), rel=1e-15)
    assert st["se"] == pytest.approx(float(se), rel=1e-14)
    assert st["t"] == pytest.approx(float(t), rel=1e-14)
    tf = float(t)
    F = 0.5 + tf / (2 * math.sqrt(2 + tf * tf))
    assert st["p_l"] == pytest.approx(F, rel=1e-12)
    assert st["p_u"] == pytest.approx(1 - F, rel=1e-12)
    assert st["p"] == pytest.approx(2 * min(F, 1 - F), rel=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_against_decimal(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 1, 37).round(6), rng.normal(0.3, 2, 52).round(6)
    st = ttest_by_stats(np.concatenate([a, b]), np.array([0.0] * 37 + [1.0] * 52))
    diff, se, t = dec_stats([repr(float(x)) for x in a], [repr(float(x)) for x in b])
    assert st["diff"] == pytest.approx(float(diff), rel=1e-12)
    assert st["se"] == pytest.approx(float(se), rel=1e-12)
    assert st["t"] == pytest.approx(float(t), rel=1e-12)
    assert st["df"] == 87


def test_layout_and_missing_rows_dropped():
    it, out = mk([1, 3, 2, 6, M.SYSMISS, 4], [0, 0, 1, 1, 1, M.SYSMISS])
    it.dispatch("ttest y, by(grp)")
    lines = out.getvalue().split("\n")
    assert lines[1] == "Two-sample t test with equal variances"
    assert lines[3] == "   Group |     Obs        Mean    Std. err.   Std. dev.   [95% conf. interval]"
    assert lines[5].startswith("       0 |       2           2           1    1.414214")
    assert lines[6].startswith("       1 |       2           4           2    2.828427")
    assert lines[8].startswith("Combined |       4           3 ")
    assert lines[10].startswith("    diff |                  -2    2.236068    ")
    assert re.fullmatch(r" {4}diff = mean\(0\) - mean\(1\) +t = {2}-0\.8944", lines[12]) and len(lines[12]) == 78
    assert lines[13] == "H0: diff = 0" + " " * 37 + "Degrees of freedom =        2"
    assert it.r["N_1"] == 2 and it.r["N_2"] == 2 and it.r["df_t"] == 2


@pytest.mark.parametrize("cmd", ["ttest y == 0", "ttest y, by(grp) unequal", "ttest y, by(grp) welch",
                                 "ttest y, by(grp) level(90)", "ttest y", "bysort grp: ttest y, by(grp)"])
def test_unwitnessed_forms_refused(cmd):
    it, out = mk([1, 3, 2, 6], [0, 0, 1, 1])
    with pytest.raises(Unsupported):
        it.dispatch(cmd)


def test_if_condition_with_double_equals_is_not_the_paired_form():
    """`ttest y if k==0, by(grp)` is the two-sample form on a subset; only the varlist decides the form."""
    vs = [Variable("y", "double", np.asarray([1, 3, 2, 6, 50, 70], dtype=np.float64)),
          Variable("grp", "double", np.asarray([0, 0, 1, 1, 0, 1], dtype=np.float64)),
          Variable("k", "double", np.asarray([0, 0, 0, 0, 1, 1], dtype=np.float64))]
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs, value_labels={})
    it.dispatch("ttest y if k==0, by(grp)")
    lines = out.getvalue().split("\n")
    assert lines[1] == "Two-sample t test with equal variances"
    assert lines[5].startswith("       0 |       2           2           1    1.414214")
    assert it.r["N_1"] == 2 and it.r["N_2"] == 2 and it.r["df_t"] == 2


def mk_paired(a, b, names=("diff", "followup"), keep=None, extra=()):
    vals = [(names[0], a), (names[1], b)]
    if keep is not None:
        vals.append(("keep", keep))
    vals.extend((name, a) for name in extra)
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", np.asarray(values, dtype=np.float64)) for name, values in vals])
    return it, out


def test_paired_layout_and_complete_pairs_with_if():
    it, out = mk_paired([1.5, 3, 7.5, M.SYSMISS, 8.75, 75.25],
                        [0.5, 0.75, 4.75, 6.25, M.EXT["a"], 21.5], keep=[1, 1, 1, 1, 1, 0])
    it.dispatch("ttest diff == followup if keep==1")
    lines = out.getvalue().splitlines()
    assert lines[1] == "Paired t test"
    assert lines[2] == lines[9] == "-" * 78
    assert lines[3] == "Variable |     Obs        Mean    Std. err.   Std. dev.   [95% conf. interval]"
    assert lines[4] == lines[7] == "---------+" + "-" * 68
    assert lines[5].split()[:4] == ["diff", "|", "3", "4"]
    assert lines[6].split()[:4] == ["followup", "|", "3", "2"]
    assert lines[8].split()[:4] == ["diff", "|", "3", "2"]
    assert lines[10][:66].rstrip() == "     mean(diff) = mean(diff - followup)"
    assert lines[10][66:70] == "t = " and len(lines[10]) == 78
    assert lines[11] == f"{' H0: mean(diff) = 0':49}Degrees of freedom =        2"
    assert lines[12] == ""
    assert lines[13] == " Ha: mean(diff) < 0           Ha: mean(diff) != 0           Ha: mean(diff) > 0"
    assert re.fullmatch(r" Pr\(T < t\) = \d\.\d{4} {9}Pr\(\|T\| > \|t\|\) = \d\.\d{4} {10}Pr\(T > t\) = \d\.\d{4}", lines[14])
    assert it.r["N_1"] == it.r["N_2"] == 3
    assert it.r["sd"] == pytest.approx(math.sqrt(0.8125))


@pytest.mark.parametrize(
    "names, extra, labels, equation",
    [
        (("irisSensorIndoor", "irisSensorOutdoor"), (), ("ir~ndoor", "ir~tdoor"),
         "irisSensorIndoor - irisSensorOutd~r"),
        (("orchard_sensor_before", "orchard_sensor_after"), ("orchard_backup_before",),
         ("orchar..", "orchar~r"), "orchard_sensor~e - orchard_sensor~r"),
    ],
)
def test_paired_name_abbreviation(names, extra, labels, equation):
    it, out = mk_paired([6.25, 4.75, 3.5], [2.5, 8.125, 6.75], names, extra=extra)
    it.dispatch(f"ttest {names[0]}=={names[1]}")
    lines = out.getvalue().splitlines()
    assert (lines[5][:8], lines[6][:8]) == labels
    assert lines[10][:66].rstrip() == f"     mean(diff) = mean({equation})"


@pytest.mark.parametrize("seed, shift", [(17, -0.6), (63, 0.0), (208, 0.4)])
def test_paired_against_scipy(seed, shift):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=47)
    b = 0.7 * a + rng.normal(shift, 0.5, size=len(a))
    it, out = mk_paired(a, b)
    it.dispatch("ttest diff==followup")
    ref = ttest_rel(a, b)
    assert it.r["t"] == pytest.approx(ref.statistic, abs=1e-14)
    assert it.r["df_t"] == ref.df
    for key, alternative in (("p", "two-sided"), ("p_l", "less"), ("p_u", "greater")):
        assert it.r[key] == pytest.approx(ttest_rel(a, b, alternative=alternative).pvalue, abs=1e-14)
    bounds = tuple(map(float, out.getvalue().splitlines()[8].split()[-2:]))
    assert bounds == pytest.approx(tuple(ref.confidence_interval()), abs=5e-8)


@pytest.mark.parametrize("cmd", ["ttest diff == 2 if keep==1", "ttest diff = 2", "ttest diff==followup, unpaired",
                                 "ttest diff==followup, unequal", "ttest diff==followup, level(90)",
                                 "ttest diff==followup, by(keep)", "ttest diff==followup [fw=keep]",
                                 "bysort keep: ttest diff==followup", "ttest diff==followup in 1",
                                 "ttest diff==followup if keep==0", "ttest diff==diff"])
def test_paired_unwitnessed_forms_refused(cmd):
    it, out = mk_paired([6.25, 4.75, 3.5], [2.5, 8.125, 6.75], keep=[1, 1, 0])
    with pytest.raises(Unsupported):
        it.dispatch(cmd)
    assert "Paired t test" not in out.getvalue()


def test_group_shapes_refused():
    for grp in ([0, 1, 2, 2], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0.5, 0.5]):
        it, out = mk([1, 3, 2, 6], grp)
        with pytest.raises(Unsupported):
            it.dispatch("ttest y, by(grp)")


# --- the authors' data -------------------------------------------------------------------------------------------

CACHE = os.environ.get("OSE_CACHE", os.path.expanduser("~/.cache/open-stats-engine")) + "/dataverse/"
DTA, LOG = CACHE + "7240173.orig", CACHE + "7240177"


@pytest.mark.skipif(not (os.path.exists(DTA) and os.path.exists(LOG)), reason="5T2U2K files not cached")
def test_real_data_blocks_match_log_text():
    from ose.dta import read_dta
    log = open(LOG, encoding="latin-1").read().replace("\r", "").split("\n")
    cmds = [i for i, l in enumerate(log) if l.startswith(". ttest ")]
    assert len(cmds) == 4
    for i in cmds:
        out = io.StringIO()
        it = Interp(out=out)
        it.ds = read_dta(DTA)
        it.dispatch(log[i][2:].rstrip())
        got = out.getvalue().rstrip("\n").split("\n")
        j, want = i + 1, []
        while not log[j].startswith(". "):
            want.append(log[j])
            j += 1
        while want and want[-1] == "":
            want.pop()
        assert got == want
