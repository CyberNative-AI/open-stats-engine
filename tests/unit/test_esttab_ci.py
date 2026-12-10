"""esttab, ci on the active result of one posted xlincom contrast: the table, r(coefs) and its refusals."""

import io
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

MARGINS = [.3, .4, .5, .10, .20, .30]


def posted_session(margins, covariance, df=4536, n=4537):
    out = io.StringIO()
    it = Interp(out=out)
    sample = np.ones(it.ds.N, dtype=bool)
    it.e = {
        "cmd": "margins", "_b": np.array(margins), "V": np.array(covariance),
        "_colnames": [f"{i}._at" for i in range(1, len(margins) + 1)],
        "df_r": df, "N": n, "_sample": sample, "_sample_ds": it.ds, "_sample_epoch": it.ds.row_epoch,
    }
    return it, out


def covariance(off_diagonal):
    v = np.diag([.0003, .0002, .0004, .0003, .0002, .0004])
    v[5, 3] = v[3, 5] = off_diagonal
    return v


def run(it, out, contrast="6._at-4._at"):
    it.dispatch(f"xlincom {contrast}, post")
    out.seek(0), out.truncate()
    it.dispatch("esttab, ci")
    return out.getvalue().splitlines()


def test_display_stars_and_returned_matrix():
    it, out = posted_session(MARGINS, covariance(-.0001))
    lines = run(it, out)
    estimate, variance = .20, .0004 + .0003 + 2 * .0001
    se = np.sqrt(variance)
    critical = t.ppf(.975, 4536)
    lower, upper = estimate - critical * se, estimate + critical * se
    assert lines == [
        "", "-" * 38, " " * 32 + "(1)   ", " " * 34 + ".   ", "-" * 38,
        "lc_1" + " " * 26 + "0.200***",
        f"{'[%.3f,%.3f]' % (lower, upper):>35}   ",
        "-" * 38, "N" + " " * 30 + "4537   ", "-" * 38,
        "95% confidence intervals in brackets", "* p<0.05, ** p<0.01, *** p<0.001",
    ]
    it.dispatch("matrix ci1 = r(coefs)")
    m = it.matrices["ci1"]
    assert m.rn == ["lc_1"] and m.cn == ["b", "ci_l", "ci_u", "p"]
    np.testing.assert_allclose(m.a, [[estimate, lower, upper, 2 * t.sf(estimate / se, 4536)]], rtol=1e-12)


def test_covariance_changes_the_displayed_interval_and_matrix():
    with_cov, out1 = posted_session(MARGINS, covariance(-.0003))
    without, out2 = posted_session(MARGINS, covariance(0.))
    a, b = run(with_cov, out1), run(without, out2)
    with_cov.dispatch("matrix a = r(coefs)")
    without.dispatch("matrix b = r(coefs)")
    assert a[6] != b[6]
    assert with_cov.matrices["a"].a[0, 1] != pytest.approx(without.matrices["b"].a[0, 1], abs=1e-4)


def test_second_arm_is_its_own_contrast():
    it, out = posted_session(MARGINS, covariance(0.))
    lines = run(it, out, "3._at-1._at")
    assert lines[5] == "lc_1" + " " * 26 + "0.200***"
    assert lines[8] == "N" + " " * 30 + "4537   "


@pytest.mark.parametrize("rest", ["esttab, ci b(3)", "esttab, ci se", "esttab, ci level(90)", "esttab, se b(3)", "esttab, se ci"])
def test_refuses_forms_outside_the_witnessed_call(rest):
    it, out = posted_session(MARGINS, covariance(0.))
    it.dispatch("xlincom 6._at-4._at, post")
    out.seek(0), out.truncate()
    with pytest.raises(Unsupported):
        it.dispatch(rest)
    assert not out.getvalue()


def test_refuses_other_active_results_and_unwitnessed_magnitudes():
    it, out = posted_session(MARGINS, covariance(0.))
    with pytest.raises(Unsupported, match="one posted xlincom contrast"):
        it.dispatch("esttab, ci")  # the margins post itself, not a contrast
    for first in (5., .1005):  # a contrast of 4.9, or one of 0.0005: both outside the witnessed magnitudes
        big, out = posted_session([.3, .4, .5, .1, .2, first], covariance(0.))
        big.dispatch("xlincom 6._at-4._at, post")
        if first == .1005:
            big.e["_b"] = np.array([.0005])
        with pytest.raises(Unsupported, match="magnitude"):
            big.dispatch("esttab, ci")
