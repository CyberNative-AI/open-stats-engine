"""Check posted contrasts through the command and matrix interfaces."""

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


@pytest.fixture
def posted():
    out = io.StringIO()
    it = Interp(out=out)
    # Separate observed slices for the two contrasts, with a positive
    # covariance for the first and a negative one for the changed contrast.
    covariance = np.diag([.09, .02, .04, .09, .02, .04])
    covariance[5, 3] = covariance[3, 5] = .05
    covariance[2, 0] = covariance[0, 2] = -.04
    sample = np.ones(it.ds.N, dtype=bool)
    it.e = {
        "cmd": "margins", "_b": np.array([.1, .8, .7, .5, .3, .2]),
        "V": covariance, "_colnames": [f"{i}._at" for i in range(1, 7)],
        "df_r": 10, "N": 12, "_sample": sample, "_sample_ds": it.ds,
        "_sample_epoch": it.ds.row_epoch,
    }
    return it, out


@pytest.mark.parametrize(("expression", "estimate", "variance"), [
    ("6._at-4._at", -.3, .03),
    ("3._at-1._at", .6, .21),
])
def test_xlincom_posts_estimate_and_covariance(posted, expression, estimate, variance):
    it, out = posted
    it.dispatch(f"xlincom {expression}, post")
    assert out.getvalue().splitlines()[1] == f"        lc_1:  {expression} = 0"
    assert it.eval_scalar_expr("e(N)") == 12
    assert it.eval_scalar_expr("e(df_r)") == 10
    assert it.eval_scalar_expr("_b[lc_1]") == pytest.approx(estimate)
    assert it.eval_scalar_expr("_se[lc_1]") == pytest.approx(np.sqrt(variance))
    assert it.eval_scalar_expr("e(cmd)") == "xlincom"

    se = np.sqrt(variance)
    statistic = estimate / se
    critical = t.ppf(.975, 10)
    table = [estimate, se, statistic, 2 * t.sf(abs(statistic), 10),
             estimate - critical * se, estimate + critical * se, 10, critical, 0]
    it.dispatch("matrix inference = r(table)")
    it.dispatch("matrix estimates = e(b)")
    it.dispatch("matrix covariance = e(V)")
    assert it.matrices["estimates"].cn == ["lc_1"]
    assert it.matrices["covariance"].cn == it.matrices["covariance"].rn == ["lc_1"]
    np.testing.assert_allclose(it.matrices["inference"].a, np.array(table).reshape(-1, 1))
    np.testing.assert_allclose(it.matrices["estimates"].a, [[estimate]])
    np.testing.assert_allclose(it.matrices["covariance"].a, [[variance]])


def test_parenthesized_difference_uses_the_joint_covariance_of_all_four_margins(posted):
    it, out = posted
    # Weights +3 -1 -6 +4. Covariances inside each pair and across pairs both matter.
    it.e["V"][5, 2] = it.e["V"][2, 5] = .01
    it.e["V"][3, 0] = it.e["V"][0, 3] = -.02
    it.e["V"][5, 0] = it.e["V"][0, 5] = .015
    w = np.array([-1, 0, 1, 1, 0, -1], dtype=float)
    variance = w @ it.e["V"] @ w
    diagonal_only = float(np.sum(np.diag(it.e["V"])[[0, 2, 3, 5]]))
    it.dispatch("xlincom ((3._at-1._at)-(6._at-4._at)), post")
    assert out.getvalue().splitlines()[1] == "        lc_1:  (3._at-1._at)-(6._at-4._at) = 0"
    # Hand value: b3-b1-b6+b4 = .7-.1-.2+.5 = .9
    estimate, se = .9, np.sqrt(variance)
    assert it.eval_scalar_expr("e(N)") == 12
    assert it.eval_scalar_expr("e(df_r)") == 10
    assert it.eval_scalar_expr("_b[lc_1]") == pytest.approx(estimate)
    assert it.eval_scalar_expr("_se[lc_1]") == pytest.approx(se)
    critical = t.ppf(.975, 10)
    it.dispatch("matrix inference = r(table)")
    it.dispatch("matrix covariance = e(V)")
    np.testing.assert_allclose(
        it.matrices["inference"].a.ravel(),
        [estimate, se, estimate / se, 2 * t.sf(abs(estimate / se), 10),
         estimate - critical * se, estimate + critical * se, 10, critical, 0])
    np.testing.assert_allclose(it.matrices["covariance"].a, [[variance]])
    # With every off-diagonal term dropped the variance would differ.
    assert abs(np.sqrt(diagonal_only) - se) > 1e-3


def test_parenthesized_difference_sign_swap_negates_the_estimate_and_keeps_the_se(posted):
    it, out = posted
    it.e["V"][5, 2] = it.e["V"][2, 5] = .01
    source = dict(it.e)
    it.dispatch("xlincom ((3._at-1._at)-(6._at-4._at)), post")
    forward = (it.eval_scalar_expr("_b[lc_1]"), it.eval_scalar_expr("_se[lc_1]"))
    forward_table = it.r["table"].copy()
    it.e = source
    it.dispatch("xlincom ((6._at-4._at)-(3._at-1._at)), post")
    swapped = (it.eval_scalar_expr("_b[lc_1]"), it.eval_scalar_expr("_se[lc_1]"))
    assert swapped[0] == pytest.approx(-forward[0])
    assert swapped[1] == pytest.approx(forward[1])
    # Interval endpoints exchange and change sign; p is unchanged.
    assert it.r["table"][4, 0] == pytest.approx(-forward_table[5, 0])
    assert it.r["table"][5, 0] == pytest.approx(-forward_table[4, 0])
    assert it.r["table"][3, 0] == pytest.approx(forward_table[3, 0])


@pytest.mark.parametrize("rest", [
    "6._at-4._at", "6._at-4._at, repost", "6._at-4._at, post level(90)",
    "6._at+4._at, post", "(3._at-1._at)-(6._at-4._at), post",
    "((3._at-1._at)-(6._at-4._at)), repost", "((3._at-1._at)+(6._at-4._at)), post",
    "((3._at-1._at)-(6._at-3._at)), post", "((3._at-1._at)-(6._at-9._at)), post",
    "((3._at-1._at)-(6._at-4._at)-(5._at-2._at)), post", "(((3._at-1._at)-(6._at-4._at))), post",
    "(2*(3._at-1._at)-(6._at-4._at)), post", "((3._at-1._at)-(6._at-4._at)) post",
    "label = 6._at-4._at, post", "_b[6._at]-_b[4._at], post",
    "6._at-6._at, post", "6._at-9._at, post",
])
def test_xlincom_refuses_forms_outside_the_posted_subtraction(posted, rest):
    it, out = posted
    original = it.e
    with pytest.raises(Unsupported) as error:
        it.dispatch(f"xlincom {rest}")
    assert error.value.rc == 199
    assert it.e is original
    assert not out.getvalue()


def test_xlincom_refuses_invalid_variance_and_unposted_fit(posted):
    it, out = posted
    original = it.e
    it.e["V"][5, 3] = it.e["V"][3, 5] = .1
    with pytest.raises(Unsupported, match="invalid contrast variance"):
        it.dispatch("xlincom 6._at-4._at, post")
    assert it.e is original
    it.e = {"cmd": "regress", "N": 12, "df_r": 10}
    with pytest.raises(Unsupported, match="requires posted linear predictive margins"):
        it.dispatch("xlincom 6._at-4._at, post")
    assert not out.getvalue()
