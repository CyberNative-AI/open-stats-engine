"""esttab, se on the active result of one posted xlincom contrast: the 28-wide table, r(coefs) and its refusals."""

import numpy as np
import pytest
from scipy.stats import t

from test_esttab_ci import MARGINS, covariance, posted_session  # puts engine/ on sys.path first
from ose.errors import Unsupported  # noqa: E402

WIDTH = 28


def run(it, out, contrast="6._at-4._at"):
    it.dispatch(f"xlincom {contrast}, post")
    out.seek(0), out.truncate()
    it.dispatch("esttab, se")
    return out.getvalue().splitlines()


def test_display_stars_and_returned_matrix():
    it, out = posted_session(MARGINS, covariance(-.0001))
    lines = run(it, out)
    se = np.sqrt(.0004 + .0003 + 2 * .0001)
    assert lines == [
        "", "-" * WIDTH, f"{'':12}{'(1)':>13}   ", f"{'':12}{'.':>13}   ", "-" * WIDTH,
        f"{'lc_1':12}{'0.200':>13}***", f"{'':12}{'(%#.3g)' % se:>13}   ",
        "-" * WIDTH, f"{'N':12}{'4537':>13}   ", "-" * WIDTH,
        "Standard errors in parentheses", "* p<0.05, ** p<0.01, *** p<0.001",
    ]
    it.dispatch("matrix did1 = r(coefs)")
    m = it.matrices["did1"]
    assert m.rn == ["lc_1"] and m.cn == ["b", "se", "p"]
    np.testing.assert_allclose(m.a, [[.20, se, 2 * t.sf(.20 / se, 4536)]], rtol=1e-12)


def test_small_estimate_and_trailing_zero_cells():
    it, out = posted_session(MARGINS, covariance(0.))
    it.dispatch("xlincom 6._at-4._at, post")
    it.e["_b"] = np.array([-.006667])
    it.e["V"] = np.array([[.0009]])
    out.seek(0), out.truncate()
    it.dispatch("esttab, se")
    lines = out.getvalue().splitlines()
    assert lines[5] == f"{'lc_1':12}{'-0.00667':>13}   "  # the logged topic-5 cell, no star at t = -0.22
    assert len(lines[5]) == WIDTH
    assert lines[6][12:].strip() == "(0.0300)" and len(lines[6]) == WIDTH


@pytest.mark.parametrize("rest", ["esttab, se b(3)", "esttab, se ci", "esttab, se level(90)", "esttab, se star"])
def test_refuses_forms_outside_the_witnessed_call(rest):
    it, out = posted_session(MARGINS, covariance(0.))
    it.dispatch("xlincom 6._at-4._at, post")
    out.seek(0), out.truncate()
    with pytest.raises(Unsupported):
        it.dispatch(rest)
    assert not out.getvalue()


def test_refuses_the_margins_post_and_unwitnessed_magnitudes():
    it, out = posted_session(MARGINS, covariance(0.))
    with pytest.raises(Unsupported, match="one posted xlincom contrast"):
        it.dispatch("esttab, se")
    it.dispatch("xlincom 6._at-4._at, post")
    it.e["V"] = np.array([[1e-8]])  # se 0.0001: below the witnessed range
    with pytest.raises(Unsupported, match="magnitude"):
        it.dispatch("esttab, se")
