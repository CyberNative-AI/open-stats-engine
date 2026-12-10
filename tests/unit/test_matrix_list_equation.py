"""matrix list of a matrix whose columns share one equation name (esttab's r(coefs)), and how that name travels."""

import numpy as np
import pytest

from test_esttab_ci import MARGINS, covariance, posted_session  # puts engine/ on sys.path first
from ose.commands.matrix import Matrix  # noqa: E402
from ose.errors import Unsupported  # noqa: E402

# Four rows of our own values (b ci_l ci_u p), one per formatting case the witnessed lists pin:
# a negative with eight decimals, a trailing zero, an exponent cell, and a small fixed cell.
LOGGED = [
    ("lc_1  -.04172365  -.08311924    .0263519   .31946208", [-.04172365, -.08311924, .0263519, .31946208]),
    ("lc_1  -.15832017  -.21590446  -.10073588   4.812e-07", [-.15832017, -.21590446, -.10073588, 4.812e-07]),
    ("lc_1   .04419873  -.00261537   .09101283   .05830462", [.04419873, -.00261537, .09101283, .05830462]),
    ("lc_1   .08537119   .04219706   .12854532   .00002417", [.08537119, .04219706, .12854532, 2.417e-05]),
]


def session_with(rows):
    it, out = posted_session(MARGINS, covariance(0.))
    it.matrices["iv"] = Matrix(np.array([v for _, v in rows]), ["lc_1"] * len(rows), ["b", "ci_l", "ci_u", "p"],
                               None, "active")
    out.seek(0), out.truncate()
    return it, out


def test_rows_print_in_the_witnessed_cell_forms():
    it, out = session_with(LOGGED)
    it.dispatch("mat list iv")
    assert out.getvalue().splitlines() == [
        "", "iv[4,4]",
        "          active:     active:     active:     active:",
        "               b        ci_l        ci_u           p",
        *[text for text, _ in LOGGED],
    ]


def test_equation_survives_result_copy_and_row_join_only():
    it, out = posted_session(MARGINS, covariance(0.))
    posted = dict(it.e)
    for n in (1, 2):
        it.e = dict(posted)  # the margins post again, as the source's loop does before every contrast
        it.dispatch("xlincom 6._at-4._at, post")
        it.dispatch("esttab, ci")
        it.dispatch(f"mat iv{n} = r(coefs)")
        assert it.matrices[f"iv{n}"].ce == "active"
    it.dispatch("mat iv = iv1\\iv2")
    assert it.matrices["iv"].ce == "active" and it.matrices["iv"].rn == ["lc_1", "lc_1"]
    for rest in ("mat w = iv1, iv2", "mat w = iv'"):
        with pytest.raises(Unsupported, match="column equation"):
            it.dispatch(rest)
    it.dispatch("mat z = J(1, 4, 0)")
    with pytest.raises(Unsupported, match="column equation"):
        it.dispatch("mat w = iv1\\z")  # a row join of an equation matrix with one that has none


def test_esttab_se_result_prints_b_se_p_under_the_equation():
    it, out = posted_session(MARGINS, covariance(-.0001))
    it.dispatch("xlincom 6._at-4._at, post")
    it.e["V"] = np.array([[.01]])  # se .1: a p-value that prints in the fixed form
    it.dispatch("esttab, se")
    it.dispatch("mat dd1 = r(coefs)")
    out.seek(0), out.truncate()
    it.dispatch("mat list dd1")
    lines = out.getvalue().splitlines()
    assert lines[:4] == ["", "dd1[1,3]", "          active:     active:     active:",
                         "               b          se           p"]
    assert lines[4].startswith("lc_1") and len(lines[4]) == 4 + 3 * 12


@pytest.mark.parametrize("value", [0., 1., -12.5, .999999999, -.999999999, 1e-10, 1e-5 * .9, 1.2e-5, np.nan])
def test_refuses_values_outside_the_witnessed_forms(value):
    it, out = session_with([LOGGED[0]])
    it.matrices["iv"].a[0, 3] = value
    with pytest.raises(Unsupported):
        it.dispatch("mat list iv")
    assert not out.getvalue()


@pytest.mark.parametrize("rest", ["mat list iv, format(%9.3f)", "mat list iv iv", "matrix list iv, noheader"])
def test_refuses_options_and_several_names(rest):
    it, out = session_with(LOGGED)
    with pytest.raises(Unsupported):
        it.dispatch(rest)
    assert not out.getvalue()


def test_refuses_a_plain_matrix_and_a_matrix_wider_than_the_screen():
    it, out = session_with(LOGGED)
    it.dispatch("mat plain = (1, 2 \\ 3, 4)")
    with pytest.raises(Unsupported, match="column equation"):
        it.dispatch("mat list plain")
    it.set_width(39)  # legacy linesize() 40
    with pytest.raises(Unsupported, match="wider than the screen"):
        it.dispatch("mat list iv")
    assert not out.getvalue()
