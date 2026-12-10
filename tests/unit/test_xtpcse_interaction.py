"""Invented fixtures for sample factor cells, rank and unidentified reads."""

import io
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


FIXTURES = Path(__file__).with_name("fixtures")
PLAIN = "xtpcse qx_out qx_a qx_b"
OPTIONS = " if qx_keep == 1, hetonly corr(ar1)"
UNIDENTIFIED = "coefficient depends on which collinear term is omitted"


@pytest.fixture
def panel(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=tmp_path, out=out)
    shutil.copyfile(FIXTURES / "xtpcse-interaction.csv", tmp_path / "panel.csv")
    # The independent fixture reference consumes the decimal inputs as doubles.
    it.exec_line("set type double")
    it.exec_line("set linesize 100")
    it.exec_line('import delimited "panel.csv", clear')
    it.exec_line("xtset qx_unit qx_yr")
    out.seek(0)
    out.truncate()
    return it, out


def test_collinear_interaction_fit_refuses_before_printing(panel):
    """Collinear interaction cells put printed coefficients in the null-space support.

    In both open witnesses the published table omits other terms than its own notes name, so
    the coefficient and p-value printed for those terms are not settled. The fit refuses
    before any output and leaves no estimation results behind.
    """
    it, out = panel
    with pytest.raises(Unsupported, match="collinear factor interactions"):
        it.exec_line(PLAIN + " i.qx_unit i.qx_yr##i.qx_zone" + OPTIONS)
    assert "Het-corrected" not in out.getvalue()
    assert "|" not in out.getvalue()
    assert not (it.e or {}).get("cmd")
    # The same design without the collinear interaction still fits and prints.
    it.exec_line(PLAIN + " i.qx_unit" + OPTIONS)
    assert it.e["cmd"] == "xtpcse"
    assert "Het-corrected" in out.getvalue()


def test_duplicate_guard_and_invariant_readers(panel, tmp_path):
    it, out = panel
    it.exec_line("gen qx_copy = qx_a")
    it.exec_line(PLAIN + " qx_copy" + OPTIONS)
    assert "note: qx_copy omitted because of collinearity" in out.getvalue()
    assert re.search(r"qx_copy +\| +0 +\(omitted\)", out.getvalue())
    assert it.e["_collinear"] == {"qx_a", "qx_copy"}
    it.exec_line("eststo duplicated")
    for command in (
        "display _b[qx_a]",
        "display _b[qx_copy]",
        "display _se[o.qx_copy]",
        "test qx_a",
        "test o.qx_copy",
        "testparm qx_copy",
        "lincom qx_a + qx_b",
        "esttab duplicated using unsafe.rtf, se keep(qx_copy)",
        "estimates table duplicated, keep(qx_a)",
        "coefplot duplicated, keep(qx_copy)",
    ):
        with pytest.raises(Unsupported, match=UNIDENTIFIED):
            it.exec_line(command)
    assert not (tmp_path / "unsafe.rtf").exists()
    b = it.coef_value("_b", "qx_b")
    assert np.isfinite(b)
    it.exec_line("test qx_b")
    it.exec_line("testparm qx_b")
    it.exec_line("esttab duplicated using identified.rtf, se keep(qx_b)")
    assert (tmp_path / "identified.rtf").is_file()
    it.exec_line("coefplot duplicated, keep(qx_b)")
    it.exec_line("predict double xb_with_copy, xb")
    it.exec_line(PLAIN + OPTIONS)
    it.exec_line("predict double xb_without_copy, xb")
    np.testing.assert_allclose(it.ds.var("xb_with_copy").data, it.ds.var("xb_without_copy").data, atol=1e-12, rtol=1e-12)


def test_ambiguous_pivot_refuses(panel):
    it, _ = panel
    it.exec_line("gen double qx_near = qx_a + 1e-13 * qx_b^2")
    with pytest.raises(Unsupported, match="rank decision not settled"):
        it.exec_line(PLAIN + " qx_near" + OPTIONS)
    assert not it.e


def test_leverage_matches_hat_diagonal_and_out_of_sample_formula(panel):
    it, _ = panel
    it.exec_line("regress qx_out qx_a qx_b if qx_keep == 1")
    mask = it.e["_sample"]
    it.exec_line("predict double hat, leverage")
    it.exec_line("predict double hat_in_sample if e(sample), hat")
    X = np.column_stack([it.ds.var(var).data for var in ("qx_a", "qx_b")] + [np.ones(len(mask))])
    expected = np.diag(X @ np.linalg.inv(X[mask].T @ X[mask]) @ X.T)
    np.testing.assert_allclose(it.ds.var("hat").data, expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(it.ds.var("hat_in_sample").data[mask], expected[mask], atol=1e-13, rtol=0)
    assert np.all(it.ds.var("hat_in_sample").data[~mask] == SYSMISS)
    it.exec_line("regress qx_out qx_a qx_b, robust")
    with pytest.raises(Unsupported, match="requires regress with OLS covariance"):
        it.exec_line("predict robust_hat, leverage")
