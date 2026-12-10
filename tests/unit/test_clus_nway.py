"""clus_nway two-way component CR1: refusals, an explicit-dummy check and stored results.

The comparison with the authors' printed Table 5 cells lives in
tests/unit/logderived/test_clus_nway_logs.py, which no release exports.
"""
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "engine"), str(ROOT / "tests" / "unit")]

from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from test_reghdfe_twoway import make_interp, synthetic_panel  # noqa: E402


@pytest.mark.parametrize("command", [
    "regress y a, absorb(firm year) vce(cluster firm year)",
    "reghdfe y a, absorb(firm year) vce(cluster firm year a)",
    "reghdfe y a [aw=b], absorb(firm year) vce(cluster firm year)",
    "reghdfe y a, absorb(firm year) vce(cluster firm year) allbaselevels",
    "reghdfe y a, absorb(firm year) cluster(firm year)",
    "reghdfe y a in 1/40, absorb(firm year) vce(cluster firm year)",
    "reghdfe y a, absorb(firm year) vce(cluster firm#year year)",
    "reghdfe y a, absorb(firm year) vce(cluster firm firm)",
])
def test_other_forms_refuse(command):
    output = StringIO()
    it = make_interp(synthetic_panel(seed=1), output)
    with pytest.raises(Unsupported, match="clus_nway"):
        it.exec_line("clus_nway " + command)
    assert "Dependent variable:" not in output.getvalue()


def test_positive_semidefinite_covariance_refuses():
    output = StringIO()
    it = make_interp(synthetic_panel(seed=0), output)
    with pytest.raises(Unsupported, match="positive semidefinite"):
        it.exec_line("clus_nway reghdfe y a, absorb(firm year) vce(cluster firm a)")
    assert "Dependent variable:" not in output.getvalue()


def test_at_least_42_clusters_refuses():
    output = StringIO()
    it = make_interp(synthetic_panel(seed=1), output)
    with pytest.raises(Unsupported, match="at least 42"):
        it.exec_line("clus_nway reghdfe y a, absorb(firm year) vce(cluster a b)")
    assert "Dependent variable:" not in output.getvalue()


def test_adjusted_r2_refuses_on_read_when_residual_degrees_of_freedom_disagree():
    output = StringIO()
    panel = synthetic_panel(seed=1)
    it = make_interp(panel, output)
    # Two year blocks add redundant levels in the unclustered pairwise count.
    year_block = (panel[3] % 2).astype(float)
    it.ds = Dataset([*it.ds.vars, Variable("year_block", "double", year_block)])
    it.exec_line("clus_nway reghdfe y a b c d, absorb(firm year year_block) vce(cluster firm year)")
    # The table prints no r2_a, so the fit stands; only a later read of it refuses.
    assert "Dependent variable:" in output.getvalue()
    assert "r2_a" not in it.e
    with pytest.raises(Unsupported, match=r"r2_a.*degrees of freedom disagree"):
        it.result_value("e", "r2_a")


def test_unstored_results_refuse_on_read():
    it = make_interp(synthetic_panel(seed=1), StringIO())
    it.exec_line("clus_nway reghdfe y a b c d, absorb(firm year) vce(cluster firm year)")
    assert it.result_value("e", "N") == it.e["N"]
    assert it.result_value("e", "df_r") == 8
    assert np.isfinite(it.result_value("e", "r2_a"))
    assert it.coef_value("_b", "a") == it.e["_b"][0]
    # Native reghdfe stores these; the wrapper's own list is unwitnessed, so no silent missing value.
    for name in ("r2", "rmse", "F", "df_a", "rss", "absvars"):
        with pytest.raises(Unsupported, match=rf"e\({name}\)"):
            it.result_value("e", name)


def test_component_cr1_against_explicit_dummy_fit():
    panel = synthetic_panel(seed=1)
    y, x, firm, year = panel
    n, k = x.shape
    indicators = np.column_stack([firm[:, None] == np.arange(1, 12), year[:, None] == np.arange(1, 9)])
    design = np.column_stack([x, np.ones(n), indicators])
    to_reported = np.eye(design.shape[1])[:k + 1]
    to_reported[-1, k + 1:] = indicators.mean(axis=0)
    inv = np.linalg.pinv(design)
    fit = inv @ y
    influence = (to_reported @ inv) * (y - design @ fit)
    a = firm[:, None] == firm
    b = year[:, None] == year

    def one_way(same_cluster, g, parameters):
        return (influence @ same_cluster @ influence.T) * (g / (g - 1)) * ((n - 1) / (n - parameters))

    # Firm and year each nest their own effects. The intersection nests neither.
    raw = one_way(a, 12, k + 9) + one_way(b, 9, k + 12) - one_way(a & b, n, k + 20)
    assert np.linalg.eigvalsh(raw)[0] < 0
    _, singular, vectors = np.linalg.svd(raw)
    repaired = (raw + vectors.T @ np.diag(singular) @ vectors) / 2

    it = make_interp(panel, StringIO())
    it.exec_line("clus_nway reghdfe y a b c d, absorb(firm year) vce(cluster firm year)")
    np.testing.assert_allclose(it.e["_b"], to_reported @ fit, rtol=0, atol=2e-12)
    np.testing.assert_allclose(it.e["V"], repaired, rtol=0, atol=2e-11)
    assert it.e["df_r"] == 8
