"""Two-way FE clustering checked by explicit dummies and pairwise observation scores."""

from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: F401
from ose.dataset import Dataset, Variable
from ose.errors import Unsupported
from ose.interp import Interp


def synthetic_panel(seed):
    firm = np.repeat(np.arange(12), 9)
    year = np.tile(np.arange(9), 12)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(firm), 4)) * [0.2, 2, 9, 1] + [1, 2, 3, 2]
    y = 2 + x @ [0.3, 0.1, 0.2, -0.2] + rng.standard_normal(len(firm)) * (1 + firm / 4 + year / 9)
    return y, x, firm, year


def dense_pairwise_covariance(y, x, firm, year):
    indicators = np.column_stack((firm[:, None] == np.arange(1, 12), year[:, None] == np.arange(1, 9)))
    design = np.column_stack((x, np.ones(len(y)), indicators))
    to_reported = np.eye(design.shape[1])[:5]
    to_reported[-1, 5:] = indicators.mean(axis=0)
    fit = np.linalg.lstsq(design, y, rcond=None)[0]
    influence = (to_reported @ np.linalg.pinv(design)) * (y - design @ fit)
    share_cluster = (firm[:, None] == firm) | (year[:, None] == year)
    unadjusted = influence @ share_cluster @ influence.T
    n = len(y)
    adjusted = unadjusted * ((n - 1) / (n - 5)) * (9 / 8)
    units = np.r_[x.std(axis=0, ddof=1), 1.0]
    normalized = np.diag(units) @ adjusted @ np.diag(units)
    # P_+(A) = (A + |A|) / 2 for a symmetric matrix. Compute |A| by
    # an SVD to check the signed eigendecomposition used by the engine.
    _, singular, vectors = np.linalg.svd(normalized, hermitian=False)
    repaired = (normalized + vectors.T @ np.diag(singular) @ vectors) / 2
    undo = np.diag(1 / units)
    return to_reported @ fit, undo @ repaired @ undo


def make_interp(panel, output):
    y, x, firm, year = panel
    variables = dict(y=y, a=x[:, 0], b=x[:, 1], c=x[:, 2], d=x[:, 3], firm=firm, year=year)
    it = Interp(out=output)
    it.ds = Dataset([Variable(name, "double", values.astype(float)) for name, values in variables.items()])
    return it


@pytest.mark.parametrize("option", ["cluster(firm year)", "vce(cluster firm year)"])
def test_two_way_with_rank_deficient_slopes(option):
    output = StringIO()
    panel = synthetic_panel(seed=1)
    expected_b, expected_v = dense_pairwise_covariance(*panel)
    it = make_interp(panel, output)
    it.exec_line(f"reghdfe y a b c d, absorb(firm year) {option}")
    np.testing.assert_allclose(it.e["_b"], expected_b, rtol=0, atol=2e-12)
    np.testing.assert_allclose(it.e["V"], expected_v, rtol=0, atol=2e-11)
    assert np.linalg.matrix_rank(it.e["V"][:-1, :-1], hermitian=True) == 3
    assert np.isnan(it.e["F"])
    assert [it.e[key] for key in ("N", "N_clust", "N_clust1", "N_clust2", "df_r")] == [108, 9, 12, 9, 8]
    assert it.e["clustvar"] == "firm year"
    text = output.getvalue()
    assert "F(   4,      8) =          ." in text
    assert "adjustment from Cameron, Gelbach & Miller" in text
    assert "missing F statistic" in text


@pytest.mark.parametrize(("seed", "option", "message"), [
    (0, "cluster(firm year)", "nonmissing joint F"),
    (1, "cluster(firm year a)", "requires one or two cluster variables"),
    (1, "cluster(firm firm)", "requires distinct cluster"),
    (1, "cluster(firm#year year)", "plain cluster"),
    (1, "vce(cluster firm year) cluster(firm)", "requires either"),
])
def test_unwitnessed_two_way_paths_refuse(seed, option, message):
    output = StringIO()
    it = make_interp(synthetic_panel(seed), output)
    with pytest.raises(Unsupported, match=message):
        it.exec_line(f"reghdfe y a b c d, absorb(firm year) {option}")
    assert "HDFE Linear regression" not in output.getvalue()


def test_positive_semidefinite_fit_refuses():
    output = StringIO()
    it = make_interp(synthetic_panel(seed=1), output)
    with pytest.raises(Unsupported, match="without the non-positive-semidefinite adjustment"):
        it.exec_line("reghdfe y a, absorb(firm year) cluster(firm a)")
    assert "HDFE Linear regression" not in output.getvalue()
