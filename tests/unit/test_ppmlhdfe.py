"""Exercise the PPML estimator, its sample, and the saved predictive grid."""
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.ppmlhdfe import _two_way_covariance  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def dispatch_fixture(tmp_path, *, separated=False):
    rng = np.random.default_rng(713)
    a, b, t = np.indices((6, 7, 6)).reshape(3, -1)
    panel = 7 * a + b
    x = rng.normal(0, 0.4, len(a))
    z = rng.normal(0, 3, len(a))
    eta = 0.4 + 0.3 * np.roll(x, 1) - 0.12 * np.roll(z, 1) + (a - b) / 10
    y = rng.poisson(np.exp(eta)).astype(float)
    y[a == 5] = 0
    # This last row has a unique absorbed group, and the rest of its old
    # group remains present in both the full and the positive sample.
    a[-1], y[-1] = 6, 3
    if separated:
        x[:-1] = np.where(y[1:] > 0, 0, 1)
    allowed = np.ones(len(a))
    allowed[12] = 0
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.ds = Dataset([Variable(name, "double", data.astype(float))
                     for name, data in zip(("a", "b", "t", "panel", "x", "z", "y", "allowed"),
                                           (a, b, t, panel, x, z, y, allowed))])
    it.dispatch("tsset panel t")
    it.transcript.seek(0)
    it.transcript.truncate()
    return it, (a, b, t, x, z, y, allowed)


FIT = "qui ppmlhdfe y l.(x z) if allowed, abs(a b) cl(a b) d(fe)"
MARGINS = "margins if e(sample), at(l.x=(0(1)16)) saving(grid, replace)"


def test_ppmlhdfe_margins_and_graph(tmp_path):
    it, (a, _, t, _, _, _, allowed) = dispatch_fixture(tmp_path)
    it.dispatch(FIT)
    assert it.transcript.getvalue() == ""
    expected = (a < 5) & (t > 0) & (allowed > 0)
    np.testing.assert_array_equal(it.e["_sample"], expected)
    assert it.e["N"] == expected.sum()
    assert it.e["_colnames"] == ["L.x", "L.z", "_cons"]
    d = it.ds.var("fe").data
    assert (d[~expected] == SYSMISS).all()

    it.dispatch(MARGINS)
    assert "Predictive margins" in it.transcript.getvalue()
    assert "(note: file grid.dta not found)" in it.transcript.getvalue()
    assert it.r["table"].shape == (9, 17)
    grid = json.loads((tmp_path / "grid.dta").read_text().split("\n", 1)[1])
    np.testing.assert_array_equal(grid["at"], np.arange(17))
    np.testing.assert_allclose(grid["margin"], it.r["b"][0])
    it.dispatch('marginsplot, title("Trade & finance") saving(grid, replace)')
    assert "Variables that uniquely identify margins: L.x" in it.transcript.getvalue()
    svg = (tmp_path / "grid.gph").read_text()
    assert "<svg" in svg and "Trade &amp; finance" in svg

    with pytest.raises(Unsupported, match="saved margins grid"):
        it.dispatch("use grid, clear")

    before = it.e
    with pytest.raises(StataError, match="already defined"):
        it.dispatch(FIT)
    assert it.e is before
    it.dispatch("drop fe")
    with pytest.raises(Unsupported, match="the stored d"):
        it.dispatch(MARGINS)


def test_ppmlhdfe_refuses_unidentified_and_unwitnessed_forms(tmp_path):
    it, _ = dispatch_fixture(tmp_path, separated=True)
    with pytest.raises(Unsupported, match="overlap"):
        it.dispatch(FIT)
    assert not it.ds.has("fe")
    assert not it.e
    for command in (FIT.removeprefix("qui "), FIT.replace("cl(a b)", "cl(a)"),
                    FIT.replace("abs(a b)", "abs(a b t)"), FIT.replace("if allowed", "[pw=allowed]")):
        with pytest.raises(Unsupported):
            it.dispatch(command)


def explicit_dummy_reference(a, b, x, y):
    """An independent dense GLM and cluster sandwich on an invented design."""
    sm = pytest.importorskip("statsmodels.api")
    n = len(y)
    dummies = np.column_stack([np.ones(n), np.eye(5)[a, 1:], np.eye(7)[b, 1:]])
    model = sm.GLM(y, np.column_stack([x, dummies]), family=sm.families.Poisson())
    fit = model.fit(tol=1e-13)
    mu = fit.fittedvalues
    effects = dummies @ fit.params[2:]
    average = np.average(effects, weights=mu)
    root = np.sqrt(mu)
    projected = dummies @ np.linalg.lstsq(root[:, None] * dummies, root[:, None] * x, rcond=None)[0]
    design = np.column_stack([x - projected + np.average(x, axis=0, weights=mu), np.ones(n)])
    scores = design * (y - mu)[:, None]
    influence = np.linalg.solve(design.T @ (mu[:, None] * design), scores.T).T
    pieces = []
    for keys in (a, b, 7 * a + b):
        totals = np.array([influence[keys == key].sum(axis=0) for key in np.unique(keys)])
        pieces.append(totals.T @ totals)
    raw = (pieces[0] + pieces[1] - pieces[2]) * (5 / 4)
    scale = np.r_[np.std(x, ddof=1, axis=0), 1]
    spectrum, directions = np.linalg.eigh(raw * np.outer(scale, scale))
    covariance = (directions @ np.diag(np.maximum(spectrum, 0)) @ directions.T) / np.outer(scale, scale)
    return np.r_[fit.params[:2], average], covariance, effects - average, raw, x - projected, mu


def test_ppmlhdfe_explicit_dummy_oracle(tmp_path):
    it, (a, b, _, x, z, y, _) = dispatch_fixture(tmp_path)
    it.dispatch(FIT)
    rows = np.flatnonzero(it.e["_sample"])
    x = np.column_stack([x[rows - 1], z[rows - 1]])
    coef, covariance, d, raw, partial, mu = explicit_dummy_reference(a[rows], b[rows], x, y[rows])
    actual = [it.e["_b"], it.e["V"], it.ds.var("fe").data[rows]]
    errors = [max(abs(left - right).ravel()) for left, right in zip(actual, (coef, covariance, d))]
    print(f"maximum absolute differences b={errors[0]:.3g}, V={errors[1]:.3g}, d={errors[2]:.3g}")
    assert max(errors) <= 1e-8

    it.dispatch(MARGINS)
    # Use an independent central difference instead of the analytic gradient.
    counterfactual = np.array([np.column_stack([np.full(len(rows), value), x[:, 1], np.ones(len(rows))])
                               for value in range(17)])
    def predict(coefs):
        return np.exp(counterfactual @ coefs + d).mean(axis=1)

    step = 5e-5
    gradient = np.column_stack([
        (predict(coef - 2 * shift) - 8 * predict(coef - shift)
         + 8 * predict(coef + shift) - predict(coef + 2 * shift)) / (12 * step)
        for shift in np.eye(3) * step])
    np.testing.assert_allclose(it.r["b"][0], predict(coef), atol=1e-8, rtol=0)
    np.testing.assert_allclose(it.r["V"], gradient @ covariance @ gradient.T, atol=1e-8, rtol=1e-8)

    roots, vectors = np.linalg.eigh(raw)
    assert roots[0] < 0  # Fixture exercises the projection in both bases.
    alternative = (vectors * roots.clip(min=0)) @ vectors.T
    standardized = _two_way_covariance(x, partial, mu, y[rows] - mu, [a[rows], b[rows]])
    actual_se = np.sqrt(np.diag(gradient @ standardized @ gradient.T))
    raw_se = np.sqrt(np.diag(gradient @ alternative @ gradient.T))
    assert (np.round(actual_se, 7) != np.round(raw_se, 7)).all()


def test_two_effect_separation_checks_graph_direction():
    from ose.commands.ppmlhdfe import _verify_overlap

    # Both effects have positive outcomes at both levels. The two positive
    # components are joined by a zero cell in only one direction.
    a = np.array([0, 0, 1, 1, 0, 1])
    b = np.array([0, 0, 1, 1, 1, 0])
    y = np.array([1, 2, 1, 2, 0, 0])
    x = np.arange(6, dtype=float).reshape(-1, 1)
    with pytest.raises(Unsupported, match="separation across absorbed groups"):
        _verify_overlap(x[:-1], y[:-1], [a[:-1], b[:-1]])
    _verify_overlap(x, y, [a, b])


def test_grouped_lag_regression_preserves_its_sample_and_references(tmp_path):
    it, (a, b, t, x, _, y, _) = dispatch_fixture(tmp_path)
    allowed = (a < 5) & ((a < 2) == (b < 3))
    it.ds.add(Variable("in_model", "double", allowed.astype(float)))
    it.ds.add(Variable("flag", "double", (x > 0).astype(float)))
    it.dispatch("qui regress y x if in_model, robust")
    it.dispatch("reg y l.(c.x i.flag) i.a i.b if e(sample), cl(panel)")
    fit = it.e
    sample = allowed & (t > 0)
    np.testing.assert_array_equal(fit["_sample"], sample)
    omitted, = [column for column in fit["_cols"] if column.omitted]
    assert omitted.name == "6.b"
    assert "note: 6.b omitted because of collinearity" in it.transcript.getvalue()
    assert "L.flag |" in it.transcript.getvalue()

    rows = np.flatnonzero(sample)
    design = np.column_stack([x[rows - 1], x[rows - 1] > 0, np.eye(5)[a[rows], 1:],
                              np.eye(7)[b[rows], 1:6], np.ones(len(rows))])
    coef = np.linalg.lstsq(design, y[rows], rcond=None)[0]
    active = [j for j, column in enumerate(fit["_cols"]) if not column.omitted] + [len(coef)]
    np.testing.assert_allclose(fit["_b"][active], coef, atol=1e-10, rtol=0)
    it.dispatch(MARGINS)
    center = design.mean(axis=0)
    expected = center @ coef + (np.arange(17) - center[0]) * coef[0]
    np.testing.assert_allclose(it.r["b"][0], expected, atol=1e-10, rtol=0)


def test_ppmlhdfe_refuses_when_only_zero_outcomes_identify_a_slope():
    from ose.commands.ppmlhdfe import _verify_overlap

    # The zero rows pull the slope in opposite directions, but the positive
    # outcomes alone leave it unidentified. This form falls outside the certificate.
    a = np.array([0, 0, 1, 1, 0, 0])
    b = np.array([0, 1, 0, 1, 0, 0])
    y = np.array([1, 2, 1, 2, 0, 0])
    x = np.array([0., 0., 0., 0., -1., 1.])[:, None]
    with pytest.raises(Unsupported, match="positive outcomes leave slopes unidentified"):
        _verify_overlap(x, y, [a, b])


@pytest.mark.parametrize("name", ["ll", "N_clust", "r2_p", "df_r"])
def test_ppmlhdfe_unstored_results_refuse_on_read(tmp_path, name):
    # The fit stores b, V, N and d only. A do-file reading another stored
    # result must stop, not print a missing value the package would not.
    it, _ = dispatch_fixture(tmp_path)
    it.dispatch(FIT)
    with pytest.raises(Unsupported, match="not pinned"):
        it.dispatch(f"display e({name})")
    assert it.result_value("e", "N") == it.e["N"]


def test_ppmlhdfe_unconverged_fit_refuses(tmp_path, monkeypatch):
    # Our stopping rule is stricter than the package's, so failing it is an
    # engine limit, never the package's convergence error.
    from ose.commands import ppmlhdfe

    it, _ = dispatch_fixture(tmp_path)
    monkeypatch.setattr(ppmlhdfe, "range", lambda _n: range(1), raising=False)
    with pytest.raises(Unsupported, match="not converged"):
        it.dispatch(FIT)
