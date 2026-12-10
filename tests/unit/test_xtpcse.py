"""Prais–Winsten and panel covariance against a dense GLS reference."""
import io
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def panel_fixture(delta=1):
    rng = np.random.default_rng(52)
    periods = ([1, 2, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 6, 7, 8], [1, 2, 3, 4], [5])
    panel = np.repeat(np.arange(1, 6), [len(t) for t in periods])
    time = np.concatenate(periods) * delta
    x = rng.normal(size=len(panel))
    y = 2 + x + rng.normal(scale=1 / panel**0.5, size=len(panel))
    order = rng.permutation(len(y))
    y[4] = SYSMISS
    keep = np.ones(len(y))
    keep[9] = 0
    return {name: values[order].astype(float) for name, values in
            dict(region=panel, period=time, x=x, y=y, keep=keep).items()}


def dataset(data, chars=None):
    return Dataset([Variable(key, "double", value.copy()) for key, value in data.items()], chars=chars)


def dense_gls(data, delta):
    """Use explicit covariance blocks of contiguous runs and dense GLS."""
    keep = (data["keep"] == 1) & (data["y"] < SYSMISS)
    panel, time, regressor, y = (data[k][keep] for k in ("region", "period", "x", "y"))
    levels = np.unique(panel)
    x = np.column_stack([regressor, *(panel == k for k in levels[1:]), np.ones(len(y))])
    e = y - x @ np.linalg.solve(x.T @ x, x.T @ y)
    by_panel = [np.flatnonzero(panel == k) for k in levels]
    pairs = []
    for indices in by_panel:
        lookup = {time[i]: i for i in indices}
        pairs.append([(lookup[time[j] - delta], j) for j in indices if time[j] - delta in lookup])
    slopes = []
    weights = []
    for p in pairs:
        if p:
            before, after = np.array(p).T
            slopes.append(e[before] @ e[after] / (e[before] @ e[before]))
            weights.append(len(p))
    rho = sum(max(-1, min(1, value)) * weight for value, weight in zip(slopes, weights)) / sum(weights)

    omega = np.zeros((len(y), len(y)))
    for indices in by_panel:
        indices = indices[np.argsort(time[indices])]
        for run in np.split(indices, np.flatnonzero(np.diff(time[indices]) != delta) + 1):
            for j, row in enumerate(run):
                for k, col in enumerate(run):
                    omega[row, col] = rho**abs(j - k) / (1 - rho * rho)
    precision = np.linalg.inv(omega)
    bread = np.linalg.inv(x.T @ precision @ x)
    b = bread @ x.T @ precision @ y
    u = y - x @ b
    meat = np.zeros_like(bread)
    for i in by_panel:
        p = precision[np.ix_(i, i)]
        scale = u[i] @ p @ u[i] / len(i)
        meat += scale * x[i].T @ p @ x[i]
    return b, bread @ meat @ bread, rho, keep


@pytest.mark.parametrize("delta", [1, 2])
def test_dense_gls_and_sample(delta):
    data = panel_fixture(delta)
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = dataset(data)
    it.exec_line(f"xtset region period, delta({delta})")
    # Use another sort order to exercise the estimator without changing the panel declaration.
    it.ds.sort(["x"])
    data = {name: it.ds.var(name).data.copy() for name in data}
    b, v, rho, mask = dense_gls(data, delta)
    it.exec_line("eststo: xtpcse y x i.region if keep == 1 in 1/l, hetonly corr(ar1)")
    np.testing.assert_allclose(it.e["_b"], b, rtol=0, atol=2e-12)
    np.testing.assert_allclose(it.e["V"], v, rtol=0, atol=2e-12)
    np.testing.assert_array_equal(it.e["_sample"], mask)
    np.testing.assert_array_equal(it.ds.var("region").data, data["region"])
    assert it.e["rho"] == pytest.approx(rho, abs=2e-12)
    assert it.e["N"] == sum(mask)
    assert it.e["N_g"] == 5
    assert it.e["_colnames"] == ["x", "2.region", "3.region", "4.region", "5.region", "_cons"]
    assert it.e["chi2"] == pytest.approx(b[:-1] @ np.linalg.solve(v[:-1, :-1], b[:-1]))
    assert "Het-corrected" in out.getvalue() and "Number of gaps in sample:" in out.getvalue()
    print(f"dense GLS delta={delta} |rho diff|={abs(it.e['rho']-rho):.3g} "
          f"max |b diff|={np.max(abs(it.e['_b']-b)):.3g} max |V diff|={np.max(abs(it.e['V']-v)):.3g}")


def test_loaded_panel_declaration_and_explicit_precedence(tmp_path):
    data = panel_fixture()
    chars = {"_dta": {"_TSpanel": "region", "_TStvar": "period", "_TSdelta": "+1.0000000000000X+000"}}
    write_dta(dataset(data, chars), str(tmp_path / "panel.dta"))
    it = Interp(out=io.StringIO(), cwd=str(tmp_path))
    it.exec_line("use panel")
    fit = "xtpcse y x i.region if keep == 1, hetonly corr(ar1)"
    it.exec_line(fit)
    assert it.e["rho"] == pytest.approx(dense_gls(data, 1)[2])
    it.exec_line("xtset region")
    with pytest.raises(Unsupported, match="without declared panel and time"):
        it.exec_line(fit)


@pytest.mark.parametrize("option", [
    "", "corr(ar1)", "hetonly corr(psar1)", "hetonly corr(independent)",
    "hetonly corr(ar1) rhotype(regress)", "hetonly corr(ar1) pairwise", "hetonly corr(ar1) casewise",
])
def test_refuses_other_pcse_options(option):
    it = Interp(out=io.StringIO())
    it.ds = dataset(panel_fixture())
    it.exec_line("xtset region period")
    with pytest.raises(Unsupported):
        it.exec_line(f"xtpcse y x, {option}")


def test_no_lags_and_weights_stop_before_estimation():
    it = Interp(out=io.StringIO())
    it.ds = dataset(panel_fixture())
    it.exec_line("xtset region period")
    with pytest.raises(Unsupported, match="without consecutive observations"):
        it.exec_line("xtpcse y x if mod(period,2) == 1, hetonly corr(ar1)")
    with pytest.raises(Unsupported, match="weights"):
        it.exec_line("xtpcse y x [aw=keep], hetonly corr(ar1)")
    assert it.e == {}
