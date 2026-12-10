import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.reghdfe import AnalyticAbsorber  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def generated_panel():
    unit = np.repeat(np.arange(9), 6)
    period = np.tile(np.arange(6), 9)
    sector = period + 6 * (unit % 3)
    late = period >= 3
    rng = np.random.default_rng(658)
    x = rng.normal(size=len(unit))
    w = rng.uniform(.3, 2.8, len(unit))
    y = 2 + x * (.4 + .6 * late) + .4 * unit + .5 * period + rng.normal(size=len(unit))
    return dict(unit=unit, period=period, sector=sector, late=late, x=x, y=y, w=w)


def dense_reference(data):
    """Direct WLS on centered FE dummies with a cluster-score sandwich."""
    w, x, y = (data[key] for key in ("w", "x", "y"))
    columns = [x, x * data["late"], np.ones(len(x))]
    for name in ("unit", "period", "sector"):
        dummy = data[name][:, None] == np.unique(data[name])
        columns.extend((dummy - np.average(dummy, axis=0, weights=w)).T)
    design = np.column_stack(columns)
    root = np.sqrt(w)
    matrix = design * root[:, None]
    inverse = np.linalg.pinv(matrix, rcond=1e-12)
    beta = inverse @ (y * root)
    residual = (y - design @ beta) * root
    groups = np.unique(data["unit"])
    scores = np.column_stack([
        inverse[:3, data["unit"] == g] @ residual[data["unit"] == g] for g in groups
    ])
    # Unit is nested, so it costs zero DoF. Period is a coarsening of
    # sector-period, which supplies 18 levels including the intercept.
    k = 2 + len(np.unique(data["sector"]))
    q = (len(x) - 1) / (len(x) - k) * len(groups) / (len(groups) - 1)
    return beta[:3], scores @ scores.T * q


def interpreter(data):
    out = io.StringIO()
    interp = Interp(out=out)
    interp.ds = Dataset([Variable(name, "double", np.asarray(values, dtype=float)) for name, values in data.items()])
    return interp, out


SPEC = "reghdfe y c.x##i.late [aw=w], absorb(unit period sector) cluster(unit)"


def test_weighted_cluster_matches_explicit_dummy_wls():
    data = generated_panel()
    expected_b, expected_v = dense_reference(data)
    interp, out = interpreter(data)
    interp.exec_line(SPEC)
    e = interp.e
    assert e["df_a"] == 17
    assert e["df_r"] == 8
    assert e["N"] == len(data["y"])
    index = [0, 2, 3]
    np.testing.assert_allclose(e["_b"][index], expected_b, atol=2e-12, rtol=0)
    np.testing.assert_allclose(e["V"][np.ix_(index, index)], expected_v, atol=2e-12, rtol=0)
    assert e["_b"][1] == 0
    assert np.all(e["V"][1] == 0)
    assert "note: 1bn.late" in out.getvalue()
    print("max coefficient gap", np.max(abs(e["_b"][index] - expected_b)))
    print("max SE gap", np.max(abs(np.sqrt(e["V"].diagonal()[index]) - np.sqrt(expected_v.diagonal()))))


def test_weights_are_scaled_after_filtering_and_recursive_singleton_drop():
    data = generated_panel()
    base, _ = interpreter(data)
    base.exec_line(SPEC)
    new_rows = dict(unit=[9, 9, 10, 11], period=[0, 6, 0, 0], sector=[0, 0, 0, 0],
                    late=[0, 1, 0, 0], x=[1, 2, 3, 4], y=[1, 4, 9, 16], w=[2, 1, 0, SYSMISS])
    extended = {name: np.r_[values, new_rows[name]] for name, values in data.items()}
    extended["w"][:-2] *= 7.5
    interp, out = interpreter(extended)
    interp.exec_line(SPEC)
    assert interp.e["N"] == base.e["N"]
    assert "dropped 2 singleton observations" in out.getvalue()
    assert not interp.e["_sample"][-4:].any()
    for key in ("_b", "V", "r2", "r2_a", "r2_within", "rmse"):
        np.testing.assert_allclose(interp.e[key], base.e[key], atol=2e-12)
    assert interp.e["rss"] == pytest.approx(base.e["rss"])


def test_integer_analytic_weight_matches_row_duplication_slope():
    g = np.repeat([0, 1], 4)
    x = np.array([0., 1., 2., 3., 0., 1., 3., 4.])
    y = np.array([1., 2., 2., 5., 0., 3., 3., 7.])
    repeat = np.array([1, 1, 2, 1, 3, 1, 1, 1])
    w = repeat / repeat.mean()
    root = np.sqrt(w)
    projected, _ = AnalyticAbsorber([g], w, root).partial(np.column_stack([x, y]) * root[:, None])
    slope = projected[:, 0] @ projected[:, 1] / (projected[:, 0] @ projected[:, 0])
    repeated = np.column_stack([x, g == 0, g == 1]).repeat(repeat, axis=0)
    expected = np.linalg.lstsq(repeated, y.repeat(repeat), rcond=None)[0][0]
    assert slope == pytest.approx(expected, abs=1e-12)
    assert slope == pytest.approx(61 / 44)
    assert slope != pytest.approx(4 / 3)


@pytest.mark.parametrize("spec", [
    SPEC.replace("aw=", "fw="), SPEC.replace("aw=", "pw="), SPEC.replace("aw=", "iw="),
    SPEC.replace("unit period sector", "unit period"), SPEC.replace("unit period sector", "unit unit sector"),
    SPEC.replace("cluster(unit)", "vce(cluster unit)"),
    SPEC.replace("cluster(unit)", "cluster(period)"),
    SPEC.replace("cluster(unit)", "cluster(unit period)"),
    SPEC + " allbaselevels", SPEC.replace("[aw=w]", "[aw=w+1]"),
])
def test_refuses_unwitnessed_weight_forms(spec):
    interp, _ = interpreter(generated_panel())
    with pytest.raises(Unsupported, match="reghdfe"):
        interp.exec_line(spec)
    assert not interp.e
