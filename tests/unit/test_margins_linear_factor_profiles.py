"""Exercise the stored linear fit and its binary contrasts at factor levels."""

import io
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import norm, t

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import read_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def fit():
    rng = np.random.default_rng(71)
    row = np.tile(np.arange(6), 12)
    switch = np.where(row < 3, 2, 5)
    zone = np.tile([3, 6, 9], 24)
    site = np.repeat(np.arange(12), 6)
    yield_weight = np.array([8, 11, 6, 4, 9, 8])[row] + rng.normal(size=len(site))
    out = io.StringIO()
    it = Interp(out=out)
    # Zone 12 exists in memory but is outside the estimation sample.
    it.ds = Dataset([Variable(name, "double", np.append(data, excluded).astype(float))
                     for name, data, excluded in zip(("switch", "zone", "site", "yield_weight"),
                                                     (switch, zone, site, yield_weight), (2, 12, 12, 20))])
    it.dispatch("regress yield_weight ib5.switch##ib6.zone if site < 12, cluster(site)")
    out.seek(0)
    out.truncate()
    return it, out, yield_weight.reshape(12, 6)


def test_discrete_change_and_joint_cluster_covariance(fit):
    it, out, cell_values = fit
    stored = it.e
    it.dispatch("margins, dydx(switch) at(zone=(9 3 6))")

    # Each cluster contributes one observation per cell. Its paired differences give an
    # independent cluster sandwich for the cell-mean contrasts in this saturated design.
    differences = (cell_values[:, :3] - cell_values[:, 3:])[:, [2, 0, 1]]
    expected = differences.mean(axis=0)
    clusters, cells = cell_values.shape
    n = cell_values.size
    covariance = np.cov(differences, rowvar=False) / clusters * (n - 1) / (n - cells)
    se = np.sqrt(covariance.diagonal())
    df = clusters - 1
    critical = t.ppf(.975, df)
    table = it.r["table"]
    np.testing.assert_allclose(it.r["b"][0], expected)
    np.testing.assert_allclose(it.r["V"], covariance)
    np.testing.assert_allclose(table[:6], [expected, se, expected / se, 2 * t.sf(abs(expected / se), df),
                                           expected - critical * se, expected + critical * se])
    np.testing.assert_allclose(table[6:8], np.broadcast_to([[df], [critical]], (2, 3)))
    assert not np.allclose(table[0], expected / (2 - 5))
    assert not np.allclose(table[4], expected - norm.ppf(.975) * se)
    assert it.e is stored
    name, at = it.r["_margins_at"]
    assert name == "zone"
    np.testing.assert_array_equal(at, [9, 3, 6])
    assert "5.switch     |  (base outcome)" in out.getvalue()
    assert "1._at: zone = 9" in out.getvalue()


def test_over_uses_fitted_groups_and_paired_covariance(fit):
    it, out, cell_values = fit
    stored = it.e
    it.dispatch("margins, dydx(switch) over(zone)")

    # Differences between the two arm means within each group, before any coefficient coding.
    differences = cell_values[:, :3] - cell_values[:, 3:]
    effects = differences.mean(axis=0)
    clusters, cells = cell_values.shape
    n = cell_values.size
    covariance = np.cov(differences, rowvar=False) / clusters * (n - 1) / (n - cells)
    se = np.sqrt(covariance.diagonal())
    critical = t.ppf(.975, clusters - 1)
    np.testing.assert_allclose(it.r["b"][0], effects)
    np.testing.assert_allclose(it.r["V"], covariance)
    np.testing.assert_allclose(it.r["table"][[0, 1, 4, 5]], [effects, se, effects - critical * se,
                                                              effects + critical * se])
    assert not np.allclose(covariance, np.diag(np.diag(covariance)))
    assert it.e is stored
    factor, groups = it.r["_margins_over"]
    assert factor == "zone"
    np.testing.assert_array_equal(groups, [3, 6, 9])
    transcript = out.getvalue()
    assert "Number of obs = 72" in transcript
    assert "Over:       zone" in transcript
    assert [line.split("|")[0].strip() for line in transcript.splitlines()
            if "|" in line and line.split("|")[0].strip().isdigit()] == ["3", "6", "9"]


def test_save_predictions_binds_named_columns_and_preserves_fit(fit, tmp_path):
    it, out, cell_values = fit
    it.cwd = str(tmp_path)
    original_data, original_fit = it.ds, it.e
    grid = "margins, at(zone=(9 3 6) switch=(5 2))"
    it.dispatch(grid)
    table = it.r["table"].copy()
    plain = out.getvalue()

    output = tmp_path / "saved grid.dta"
    output.write_bytes(b"old output")
    for command in (
        grid + ' saving("saved grid", append)',
        'margins, at(zone=(9 9) switch=(5 2)) saving("saved grid", replace)',
    ):
        with pytest.raises(Unsupported, match=r"margins saving\(\)|saving\(\) accepts"):
            it.dispatch(command)
        assert output.read_bytes() == b"old output"

    out.seek(0)
    out.truncate()
    it.dispatch(grid + ' saving("saved grid", replace)')
    # saving() adds no line to the table it prints.
    assert out.getvalue() == plain
    assert it.ds is original_data and it.e is original_fit
    np.testing.assert_array_equal(it.r["table"], table)
    assert output.read_bytes().startswith(b"<stata_dta>")
    saved = read_dta(output)
    assert saved.label == "Created by command margins; also see char list"
    found = dict(zip(zip(saved.var("_at1").data, saved.var("_at2").data, strict=True),
                     saved.var("_margin").data, strict=True))
    expected = dict(zip(((arm, zone) for arm in (2, 5) for zone in (3, 6, 9)),
                        cell_values.mean(axis=0), strict=True))
    assert found == pytest.approx(expected)
    for name, row in zip(("_margin", "_ci_lb", "_ci_ub"), (0, 4, 5), strict=True):
        np.testing.assert_array_equal(saved.var(name).data, table[row])


@pytest.mark.parametrize(("command", "message"), [
    ("margins, dydx(zone) at(switch=(2 5))", "one binary factor"),
    ("margins, dydx(switch) at(switch=(2 5))", "one fixed interacting factor"),
    ("margins, dydx(switch) at(zone=(3 8))", "distinct levels in the estimation sample"),
    ("margins, dydx(switch) at(zone=(3 3))", "distinct levels in the estimation sample"),
    ("margins, dydx(switch) at(zone=(3 6)) post", "additional options"),
    ("margins, dydx(switch) over(zone site)", "one variable name"),
    ("margins, dydx(switch) over(site)", "one grouping interacting factor"),
    ("margins, dydx(switch) over(zone) post", "additional options"),
])
def test_refuses_unsupported_requests(fit, command, message):
    it, out, _ = fit
    with pytest.raises(Unsupported, match=message):
        it.dispatch(command)
    assert not out.getvalue()


def test_refuses_changed_fit_sample(fit):
    it, out, _ = fit
    it.ds.var("zone").data[0] = 9
    with pytest.raises(Unsupported, match="regressors changed since the fit"):
        it.dispatch("margins, dydx(switch) at(zone=(9 6))")
    assert not out.getvalue()


def test_refuses_missing_reference_degrees_of_freedom(fit):
    it, out, _ = fit
    del it.e["df_r"]
    with pytest.raises(Unsupported, match="degrees of freedom"):
        it.dispatch("margins, dydx(switch) at(zone=(9 6))")
    assert not out.getvalue()
