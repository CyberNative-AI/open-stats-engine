"""parmest, level(90 95) norestore after reghdfe, and the insobs read that follows it.

Every value is invented. The expected rule comes from the package source and the deposit figures:
one row per column of e(b), base levels included (a base row has estimate 0, SE 0, missing t and p,
and both limits 0); `eq` dropped for a single equation; dof = e(df_r) on every row; every level's
limits use the t quantile with that dof.
"""
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

FIT = "reghdfe qy_out qy_l0 qy_l1 qy_l3 qy_l4 qy_l5 qx_age i.qx_tier i.qx_mode, absorb(qx_unit qx_wave) cluster(qx_unit) allbaselevels"
PARMS = ["qy_l0", "qy_l1", "qy_l3", "qy_l4", "qy_l5", "qx_age",
         "1b.qx_tier", "2.qx_tier", "3.qx_tier", "0b.qx_mode", "1.qx_mode", "_cons"]
BASE = {"1b.qx_tier", "0b.qx_mode"}
VARS = ["parm", "estimate", "stderr", "dof", "t", "p", "min90", "max90", "min95", "max95"]


def _fitted():
    rng = np.random.default_rng(27222)
    n = 240
    unit = np.repeat(np.arange(40), 6).astype(float)
    wave = np.tile(np.arange(6), 40).astype(float)
    tier = rng.integers(1, 4, n).astype(float)
    mode = rng.integers(0, 2, n).astype(float)
    age = rng.normal(size=n)
    lags = [((wave == j) * (unit % 2)).astype(float) for j in range(6)]
    out = 0.3 * age + 0.2 * lags[4] - 0.1 * (tier == 2) + 0.05 * mode + rng.normal(size=n)
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset(
        [Variable("qy_out", "double", out), Variable("qx_age", "double", age),
         Variable("qx_unit", "double", unit), Variable("qx_wave", "double", wave),
         Variable("qx_tier", "double", tier), Variable("qx_mode", "double", mode)]
        + [Variable(f"qy_l{j}", "double", lags[j]) for j in range(6)])
    interpreter.dispatch(FIT)
    fit = {"b": dict(zip(interpreter.e["_colnames"], np.asarray(interpreter.e["_b"], float))),
           "se": dict(zip(interpreter.e["_colnames"], np.sqrt(np.diag(interpreter.e["V"])))),
           "df_r": interpreter.e["df_r"]}
    output.seek(0)
    output.truncate()
    return interpreter, output, fit


def _column(ds, name):
    return ds.var(name).data


def test_rows_are_e_b_columns_with_base_levels_and_print_nothing():
    interpreter, output, _ = _fitted()
    interpreter.dispatch("parmest, norestore level(90 95)")
    assert output.getvalue() == ""
    ds = interpreter.ds
    assert ds.N == len(PARMS)
    assert ds.names() == VARS
    assert ds.var("parm").isstr
    assert list(_column(ds, "parm")) == PARMS


def test_values_use_t_with_df_r_for_both_levels_and_zero_width_base_rows():
    interpreter, _, fit = _fitted()
    df_r = fit["df_r"]
    assert df_r == 39.0  # 40 clusters: t and normal limits differ by about 3% here, so the rule is visible
    interpreter.dispatch("parmest, norestore level(90 95)")
    ds = interpreter.ds
    rows = {name: i for i, name in enumerate(_column(ds, "parm"))}
    for name in PARMS:
        i = rows[name]
        assert _column(ds, "dof")[i] == df_r
        if name in BASE:
            assert _column(ds, "estimate")[i] == 0 and _column(ds, "stderr")[i] == 0
            assert _column(ds, "t")[i] >= M.SYSMISS and _column(ds, "p")[i] >= M.SYSMISS
            for limit in VARS[6:]:
                assert _column(ds, limit)[i] == 0
            continue
        b, se = fit["b"][name], fit["se"][name]
        assert _column(ds, "estimate")[i] == pytest.approx(b, rel=1e-12, abs=1e-15)
        assert _column(ds, "stderr")[i] == pytest.approx(se, rel=1e-12)
        assert _column(ds, "t")[i] == pytest.approx(b / se, rel=1e-12)
        assert _column(ds, "p")[i] == pytest.approx(2 * stats.t.sf(abs(b / se), df_r), rel=1e-9)
        for level in (90, 95):
            half = stats.t.ppf(1 - (1 - level / 100) / 2, df_r) * se
            assert _column(ds, f"min{level}")[i] == pytest.approx(b - half, rel=1e-9, abs=1e-12)
            assert _column(ds, f"max{level}")[i] == pytest.approx(b + half, rel=1e-9, abs=1e-12)
            normal = stats.norm.ppf(1 - (1 - level / 100) / 2) * se
            assert abs(_column(ds, f"max{level}")[i] - (b + normal)) > 1e-3 * se  # not the normal rule


def test_downstream_reads_count_base_rows_and_insert_blank_rows():
    interpreter, output, _ = _fitted()
    interpreter.dispatch("parmest, norestore level(90 95)")
    for statement in ("keep if _n < 6", "insobs 2, after(3)", 'replace parm = "qy_l2" if parm == "" & _n == 4',
                      "replace estimate = 0 if missing(estimate)", "generate qx_slot = _n - 4"):
        interpreter.dispatch(statement)
    # 12 rows incl. the two base rows: 7 deleted (a parmest that skipped base rows would delete 5)
    assert output.getvalue().splitlines() == [
        "(7 observations deleted)", "(2 observations added)", "(1 real change made)", "(2 real changes made)"]
    ds = interpreter.ds
    assert list(_column(ds, "parm")) == ["qy_l0", "qy_l1", "qy_l3", "qy_l2", "", "qy_l4", "qy_l5"]
    assert list(_column(ds, "estimate")[3:5]) == [0, 0]
    assert all(v >= M.SYSMISS for v in _column(ds, "min95")[3:5])  # inserted rows' limits stay missing
    assert list(_column(ds, "qx_slot")) == [-3, -2, -1, 0, 1, 2, 3]


@pytest.mark.parametrize("statement", [
    "parmest, level(80 99)",                  # no norestore: output dataset goes nowhere we model
    "parmest, level(90 95) norestore label",
    "parmest, level(90 95) norestore eform",
    "parmest, level(95) norestore dof(12)",
    "parmest, norestore saving(qx_parms)",
    "parmest, level(90 95) norestore stars(0.05)",
])
def test_unmodelled_options_are_refused(statement):
    interpreter, _, _ = _fitted()
    with pytest.raises(Unsupported):
        interpreter.dispatch(statement)


def test_no_estimation_results():
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset([Variable("qx_age", "double", np.array([1.0, 2.0]))])
    with pytest.raises((StataError, Unsupported)):
        interpreter.dispatch("parmest, norestore level(90 95)")


def test_omitted_coefficient_is_refused_before_replacing_data():
    interpreter, output, _ = _fitted()
    dataset = interpreter.ds
    interpreter.e["_fullnames"][0] = "o.qy_l0"
    with pytest.raises(Unsupported, match="omitted coefficients"):
        interpreter.dispatch("parmest, norestore level(90 95)")
    assert interpreter.ds is dataset
    assert output.getvalue() == ""


@pytest.mark.parametrize("statement", [
    "insobs 0, after(2)",        # zero count: Stata's response is not witnessed
    "insobs 1, after(0)",        # position outside 1.._N
    "insobs 1, after(999)",
    "insobs 2-1, after(2)",      # expression count
    "insobs 3",                  # append form without after()
])
def test_unwitnessed_insobs_forms_refuse(statement):
    interpreter, _, _ = _fitted()
    before = interpreter.ds.N
    with pytest.raises(Unsupported):
        interpreter.dispatch(statement)
    assert interpreter.ds.N == before
