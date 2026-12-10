"""e(sample): 1 on the rows the last estimation used. The 5T2U2K logs show `gen x = 1 if e(sample)` after an
estimator, and the engine used to return system-missing for any e(name) it did not hold, which `if` reads as true,
so every row was marked silently. Now the mask is recorded by regress and reghdfe, and anything else is Unsupported."""
import io
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

from test_reghdfe import panel  # noqa: E402


def mk():
    rng = np.random.default_rng(3)
    x = rng.normal(size=40)
    z = rng.normal(size=40)
    y = 1.0 + x + rng.normal(size=40)
    z[[4, 9]] = M.SYSMISS
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(n, "double", v) for n, v in (("y", y), ("x", x), ("z", z))])
    return it, out


def col(it, name):
    return it.ds.find(name).data


def test_regress_sample_skips_rows_with_missing_and_if():
    it, _ = mk()
    it.dispatch("quietly regress y x z if x > -1")
    it.dispatch("gen s = e(sample)")
    want = (col(it, "x") > -1) & (col(it, "z") < M.SYSMISS / 2)
    assert list(col(it, "s")) == [1.0 if w else 0.0 for w in want]
    assert it.e["N"] == want.sum()


def test_if_e_sample_generates_missing_for_the_rest():
    it, out = mk()
    it.dispatch("quietly regress y x z")
    it.dispatch("gen s1 = 1 if e(sample)")
    assert out.getvalue().splitlines()[-1] == "(2 missing values generated)"
    assert np.isclose(np.sum(col(it, "s1") == 1.0), 38)


def test_reghdfe_sample_excludes_dropped_singletons():
    d = panel()
    vs = [Variable(k, "double", d[k].astype(float)) for k in ("y", "x1", "g", "firm", "year", "ind_year")]
    it = Interp(out=io.StringIO())
    it.ds = Dataset(vs)
    it.dispatch("quietly reghdfe y x1 if x1 > 0, absorb(firm ind_year) cluster(firm)")
    it.dispatch("gen s = e(sample)")
    assert col(it, "s").sum() == it.e["N"] and col(it, "s").sum() < len(col(it, "s"))


@pytest.mark.parametrize("change", ["sort x", "drop if x > 1", "keep if x < 1"])
def test_rows_moved_after_estimation_is_unsupported(change):
    it, _ = mk()
    it.dispatch("quietly regress y x")
    it.dispatch(change)
    with pytest.raises(Unsupported):
        it.dispatch("gen s = e(sample)")


def test_new_dataset_after_estimation_is_unsupported():
    it, _ = mk()
    it.dispatch("quietly regress y x")
    it.ds = mk()[0].ds
    with pytest.raises(Unsupported):
        it.dispatch("gen s = e(sample)")


def test_no_estimation_or_unrecording_estimator_is_unsupported():
    it, _ = mk()
    with pytest.raises(Unsupported):
        it.dispatch("gen s = e(sample)")
    it.e = {"cmd": "other", "N": 40.0}
    with pytest.raises(Unsupported):
        it.dispatch("gen s = e(sample)")


def test_scalar_results_unchanged():
    it, _ = mk()
    it.dispatch("quietly regress y x")
    it.dispatch("scalar n = e(N)")
    assert it.scalars["n"] == 40.0


def test_logit_sample_skips_rows_with_missing_and_if():
    it, _ = mk()
    it.dispatch("gen b = y > 1")
    it.dispatch("quietly logit b x z if x > -1.5")
    it.dispatch("gen s = e(sample)")
    want = (col(it, "x") > -1.5) & (col(it, "z") < M.SYSMISS / 2)
    assert 0 < want.sum() < 40
    assert list(col(it, "s")) == [1.0 if w else 0.0 for w in want]
    assert it.e["N"] == want.sum()


def test_sample_after_sort_is_unsupported():
    it, _ = mk()
    it.dispatch("quietly regress y x")
    it.dispatch("sort x")
    with pytest.raises(Unsupported):
        it.dispatch("gen s = e(sample)")
