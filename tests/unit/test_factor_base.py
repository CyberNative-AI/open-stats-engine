"""Factor base level (`i.v` without `ib#.`): the lowest level in the sample is the base; one level is refused.

A sample with two or more levels takes its lowest level as the base, also when the data holds a lower one that the
sample lacks (R7RYIV witnesses this for regress). A sample with a single level of the factor is refused in `fvars`,
for every estimator, naming the variable. One test per estimator family: regress, reghdfe, logit (and margins
after logit, which rebuilds the design through the same code).
"""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import fvars as FV  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

REFUSAL = r"factor variable g holding one level"


def write(tmp_path, cols=None, n=360, seed=3):
    if cols is None:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        g = np.tile([1.0, 2.0, 3.0], n // 3)                  # levels 1..3, balanced
        unit = np.repeat(np.arange(n // 6), 6).astype(float)  # 60 units of six rows
        t = (rng.random(n) > 0.5).astype(float)
        y = 0.4 * x + 0.3 * (g == 3) - 0.2 * t + rng.normal(size=n)
        d = rng.random(n) < 1 / (1 + np.exp(-(0.5 * x + 0.4 * (g == 2) - 0.3 * t)))
        yr = np.tile(np.arange(6.0), n // 6)
        w = np.random.default_rng(seed + 1).normal(size=n // 6)[unit.astype(int)]  # constant within a unit
        cols = dict(y=y, d=d.astype(float), x=x, g=g, t=t, unit=unit, yr=yr, w=w)
    write_dta(Dataset([Variable(k, "double", v) for k, v in cols.items()]), str(tmp_path / "d.dta"))
    return cols


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


# one command per estimator family; {c} is the sample condition
FAMILIES = {
    "regress": "regress y x i.g if {c}",
    "regress-cluster": "regress y x i.g if {c}, vce(cluster unit)",
    "reghdfe": "reghdfe y x i.g if {c}, absorb(unit yr) cluster(unit)",
    "logit": "logit d x i.g if {c}",
    "logit-robust": "logit d x i.g if {c}, robust",
}


@pytest.mark.parametrize("family", [f for f in sorted(FAMILIES) if not f.startswith("logit")])
@pytest.mark.parametrize("cond", ["g == 1", "g == 2", "g == 3"])
def test_sample_with_one_level_is_refused(tmp_path, family, cond):
    # whichever level it is, the data's lowest or not: Stata omits the sole level with a note
    write(tmp_path)
    with pytest.raises(Unsupported, match=REFUSAL):
        run("use d, clear\n" + FAMILIES[family].format(c=cond) + "\n", tmp_path)


@pytest.mark.parametrize("family", ["logit", "logit-robust"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_logit_omits_the_sole_level_with_a_note(tmp_path, family, level):
    # logit builds the omitted-level layout (EX9SDT): the level is named in a note and shown as (omitted)
    write(tmp_path)
    it, out = run("use d, clear\n" + FAMILIES[family].format(c=f"g == {level}") + "\n", tmp_path)
    lines = out.splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("note:"))
    assert lines[first - 1] == "" and lines[first] == f"note: {level}.g omitted because of collinearity"
    assert lines[first + 1].startswith("Iteration 0:")
    assert any(x.strip() == f"{level}.g |          0  (omitted)" for x in lines)
    assert it.e["k"] == 2 and it.e["N"] == 120


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_sample_with_two_levels_fits_with_the_lowest_level_as_base(tmp_path, family):
    write(tmp_path)
    _, out = run("use d, clear\n" + FAMILIES[family].format(c="g < 3") + "\n", tmp_path)
    assert "2.g |" in out and "1.g |" not in out and "3.g |" not in out


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_sample_without_the_data_lowest_level_takes_the_samples_lowest_as_base(tmp_path, family):
    # g > 1: the data's lowest level (1) is absent. Level 2 is the base, so only 3.g has a row, and the output
    # equals the fit that names the base (`ib2.g`), so the base is the sample's lowest by the printed columns.
    write(tmp_path)
    _, out = run("use d, clear\n" + FAMILIES[family].format(c="g > 1") + "\n", tmp_path)
    assert "3.g |" in out and "2.g |" not in out and "1.g |" not in out
    named = FAMILIES[family].replace("i.g", "ib2.g").format(c="g > 1")
    _, same = run("use d, clear\n" + named + "\n", tmp_path)
    def body(text):                       # the echoed command line differs by construction
        return [ln for ln in text.splitlines() if not ln.startswith(". ")]

    assert body(out) == body(same)


@pytest.mark.parametrize("family", ["regress", "reghdfe", "logit"])
def test_explicit_base_is_not_touched(tmp_path, family):
    write(tmp_path)
    cmd = FAMILIES[family].replace("i.g", "ib2.g").format(c="g > 1")
    _, out = run("use d, clear\n" + cmd + "\n", tmp_path)
    assert "3.g |" in out


def test_explicit_base_outside_the_sample_still_refused(tmp_path):
    write(tmp_path)
    with pytest.raises(Unsupported, match="base level"):
        run("use d, clear\nregress y x ib1.g if g > 1\n", tmp_path)


def test_rows_with_the_factor_missing_do_not_make_a_second_level(tmp_path):
    cols = write(tmp_path)
    g = cols["g"].copy()
    g[:6] = np.nan
    cols["g"] = g
    write(tmp_path, cols)
    with pytest.raises(Unsupported, match=REFUSAL):
        run("use d, clear\nregress y x i.g if g == 2 | missing(g)\n", tmp_path)


def test_lone_slope_has_no_base_to_pin(tmp_path):
    # `i.g#c.w` (reghdfe lone slope; w constant within an absorbed unit) shows every sampled level and reads
    # no base, so a sample with one level is not refused
    write(tmp_path)
    _, out = run("use d, clear\nreghdfe y t i.g#c.w if g > 1, absorb(unit yr) cluster(unit)\n", tmp_path)
    assert "2.g#c.w" in out or "3.g#c.w" in out


def test_margins_after_logit_with_every_level_present(tmp_path):
    write(tmp_path)
    _, out = run("use d, clear\nlogit d x t i.g\nmargins, post dydx(x)\n", tmp_path)
    assert "dy/dx" in out


def test_fvars_refuses_one_level_in_design_and_full_names(tmp_path):
    cols = write(tmp_path)
    ds = Dataset([Variable(k, "double", v) for k, v in cols.items()])
    terms = FV.parse(ds, "x i.g")
    one = np.nonzero(cols["g"] == 2)[0]
    with pytest.raises(Unsupported, match=REFUSAL):
        FV.design(ds, terms, one)
    with pytest.raises(Unsupported, match=REFUSAL):
        FV.full_names(ds, terms, one)
    full = np.arange(len(cols["g"]))
    assert [c.name for c in FV.design(ds, terms, full)] == ["x", "2.g", "3.g"]
    two = np.nonzero(cols["g"] > 1)[0]
    assert [c.name for c in FV.design(ds, terms, two)] == ["x", "3.g"]
