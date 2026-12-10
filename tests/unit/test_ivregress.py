"""Acceptance against the independent rational fixture for robust 2SLS."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.commands import estat_iv  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "ivregress"
SPEC = "y control i.year i.region (d1 d2 = z1 z2 z3 z4) if keep == 1"


def interpreter(data):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", np.array(col, dtype=float)) for name, col in data.items()])
    return it, out


@pytest.fixture
def data():
    source = np.genfromtxt(FIXTURE / "fixture.csv", delimiter=",", names=True)
    return {name: source[name].copy() for name in source.dtype.names}


@pytest.mark.parametrize("options", ["robust", "vce(robust)"])
def test_rational_fixture(data, options):
    expected = json.loads((FIXTURE / "fixture-expected.json").read_text())
    beta = [float(Fraction(value)) for value in expected["beta_exact"]]
    hc0 = [[float(Fraction(value)) for value in row] for row in expected["hc0_covariance_exact"]]
    it, out = interpreter(data)
    it.exec_line(f"eststo: ivregress 2sls {SPEC} in 1/l, {options}")
    est = it.estimates["est1"]
    assert est["_colnames"] == expected["columns"]
    np.testing.assert_allclose(est["_b"], beta, atol=0, rtol=1e-10)
    np.testing.assert_allclose(est["V"], hc0, atol=0, rtol=1e-10)
    np.testing.assert_array_equal(est["_sample"], data["keep"] == 1)
    assert est["N"] == expected["n"]
    assert est["rank"] == len(beta)
    assert est["df_m"] == len(beta) - 1
    assert est["instd"] == "d1 d2"
    assert out.getvalue().endswith("(est1 stored)\n")


def test_full_data_factor_levels_and_instrument_list(data):
    # Supply an empty level above the omitted year as well as the empty base.
    # A missing factor outside the sample contributes no factor level.
    data["year"][:3] = [1, 5, SYSMISS]
    it, out = interpreter(data)
    it.exec_line("ivregress 2sls y control (d1 d2 = z1 z2 z3 z4) i.year i.region if keep == 1, robust")
    output = out.getvalue()
    assert [line for line in output.splitlines() if line.startswith("note:")] == [
        "note: 1.year identifies no observations in the sample",
        "note: 4.year omitted because of collinearity",
        "note: 5.year identifies no observations in the sample",
        "note: 3.region identifies no observations in the sample",
    ]
    year, region = re.split(r"^\s*region \|$", output, maxsplit=1, flags=re.MULTILINE)
    assert re.findall(r"^ +([0-9]+) +\| +0 +\((empty|omitted)\)$", year, re.MULTILINE) == [
        ("1", "empty"), ("4", "omitted"), ("5", "empty"),
    ]
    assert re.findall(r"^ +([0-9]+) +\| +0 +\((empty|omitted)\)$", region, re.MULTILINE) == [("3", "empty")]
    assert not re.search(r"^ +1 +\|", region, re.MULTILINE)
    printed = output.split("Instruments:", 1)[1].split()
    assert printed == "control 2.year 3.year 2.region 4.region z1 z2 z3 z4".split()
    assert it.e["insts"].split() == printed


@pytest.mark.parametrize("options", ["", "first", "robust small", "robust noconstant", "vce(cluster region) first",
                                    "vce(hac bartlett 2)", "vce(unadjusted)", "robust vce(robust)"])
def test_unwitnessed_options_refuse_before_printing(data, options):
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="requires robust"):
        it.exec_line(f"ivregress 2sls {SPEC}, {options}")
    assert out.getvalue() == ""
    assert not it.e


@pytest.mark.parametrize("spec, reason", [
    (f"gmm {SPEC}", "requires 2sls"),
    (f"liml {SPEC}", "requires 2sls"),
    (f"2sls {SPEC} [aw=keep]", "weights"),
    ("2sls y (i.year = z1 z2)", "factor among endogenous"),
    ("2sls y (d1 = i.region z1 z2)", "factor among endogenous"),
    ("2sls y i.year#i.region (d1 = z1 z2)", "factor interactions"),
    ("2sls y i.year##i.region (d1 = z1 z2)", "factor interactions"),
    ("2sls y c.control (d1 = z1 z2)", "explicit continuous factor notation"),
    ("2sls y ib2.year (d1 = z1 z2)", "explicit factor base"),
    ("2sls y ibn.year (d1 = z1 z2)", "no base level"),
    ("2sls y bn.year (d1 = z1 z2)", "factor-variable notation"),
    ("2sls y i.year (d1 = z1 z2) if year == 2", "holding one level"),
    ("2sls y i.year i.region (d1 = z1 z2) if keep == 1 & region != 1", "more than one empty factor base"),
    ("2sls y d1_copy (d1 = z1 z2)", "collinear regressors"),
    ("2sls y (d1 = z1 z1_copy)", "collinear instruments"),
    ("2sls y (d1 d2 = z1)", "fewer excluded instruments"),
])
def test_unwitnessed_designs_refuse_before_printing(data, spec, reason):
    it, out = interpreter(dict(data, d1_copy=data["d1"], z1_copy=data["z1"]))
    with pytest.raises(Unsupported, match=reason):
        it.exec_line(f"eststo: ivregress {spec}, robust")
    assert out.getvalue() == ""
    assert not it.e and not it.estimates


def test_full_rank_inputs_but_underidentified_projection():
    it, out = interpreter({"y": [2, 4, 3, 5], "d": [-1, -1, 1, 1], "z": [-1, 1, -1, 1]})
    with pytest.raises(Unsupported, match="underidentified projected design"):
        it.exec_line("ivregress 2sls y (d = z), robust")
    assert out.getvalue() == ""


@pytest.mark.parametrize("setup, reason", [
    (None, "requires active robust ivregress"),
    ("regress y control", "requires active robust ivregress"),
    ("estimates clear", r"reading e\(\) after estimates clear"),
])
def test_estat_refuses_on_read(data, setup, reason):
    it, out = interpreter(data)
    if setup is not None:
        it.exec_line(f"ivregress 2sls {SPEC}, robust")
        it.exec_line(setup)
    before = out.getvalue()
    with pytest.raises(Unsupported, match=reason):
        it.exec_line("estat endogenous")
    assert out.getvalue() == before


@pytest.mark.parametrize("options", ["first robust", "robust first", "first vce(robust)"])
def test_first_prints_two_equations_and_preserves_structural_fit(data, options):
    control, _ = interpreter(data)
    control.exec_line(f"ivregress 2sls {SPEC}, robust")
    it, out = interpreter(data)
    it.exec_line(f"ivregress 2sls {SPEC}, {options}")
    first, structural = out.getvalue().split("Instrumental variables (2SLS) regression")
    assert first.count("First-stage regressions") == 1
    assert re.findall(r"^ +([a-z0-9_]+) \| +Coef\..*P>\|t\|", first, re.MULTILINE) == ["d1", "d2"]
    assert structural.count("P>|z|") == 1
    for key in ("_b", "V", "_sample"):
        np.testing.assert_array_equal(it.e[key], control.e[key])
    it.exec_line("estat firststage, all")
    assert "Shea's partial R-squared" in out.getvalue()
    assert it.e["cmd"] == "ivregress"


def test_singular_overid_score_refuses_before_printing(data):
    it, out = interpreter(data)
    it.exec_line(f"ivregress 2sls {SPEC}, robust")
    fit = it.e["_iv_fit"]
    it.e["_iv_fit"] = replace(fit, residuals=np.zeros_like(fit.residuals))
    before = out.getvalue()
    with pytest.raises(Unsupported, match="singular covariance or score Gram"):
        it.exec_line("estat overid")
    assert out.getvalue() == before


@pytest.fixture
def orthogonal_control():
    z1, z2, v1, v2, h = np.asarray(list(product((-1., 1.), repeat=5))).T
    d1, d2 = z1 + v1, z2 + v2
    y = 3 + 2 * d1 - d2 + h * (2 + z1 / 2 + v2 / 4)
    return dict(y=y, d1=d1, d2=d2, z1=z1, z2=z2), v1, v2


def test_exact_endogenous_score_controls_and_just_identified_refusal(orthogonal_control):
    data, v1, _ = orthogonal_control
    it, out = interpreter(data)
    command = "ivregress 2sls y (d1 d2 = z1 z2), robust"
    it.exec_line(command)
    assert estat_iv._endogenous_score(it.e["_iv_fit"]) == pytest.approx(0, abs=1e-10)
    before = out.getvalue()
    with pytest.raises(Unsupported, match="without overidentifying restrictions"):
        it.exec_line("estat overid")
    assert out.getvalue() == before

    for z1, z2 in ((data["z1"], data["z2"]), (data["z1"] + 3 * data["z2"], 2 * data["z1"] + 5 * data["z2"])):
        it, out = interpreter(dict(data, y=data["y"] + 2 * v1, z1=z1, z2=z2))
        it.exec_line(command)
        fit = it.e["_iv_fit"]
        raw = estat_iv._without(fit.z_basis, fit.d)
        e = estat_iv._without(estat_iv._basis(fit.x), fit.y)
        assert estat_iv._score(e[:, None] * raw, "control") == pytest.approx(512 / 101, abs=1e-10)
        assert estat_iv._endogenous_score(fit) == pytest.approx(103424 / 13_429, abs=1e-10)
        it.exec_line("estat endogenous")
        assert "Robust score chi2(2)" in out.getvalue()


def test_exact_endogenous_regression_control(orthogonal_control):
    data, v1, v2 = orthogonal_control
    it, out = interpreter(dict(data, y=data["y"] + 2 * v1 - v2))
    it.exec_line("ivregress 2sls y (d1 d2 = z1 z2), robust")
    stat, df = estat_iv._endogenous_f(it.e["_iv_fit"])
    assert stat == pytest.approx(36396 / 4757, abs=1e-10)
    assert df == 27
    it.exec_line("estat endogenous")
    assert "Robust regression F(2,27)" in out.getvalue()


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_exact_shea_correlated_first_stages(orthogonal_control, order):
    data, _, v2 = orthogonal_control
    it, _ = interpreter(dict(data, d2=data["d2"] + data["z1"], y=data["y"] + v2))
    terms = " ".join(("d1", "d2")[i] for i in order)
    it.exec_line(f"ivregress 2sls y ({terms} = z1 z2), robust")
    partial, shea = estat_iv._partial_r2(it.e["_iv_fit"])
    np.testing.assert_allclose(partial, np.array([1 / 2, 2 / 3])[list(order)], atol=1e-10, rtol=0)
    np.testing.assert_allclose(shea, np.array([3 / 10, 2 / 5])[list(order)], atol=1e-10, rtol=0)


def test_footer_wrap_refuses_when_witnessed_widths_disagree(data):
    # The witness wraps at 86 under an 87-column table. Under this narrower
    # table, a footer line between 78 and 86 columns would wrap differently
    # under "86" and "table width less one", so the engine refuses it.
    long = "instrumentvariable4"
    data[long] = data.pop("z4")
    spec = SPEC.replace("z4", long)
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="instrument list wrap"):
        it.exec_line(f"ivregress 2sls {spec}, robust")
    assert out.getvalue() == ""
