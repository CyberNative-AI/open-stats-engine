"""regress, noconstant: least squares through the origin with conventional standard errors.

Independent check: numpy lstsq for the coefficients, s^2 (X'X)^-1 from a pseudo-inverse for the standard
errors, and the uncentered sums of squares, R-squared, Adj R-squared and F worked by hand from the
residuals (no code shared with engine/ose/commands/regress.py). The layout facts (Total df = N, Model df = k,
no _cons row) come from the four open-list `reg ..., noconstant` tables in A6Y1NS; the data here are our own.
"""
import io
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

TOL = 1e-10


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def save(tmp_path, cols):
    write_dta(Dataset([Variable(k, "double", np.asarray(v, dtype=float)) for k, v in cols.items()]),
              str(tmp_path / "d.dta"))


def by_hand(y, X):
    N, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    rss = float(np.sum(e * e))
    tss = float(np.sum(y * y))                 # uncentered: no mean is removed
    mss = tss - rss
    s2 = rss / (N - k)
    se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * s2)
    r2 = mss / tss
    return dict(b=b, se=se, rss=rss, tss=tss, mss=mss, r2=r2, r2_a=1 - (rss / (N - k)) / (tss / N),
                F=(mss / k) / s2, rmse=np.sqrt(s2), N=N, k=k)


def close(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(b))


def integer_design(n=48):
    """Small integers from modular patterns: every input is exact in binary."""
    i = np.arange(1, n + 1)
    x1 = (i * 7) % 11 - 5
    x2 = (i * i) % 13
    x3 = (i * 5) % 9 - 4
    y = 3 * x1 - 2 * x2 + x3 + ((i * i * i) % 7 - 3)
    return {"y": y, "x1": x1, "x2": x2, "x3": x3}


def noisy_design(n=250, seed=11):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.uniform(1, 3, size=n)
    x3 = rng.normal(2, 1, size=n)
    y = 0.8 * x1 + 1.3 * x2 - 0.4 * x3 + 0.6 + rng.normal(size=n)   # a true intercept the model leaves out
    return {"y": y, "x1": x1, "x2": x2, "x3": x3}


def check_fit(it, out, d, names):
    y = np.asarray(d["y"], float)
    X = np.column_stack([np.asarray(d[n], float) for n in names])
    ref = by_hand(y, X)
    e = it.e
    assert e["_colnames"] == list(names)
    assert np.all([close(a, b) for a, b in zip(e["_b"], ref["b"])])
    assert np.all([close(a, b) for a, b in zip(np.sqrt(np.diag(e["V"])), ref["se"])])
    for key in ("rss", "mss", "r2", "r2_a", "F", "rmse"):
        assert close(e[key], ref[key]), key
    assert e["N"] == ref["N"] and e["df_m"] == ref["k"] and e["df_r"] == ref["N"] - ref["k"]
    N, k = ref["N"], ref["k"]
    total = re.search(r"^ +Total \| +\S+ +([\d,]+) ", out, re.M)
    model = re.search(r"^ +Model \| +\S+ +([\d,]+) ", out, re.M)
    assert int(total.group(1).replace(",", "")) == N          # uncentered total: N df, not N - 1
    assert int(model.group(1).replace(",", "")) == k
    assert f"F({k}, {N - k})" in out
    assert re.search(rf"R-squared += +{ref['r2']:.4f}$", out, re.M)
    assert re.search(rf"Adj R-squared += +{ref['r2_a']:.4f}$", out, re.M)
    assert "_cons" not in out
    assert [ln.split("|")[0].strip() for ln in out.splitlines()
            if re.match(r"^ +\w+ \| +-?[.\d]", ln) and "Model" not in ln and "Residual" not in ln
            and "Total" not in ln] == list(names)
    return ref


@pytest.mark.parametrize("design", [integer_design, noisy_design])
def test_noconstant_matches_least_squares_through_the_origin(tmp_path, design):
    d = design()
    save(tmp_path, d)
    it, out = run("use d, clear\nregress y x1 x2 x3, noconstant\n", tmp_path)
    ref = check_fit(it, out, d, ("x1", "x2", "x3"))
    # the uncentered R-squared differs from the centered one the constant model would print
    y = np.asarray(d["y"], float)
    assert abs(ref["r2"] - (1 - ref["rss"] / np.sum((y - y.mean()) ** 2))) > 1e-3


def test_noconstant_single_regressor_with_if_and_in(tmp_path):
    d = noisy_design(n=120, seed=3)
    save(tmp_path, d)
    it, out = run("use d, clear\nreg y x2 if x1 > -1 in 5/110, nocons\n", tmp_path)
    rows = np.arange(120)
    keep = (np.asarray(d["x1"]) > -1) & (rows >= 4) & (rows <= 109)
    check_fit(it, out, {k: np.asarray(v)[keep] for k, v in d.items()}, ("x2",))


@pytest.mark.parametrize("form", ["noc", "nocon", "nocons", "noconst", "noconsta", "noconstant"])
def test_noconstant_abbreviations(tmp_path, form):
    d = integer_design()
    save(tmp_path, d)
    it, out = run(f"use d, clear\nreg y x1 x2, {form}\n", tmp_path)
    check_fit(it, out, d, ("x1", "x2"))


def test_month_dummies_through_the_origin_then_coefficients_by_name(tmp_path):
    """The shape of a seasonal adjustment: all twelve month dummies with no constant (full rank), a variable
    range in the varlist, an if condition, then each _b[] used in a replace."""
    n = 144
    i = np.arange(n)
    month = i % 12 + 1
    d = {"t": i + 1.0, "v": ((i * 17) % 23) / 4 + month * 0.5}
    d.update({f"m_{j}": (month == j).astype(float) for j in range(1, 13)})
    save(tmp_path, d)
    it, out = run("use d, clear\nqui regress v m_1-m_12 if t > 6, noconst\n"
                  "gen double s = (_b[m_1]+_b[m_2]+_b[m_3]+_b[m_4]+_b[m_5]+_b[m_6]+_b[m_7]+_b[m_8]"
                  "+_b[m_9]+_b[m_10]+_b[m_11]+_b[m_12])/12\n", tmp_path)
    keep = i + 1 > 6
    means = np.array([np.mean(d["v"][keep & (month == j)]) for j in range(1, 13)])
    assert np.all([close(a, b) for a, b in zip(it.e["_b"], means)])
    assert close(float(it.ds.var("s").data[0]), means.mean())
    assert "Source" not in out


def test_stored_results_and_followups(tmp_path):
    d = noisy_design(n=80, seed=5)
    save(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2, noconstant\ntest x1 x2\n", tmp_path)
    # test of every coefficient is the model F
    assert re.search(rf"F\(  2,    78\) = +{it.e['F']:.2f}", out)
    with pytest.raises(StataError, match=r"\[_cons\] not found"):
        run("use d, clear\nreg y x1 x2, noconstant\ndisplay _b[_cons]\n", tmp_path)
    with pytest.raises(Unsupported, match="ll_0"):
        run("use d, clear\nreg y x1 x2, noconstant\ndisplay e(ll_0)\n", tmp_path)
    for follow in ("predict p", "predict r, residuals", "margins"):
        with pytest.raises(Unsupported):
            run(f"use d, clear\nreg y x1 x2, noconstant\n{follow}\n", tmp_path)


WEIGHT_OR_VCE = "noconstant with weights or a vce option"


@pytest.mark.parametrize("cmd, reason", [
    ("reg y x1 [aw=w], noconstant", WEIGHT_OR_VCE), ("reg y x1 [pw=w], noconstant", WEIGHT_OR_VCE),
    ("reg y x1 [fw=f], noconstant", WEIGHT_OR_VCE), ("reg y x1, noconstant robust", WEIGHT_OR_VCE),
    ("reg y x1, noconstant vce(robust)", WEIGHT_OR_VCE), ("reg y x1, noconstant cluster(g)", WEIGHT_OR_VCE),
    ("reg y x1, noconstant vce(cluster g)", WEIGHT_OR_VCE),
    ("reg y x1, hascons", "option hascons not allowed"), ("reg y x1, tsscons", "option tsscons not allowed"),
    ("reg y x1, noconstant hascons", "option hascons not allowed"), ("reg y x1, no", "option no not allowed"),
    ("reg y x1 i.g, noconstant", "noconstant with factor variables"),
    ("reg y c.x1##c.x2, noconstant", "noconstant with factor variables"),
    ("reg y x1 x2 x12, noconstant", "noconstant with collinear regressors"),
    ("reg zero x1, noconstant", "noconstant with an exact fit"),
    ("reg exact x1 x2, noconstant", "noconstant with an exact fit"),
])
def test_unpinned_noconstant_shapes_refuse(tmp_path, cmd, reason):
    d = integer_design(n=40)
    d.update(w=np.arange(1, 41) % 5 + 1.0, f=np.ones(40), g=np.arange(40) % 4 + 1.0,
             x12=np.asarray(d["x1"]) + 2 * np.asarray(d["x2"]), zero=np.zeros(40),
             exact=2 * np.asarray(d["x1"]) - np.asarray(d["x2"]))
    save(tmp_path, d)
    with pytest.raises(Unsupported, match=re.escape(reason)):
        run(f"use d, clear\n{cmd}\n", tmp_path)
