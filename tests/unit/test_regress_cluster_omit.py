"""regress with cluster(): a predictor that is all zero in the estimation sample is omitted (4YXPHO, log l.35-72 and 5 more
one-omission blocks; docs/estimators/regress.md "All-zero predictor under cluster()").

Independent check for the numbers: least squares by numpy lstsq on the retained columns and the clustered sandwich summed
one cluster at a time (no shared code with engine/ose/commands/regress.py). Every expected value is computed from the
fixture; none is typed in.
"""
import io
import os
import sys

import numpy as np
import pytest
from scipy import stats as SS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

N = 96


def fixture(seed=3):
    rng = np.random.default_rng(seed)
    c = (np.arange(N) % 16 + 1).astype(float)              # 16 clusters of 6
    x1 = rng.normal(size=N)
    x2 = rng.normal(size=N)
    z = rng.normal(size=N)
    sel = (np.arange(N) % 3 != 0).astype(float)             # 64 rows in the sample
    # `late` is 1 on rows outside the sample only, `never` is 0 everywhere, `early` is 1 on sample rows of one cluster
    late = 1.0 - sel
    never = np.zeros(N)
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + 0.2 * z + rng.normal(size=N) * (1 + np.abs(x1)) + 0.1 * c
    return dict(y=y, x1=x1, late=late, x2=x2, never=never, z=z, c=c, sel=sel)


def write(tmp_path, d):
    write_dta(Dataset([Variable(k, "double", v) for k, v in d.items()]), str(tmp_path / "d.dta"))


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def clustered(y, X, c, count_omitted=0):
    """OLS and the one-way clustered covariance with the G/(G-1)*(N-1)/(N-k) factor, k = columns of X + count_omitted."""
    n, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    meat = np.zeros((k, k))
    levels = np.unique(c)
    for g in levels:
        s = X[c == g].T @ e[c == g]
        meat += np.outer(s, s)
    bread = np.linalg.inv(X.T @ X)
    G = len(levels)
    factor = G / (G - 1) * (n - 1) / (n - k - count_omitted)
    return b, factor * bread @ meat @ bread, e, G


def sample_design(d, names):
    s = d["sel"] == 1
    X = np.column_stack([d[v][s] for v in names] + [np.ones(s.sum())])
    return d["y"][s], X, d["c"][s]


@pytest.mark.parametrize("option", [", cluster(c)", ", robust cluster(c)", ", vce(cluster c)"])
@pytest.mark.parametrize("zero", ["late", "never"])
def test_cluster_omits_an_all_zero_predictor(tmp_path, option, zero):
    d = fixture()
    write(tmp_path, d)
    it, out = run(f"use d, clear\nreg y x1 {zero} x2 if sel == 1{option}\n", tmp_path)

    y, X, c = sample_design(d, ["x1", "x2"])
    b, V, e, G = clustered(y, X, c)
    n, k = X.shape
    kept = [0, 2, 3]
    assert not np.any(d[zero][d["sel"] == 1])                      # all zero in the estimation sample
    assert it.e["_colnames"] == ["x1", zero, "x2", "_cons"]
    assert it.e["_cols"][1].omitted and not it.e["_cols"][0].omitted
    np.testing.assert_allclose(it.e["_b"][kept], b, rtol=1e-10)
    np.testing.assert_allclose(it.e["V"][np.ix_(kept, kept)], V, rtol=1e-9)
    assert it.e["_b"][1] == 0 and not it.e["V"][1].any()
    assert it.e["df_m"] == k - 1 == 2 and it.e["df_r"] == G - 1 == 15 and it.e["N"] == n
    F = b[:-1] @ np.linalg.solve(V[:-1, :-1], b[:-1]) / (k - 1)
    assert it.e["F"] == pytest.approx(F)

    lines = out.splitlines()
    note = lines.index(f"note: {zero} omitted because of collinearity.")
    assert lines[note + 1] == "" and lines[note + 2].startswith("Linear regression")
    header = "\n".join(lines[note + 2:note + 8])
    assert f"{n}" in lines[note + 2] and f"F({k - 1}, {G - 1})" in lines[note + 3]
    assert f"{F:.2f}" in lines[note + 3] and f"{SS.f.sf(F, k - 1, G - 1):.4f}" in lines[note + 4], header
    row = next(i for i, x in enumerate(lines) if x.split("|")[0].strip() == zero and "(omitted)" in x)
    assert lines[row].endswith("|          0  (omitted)")
    assert [lines[row - 1].split("|")[0].strip(), lines[row + 1].split("|")[0].strip(),
            lines[row + 2].split("|")[0].strip()] == ["x1", "x2", "_cons"]
    # the standard errors use the retained column count in the small-sample factor, not the typed count
    se = np.sqrt(np.diag(V))
    assert it.e["V"][0, 0] == pytest.approx(se[0] ** 2)
    wrong = clustered(y, X, c, count_omitted=1)[1]
    assert wrong[0, 0] / V[0, 0] == pytest.approx((n - 3) / (n - 4))


def test_cluster_omits_two_all_zero_predictors_in_table_order(tmp_path):
    d = fixture()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y never x1 late z if sel == 1, cluster(c)\n", tmp_path)
    y, X, c = sample_design(d, ["x1", "z"])
    b, V, _, G = clustered(y, X, c)
    assert [col.omitted for col in it.e["_cols"]] == [True, False, True, False]
    np.testing.assert_allclose(it.e["_b"][[1, 3, 4]], b, rtol=1e-10)
    lines = out.splitlines()
    assert lines.index("note: never omitted because of collinearity.") + 1 == \
        lines.index("note: late omitted because of collinearity.")
    assert it.e["df_m"] == 2 and it.e["df_r"] == G - 1


def test_cluster_and_robust_paths_print_the_same_note(tmp_path):
    d = fixture()
    write(tmp_path, d)
    _, robust = run("use d, clear\nreg y x1 late if sel == 1, robust\n", tmp_path)
    _, clustered_out = run("use d, clear\nreg y x1 late if sel == 1, cluster(c)\n", tmp_path)
    want = "note: late omitted because of collinearity."
    assert want in robust.splitlines() and want in clustered_out.splitlines()


def test_cluster_without_a_zero_column_is_the_ordinary_fit(tmp_path):
    d = fixture()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2 if sel == 1, cluster(c)\n", tmp_path)
    y, X, c = sample_design(d, ["x1", "x2"])
    b, V, _, _ = clustered(y, X, c)
    np.testing.assert_allclose(it.e["_b"], b, rtol=1e-10)
    assert "omitted" not in out


@pytest.mark.parametrize("body, reason", [
    ("y x1 ones if sel == 1, cluster(c)", "all-one predictor: no log shows it under cluster()"),
    ("y x1 dup if sel == 1, cluster(c)", "two non-constant regressors collinear"),
    ("y x1 dup never if sel == 1, cluster(c)", "an all-zero column does not excuse another dependency"),
    ("y x1 ones never if sel == 1, cluster(c)", "all-zero plus all-one"),
    ("y x1 x2 both if sel == 1, cluster(c)", "a sum of two regressors"),
])
def test_cluster_keeps_refusing_every_other_rank_deficiency(tmp_path, body, reason):
    d = fixture()
    d["ones"] = np.ones(N)
    d["dup"] = 2 * d["x1"]
    d["both"] = d["x1"] + d["x2"]
    write(tmp_path, d)
    with pytest.raises(Unsupported, match="regress with collinear regressors outside the supported omission rule"):
        run(f"use d, clear\nreg {body}\n", tmp_path)


def test_cluster_with_only_zero_predictors_refuses(tmp_path):
    d = fixture()
    write(tmp_path, d)
    with pytest.raises(Unsupported, match="regress with no retained regressors"):
        run("use d, clear\nreg y never late if sel == 1, cluster(c)\n", tmp_path)


def test_all_zero_predictor_with_weights_and_cluster_still_refuses(tmp_path):
    d = fixture()
    d["w"] = np.ones(N)
    write(tmp_path, d)
    with pytest.raises(Unsupported):
        run("use d, clear\nreg y x1 never if sel == 1 [aweight=w], cluster(c)\n", tmp_path)
    with pytest.raises(Unsupported, match="regress pweight without robust"):
        run("use d, clear\nreg y x1 never if sel == 1 [pweight=w], cluster(c)\n", tmp_path)
