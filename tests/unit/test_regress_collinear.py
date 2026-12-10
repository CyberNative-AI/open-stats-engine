"""regress with cluster(): 0/1 indicators that are collinear with each other and the intercept (docs/estimators/regress.md,
"Collinear indicators under cluster()").

Independent check: the expected omissions come from a greedy written here with `np.linalg.lstsq` residuals (the engine
projects step by step); the expected estimates are least squares on the retained columns plus a clustered sandwich summed
one cluster at a time. Every expected value is computed from the fixture; none is typed in.
"""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

N = 120
REFUSAL = "regress with collinear regressors outside the supported omission rule"


def fixture(seed=11):
    """Two crossed factors, five levels each. The sample (sel == 1) holds the cells where factor A is 2 or 3 together with
    B in {3, 4, 5}, and A in {1, 4, 5} together with B in {1, 2}, so in the sample a2 + a3 = b3 + b4 + b5. Level 6 of each
    factor occurs only outside the sample (an all-zero indicator there). The indicators are written from every row."""
    rng = np.random.default_rng(seed)
    inside = [(a, b) for a in (2, 3) for b in (3, 4, 5)] + [(a, b) for a in (1, 4, 5) for b in (1, 2)]
    outside = [(6, 1), (1, 6), (2, 1), (3, 2)]
    cells = [inside[i % len(inside)] for i in range(96)] + [outside[i % len(outside)] for i in range(N - 96)]
    a = np.array([x[0] for x in cells], dtype=float)
    b = np.array([x[1] for x in cells], dtype=float)
    d = {"sel": (np.arange(N) < 96).astype(float), "c": (np.arange(N) % 16 + 1).astype(float)}
    for level in range(2, 7):
        d[f"a{level}"] = (a == level).astype(float)
        d[f"b{level}"] = (b == level).astype(float)
    d["x1"] = rng.normal(size=N)
    d["x2"] = rng.normal(size=N) * 40                       # a larger scale on purpose
    d["y"] = 1 + 0.5 * d["x1"] + 0.01 * d["x2"] + 0.8 * d["a2"] - 0.6 * d["b4"] + rng.normal(size=N) * (1 + np.abs(d["x1"]))
    return d


def write(tmp_path, d):
    write_dta(Dataset([Variable(k, "double", v) for k, v in d.items()]), str(tmp_path / "d.dta"))


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def greedy_omissions(d, names):
    """Names left over by: intercept first, then the predictor with the largest sum of squares not explained by the chosen
    columns, a tie to the later column. All-zero predictors go first, before any other step."""
    s = d["sel"] == 1
    cols = {v: d[v][s] for v in names}
    zero = [v for v in names if not cols[v].any()]
    live = [v for v in names if v not in zero]
    chosen = [np.ones(s.sum())]
    X = np.column_stack(chosen + [cols[v] for v in live])
    rank = np.linalg.matrix_rank(X)
    waiting, picked = list(live), []
    for _ in range(rank - 1):
        base = np.column_stack([np.ones(s.sum())] + [cols[v] for v in picked])
        size = []
        for v in waiting:
            r = cols[v] - base @ np.linalg.lstsq(base, cols[v], rcond=None)[0]
            size.append(r @ r)
        size = np.array(size)
        tied = np.nonzero(size >= size.max() * (1 - 1e-9))[0]
        picked.append(waiting.pop(int(tied[-1])))
    return zero, waiting


def clustered(y, X, c):
    n, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    meat = np.zeros((k, k))
    for g in np.unique(c):
        s = X[c == g].T @ e[c == g]
        meat += np.outer(s, s)
    bread = np.linalg.inv(X.T @ X)
    G = len(np.unique(c))
    return b, G / (G - 1) * (n - 1) / (n - k) * bread @ meat @ bread, e, G


NAMES = ["x1", "a2", "a3", "a4", "a5", "a6", "b2", "b3", "b4", "b5", "b6", "x2"]


def test_the_fixture_has_the_dependency_and_the_zero_columns():
    d = fixture()
    s = d["sel"] == 1
    np.testing.assert_array_equal(d["a2"][s] + d["a3"][s], d["b3"][s] + d["b4"][s] + d["b5"][s])
    assert not d["a6"][s].any() and not d["b6"][s].any()
    assert d["a6"].any() and d["b6"].any()
    assert np.linalg.matrix_rank(np.column_stack([np.ones(s.sum())] + [d[v][s] for v in NAMES if v not in ("a6", "b6")])) == 10


def test_collinear_indicators_are_omitted_by_the_greedy_rule(tmp_path):
    d = fixture()
    write(tmp_path, d)
    it, out = run(f"use d, clear\nreg y {' '.join(NAMES)} if sel == 1, robust cluster(c)\n", tmp_path)

    zero, dependent = greedy_omissions(d, NAMES)
    assert zero == ["a6", "b6"] and len(dependent) == 1 and dependent[0] in ("a2", "a3", "b3", "b4", "b5")
    omitted = [v for v in NAMES if v in zero + dependent]
    assert [n for n, c in zip(it.e["_colnames"], it.e["_cols"]) if c.omitted] == omitted

    s = d["sel"] == 1
    keep = [v for v in NAMES if v not in omitted]
    X = np.column_stack([d[v][s] for v in keep] + [np.ones(s.sum())])
    b, V, e, G = clustered(d["y"][s], X, d["c"][s])
    idx = [i for i, v in enumerate(NAMES + ["_cons"]) if v not in omitted]
    np.testing.assert_allclose(it.e["_b"][idx], b, rtol=1e-9)
    np.testing.assert_allclose(it.e["V"][np.ix_(idx, idx)], V, rtol=1e-8)
    k = X.shape[1]
    assert it.e["df_m"] == k - 1 and it.e["df_r"] == G - 1 and it.e["N"] == int(s.sum())

    lines = out.splitlines()
    notes = [x for x in lines if x.startswith("note:")]
    assert notes == [f"note: {v} omitted because of collinearity." for v in omitted]          # predictor order, one line each
    assert lines.index(notes[-1]) + 2 == next(i for i, x in enumerate(lines) if x.startswith("Linear regression"))
    for v in omitted:
        row = next(x for x in lines if x.split("|")[0].strip() == v and "|" in x)
        assert row.endswith("|          0  (omitted)")


def test_the_tie_keeps_the_later_column_and_the_fit_does_not_change(tmp_path):
    """The last two columns left by the greedy are exactly tied (their residuals are equal and opposite), so the one that
    stays is the later one in the command and the earlier one is omitted. Moving the omitted column to the end of the
    command moves the omission to its partner. Every header number is the same, since both parametrisations span the same
    columns."""
    d = fixture()
    write(tmp_path, d)
    order1 = "x1 a2 a3 a4 a5 b2 b3 b4 b5 x2".split()
    first, _ = run(f"use d, clear\nreg y {' '.join(order1)} if sel == 1, cluster(c)\n", tmp_path)
    om1 = [n for n, c in zip(first.e["_colnames"], first.e["_cols"]) if c.omitted]
    assert len(om1) == 1 and om1[0] in ("a2", "a3", "b3", "b4", "b5")
    order2 = [v for v in order1 if v != om1[0]] + [om1[0]]
    second, _ = run(f"use d, clear\nreg y {' '.join(order2)} if sel == 1, cluster(c)\n", tmp_path)
    om2 = [n for n, c in zip(second.e["_colnames"], second.e["_cols"]) if c.omitted]
    assert len(om2) == 1 and om2 != om1 and om2[0] in ("a2", "a3", "b3", "b4", "b5")
    for key in ("F", "df_m", "df_r", "N", "r2", "rmse"):
        assert first.e[key] == pytest.approx(second.e[key]), key
    for it, names, om in ((first, order1, om1), (second, order2, om2)):
        assert greedy_omissions(d, names)[1] == om                      # the independent greedy names the same column


def test_every_level_of_a_factor_with_the_intercept(tmp_path):
    """All five indicators of one factor and the intercept: a dependency that includes the intercept."""
    d = fixture()
    s = d["sel"] == 1
    d["a1"] = (1 - d["a2"] - d["a3"] - d["a4"] - d["a5"] - d["a6"])
    assert np.all(d["a1"][s] + d["a2"][s] + d["a3"][s] + d["a4"][s] + d["a5"][s] == 1)
    write(tmp_path, d)
    names = ["x1", "a1", "a2", "a3", "a4", "a5"]
    it, out = run(f"use d, clear\nreg y {' '.join(names)} if sel == 1, cluster(c)\n", tmp_path)
    zero, dependent = greedy_omissions(d, names)
    assert zero == [] and len(dependent) == 1
    assert [n for n, c in zip(it.e["_colnames"], it.e["_cols"]) if c.omitted] == dependent
    keep = [v for v in names if v not in dependent]
    X = np.column_stack([d[v][s] for v in keep] + [np.ones(s.sum())])
    b, V, _, _ = clustered(d["y"][s], X, d["c"][s])
    idx = [i for i, v in enumerate(names + ["_cons"]) if v not in dependent]
    np.testing.assert_allclose(it.e["_b"][idx], b, rtol=1e-9)
    np.testing.assert_allclose(it.e["V"][np.ix_(idx, idx)], V, rtol=1e-8)


@pytest.mark.parametrize("body, why", [
    ("y x1 a2 a3 b3 b4 b5 if sel == 1, robust", "robust without cluster(): no log shows it"),
    ("y x1 a2 a3 b3 b4 b5 if sel == 1", "plain regress: no log shows it"),
    ("y x1 a2 a3 b3 b4 b5 comb if sel == 1, cluster(c)", "the dependency reaches a column that is not 0/1"),
    ("y x1 x1twice if sel == 1, cluster(c)", "continuous duplicate"),
    ("y x1 x2 xsum if sel == 1, cluster(c)", "continuous sum"),
    ("y x1 ones if sel == 1, cluster(c)", "all-one predictor"),
])
def test_other_rank_deficiencies_keep_refusing(tmp_path, body, why):
    d = fixture()
    d["wt"] = np.ones(N)
    d["comb"] = 2.0 * d["a2"] + 3.0 * d["a3"]
    d["x1twice"] = 2 * d["x1"]
    d["xsum"] = d["x1"] + d["x2"]
    d["ones"] = np.ones(N)
    write(tmp_path, d)
    with pytest.raises(Unsupported, match=REFUSAL):
        run(f"use d, clear\nreg {body}\n", tmp_path)


def test_weights_keep_refusing(tmp_path):
    d = fixture()
    d["wt"] = np.ones(N)
    write(tmp_path, d)
    with pytest.raises(Unsupported):
        run("use d, clear\nreg y x1 a2 a3 b3 b4 b5 if sel == 1 [aweight=wt], cluster(c)\n", tmp_path)
    with pytest.raises(Unsupported):
        run("use d, clear\nreg y x1 a2 a3 b3 b4 b5 if sel == 1 [pweight=wt], robust cluster(c)\n", tmp_path)


def test_a_duplicate_indicator_is_the_same_kind_of_dependency(tmp_path):
    """Not separately witnessed by a log: a 0/1 column equal to another is a dependency among indicators, so the greedy
    omits the earlier of the two (docs list this as the edge of the rule)."""
    d = fixture()
    d["a2copy"] = d["a2"].copy()
    write(tmp_path, d)
    it, _ = run("use d, clear\nreg y x1 a2 a2copy a4 if sel == 1, cluster(c)\n", tmp_path)
    assert [n for n, c in zip(it.e["_colnames"], it.e["_cols"]) if c.omitted] == ["a2"]
