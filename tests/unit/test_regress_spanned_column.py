"""regress without a weight: a numeric predictor that is not 0/1 and is an exact combination of 0/1 indicators and the
intercept (docs/estimators/regress.md, "A numeric predictor spanned by indicators").

Invented data: six months of one survey, months 1-3 in an earlier year and months 4-6 in a later one, so the two-valued
year column equals its first value plus the sum of the indicators of months 4, 5 and 6. The rule omits that column.

Independent check: expected coefficients and standard errors come from `np.linalg.lstsq` on the reduced design (the
engine solves the normal equations), with the covariance written here from the QR factor, and a clustered sandwich
written here one cluster at a time. Every expected value is computed from the fixture; none is typed in.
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

N = 180
REFUSAL = "regress with collinear regressors outside the supported omission rule"
FIRST_YEAR = 2020.0


def fixture(seed=5):
    rng = np.random.default_rng(seed)
    mon = np.arange(N) % 6 + 1.0
    d = {"mon": mon, "yr": FIRST_YEAR + (mon >= 4), "g": (np.arange(N) // 3 % 20 + 1).astype(float)}
    d["x1"] = rng.normal(size=N)
    d["x2"] = rng.normal(size=N) * 30
    for level in range(1, 7):
        d[f"m{level}"] = (mon == level).astype(float)
    d["y"] = 2 + 0.7 * d["x1"] - 0.02 * d["x2"] + 0.5 * d["m5"] + rng.normal(size=N) * (1 + 0.3 * np.abs(d["x1"]))
    d["w"] = rng.uniform(0.5, 2.0, N)
    d["xsum"] = d["x1"] + d["x2"]
    d["mix"] = 2.0 * d["m4"] + 3.0 * d["m5"]            # a numeric column spanned by indicators, no intercept in it
    d["yr2"] = 7 + 3.0 * (mon >= 3)                      # a second two-valued column spanned by the months
    d["ones"] = np.ones(N)
    d["five"] = np.full(N, 5.0)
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


def ols(y, X):
    """Coefficients and conventional covariance from the QR factor (not the normal equations)."""
    n, k = X.shape
    q, r = np.linalg.qr(X)
    b = np.linalg.solve(r, q.T @ y)
    e = y - X @ b
    rinv = np.linalg.inv(r)
    return b, (e @ e) / (n - k) * rinv @ rinv.T, e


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


MONTHS = ["m2", "m3", "m4", "m5", "m6"]
ORDER = ["x1"] + MONTHS + ["x2", "yr"]


def test_the_fixture_has_the_dependency():
    d = fixture()
    np.testing.assert_array_equal(d["yr"], FIRST_YEAR + d["m4"] + d["m5"] + d["m6"])
    full = np.column_stack([np.ones(N)] + [d[v] for v in ORDER])
    assert np.linalg.matrix_rank(full) == full.shape[1] - 1
    assert np.linalg.matrix_rank(np.column_stack([np.ones(N)] + [d[v] for v in ORDER if v != "yr"])) == full.shape[1] - 1


def test_plain_regress_omits_the_calendar_column(tmp_path):
    d = fixture()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 i.mon x2 yr\n", tmp_path)

    names = it.e["_colnames"]
    assert [n for n, c in zip(names, it.e["_cols"]) if c.omitted] == ["yr"]
    keep = [v for v in ORDER if v != "yr"]
    X = np.column_stack([d[v] for v in keep] + [np.ones(N)])
    b, V, e = ols(d["y"], X)
    idx = [i for i, n in enumerate(names) if n != "yr"]
    np.testing.assert_allclose(it.e["_b"][idx], b, rtol=1e-10)
    np.testing.assert_allclose(it.e["V"][np.ix_(idx, idx)], V, rtol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(it.e["V"])[idx]), np.sqrt(np.diag(V)), rtol=1e-10)
    k = X.shape[1]
    assert it.e["df_m"] == k - 1 and it.e["df_r"] == N - k and it.e["N"] == N
    assert it.e["rss"] == pytest.approx(e @ e, rel=1e-12)
    # nothing is printed for the omitted column except its row and the note
    assert it.e["_b"][names.index("yr")] == 0

    lines = out.splitlines()
    notes = [x for x in lines if x.startswith("note:")]
    assert notes == ["note: yr omitted because of collinearity."]
    assert lines.index(notes[0]) + 2 == next(i for i, x in enumerate(lines) if x.lstrip().startswith("Source |"))
    row = next(x for x in lines if x.split("|")[0].strip() == "yr" and "|" in x)
    assert row.endswith("|          0  (omitted)")
    assert f"F({k - 1}, {N - k})" in out


def test_clustered_regress_omits_it_too(tmp_path):
    d = fixture()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 i.mon x2 yr, cluster(g)\n", tmp_path)
    names = it.e["_colnames"]
    assert [n for n, c in zip(names, it.e["_cols"]) if c.omitted] == ["yr"]
    keep = [v for v in ORDER if v != "yr"]
    X = np.column_stack([d[v] for v in keep] + [np.ones(N)])
    b, V, _, G = clustered(d["y"], X, d["g"])
    idx = [i for i, n in enumerate(names) if n != "yr"]
    np.testing.assert_allclose(it.e["_b"][idx], b, rtol=1e-10)
    np.testing.assert_allclose(it.e["V"][np.ix_(idx, idx)], V, rtol=1e-9)
    assert it.e["df_r"] == G - 1 and it.e["df_m"] == X.shape[1] - 1
    assert "note: yr omitted because of collinearity." in out


def test_a_sample_restriction_that_creates_the_dependency(tmp_path):
    """Month 4 does not occur in the sample, so there the year column is the first year plus the indicators of months 5 and 6."""
    d = fixture()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 m2 m3 m5 m6 yr x2 if mon != 4\n", tmp_path)
    s = d["mon"] != 4
    names = it.e["_colnames"]
    omitted = [n for n, c in zip(names, it.e["_cols"]) if c.omitted]
    # months 1-3 (first year) and 5-6 (second year) remain: yr is the constant plus m5 + m6, and comes after both in the command
    assert omitted == ["yr"]
    keep = ["x1", "m2", "m3", "m5", "m6", "x2"]
    X = np.column_stack([d[v][s] for v in keep] + [np.ones(s.sum())])
    b, V, _ = ols(d["y"][s], X)
    idx = [i for i, n in enumerate(names) if n != "yr"]
    np.testing.assert_allclose(it.e["_b"][idx], b, rtol=1e-10)
    np.testing.assert_allclose(it.e["V"][np.ix_(idx, idx)], V, rtol=1e-10)


def test_the_omitted_column_follows_the_command_order_only_when_it_is_last(tmp_path):
    """With the calendar column before the month indicators the dependency's last column is an indicator. The J0ALHI logs
    show the numeric column last in the command only, so this order refuses (the rule would otherwise have to guess)."""
    d = fixture()
    write(tmp_path, d)
    with pytest.raises(Unsupported, match=REFUSAL):
        run("use d, clear\nreg y x1 yr i.mon x2\n", tmp_path)


@pytest.mark.parametrize("body, why", [
    ("y x1 x2 xsum", "a continuous sum: no indicator, no intercept in the dependency"),
    ("y x1 i.mon x2 yr, robust", "robust without cluster(): no log shows it"),
    ("y x1 i.mon x2 yr [aweight=w]", "analytic weights"),
    ("y x1 i.mon x2 yr [pweight=w]", "probability weights"),
    ("y x1 m2 m3 m4 m5 m6 mix", "numeric column spanned by indicators alone (no intercept in the dependency)"),
    ("y x1 i.mon yr x2 yr2", "two rank deficiencies"),
    ("y x1 i.mon x2 m1 yr", "the six month indicators add up to the intercept: two rank deficiencies, one numeric column"),
    ("y x1 x2 ones", "a constant predictor is not a calendar column"),
    ("y x1 x2 five", "a constant that is not 0/1 is not a calendar column either"),
])
def test_uncovered_designs_keep_refusing_by_name(tmp_path, body, why):
    d = fixture()
    write(tmp_path, d)
    with pytest.raises(Unsupported):
        try:
            run(f"use d, clear\nreg {body}\n", tmp_path)
        except Unsupported as exc:
            if "[" not in body:
                assert REFUSAL in str(exc), why
            raise
