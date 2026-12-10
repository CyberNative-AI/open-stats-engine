"""Synthetic treatment-effect checks and the stored ATE plotting contract."""
import io
import os
import sys

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


@pytest.fixture
def session(tmp_path):
    # P(T=1 | x=0)=1/4 and P(T=1 | x=1)=3/4. The last row is excluded.
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.ds = Dataset([
        Variable("y", "double", np.array([0, 0, 1, 0, 1, 0, 1, 1, SYSMISS])),
        Variable("t", "double", np.array([0, 0, 0, 0, 1, 1, 1, 1, 1.0])),
        Variable("x", "double", np.array([0, 0, 0, 1, 0, 1, 1, 1, 0.0])),
    ])
    return it


@pytest.mark.parametrize("option, point, variance", [
    ("", 2 / 3, 1 / 8),
    (", nn(1)", 2 / 3, 1 / 8),
    (", nn(2)", 23 / 48, 249 / 2048),
])
def test_matching_with_ties_and_focal_variance(session, option, point, variance):
    session.exec_line("teffects psmatch (y) (t x)" + option)
    result = session.e["_teffects_plot"]
    np.testing.assert_allclose(result["_b"], [point], atol=1e-14)
    assert result["V"][0, 0] == pytest.approx(variance, abs=1e-14)
    assert session.transcript.getvalue().splitlines()[0].partition("=")[2].strip() == "8"


@pytest.mark.parametrize("method", ["ipw", "aipw"])
def test_weighted_result_plots_stored_ate_and_normal_interval(session, method):
    # Exact standardized means are 5/6 and 1/6 in the saturated propensity design.
    session.exec_line(f"teffects {method} (y) (t x)")
    np.testing.assert_allclose(session.e["_teffects_plot"]["_b"], [2 / 3], atol=1e-14)
    assert session.transcript.getvalue().splitlines()[0].partition("=")[2].strip() == "8"
    session.exec_line("estimates store first")
    saved = session.estimates["first"]["_teffects_plot"]
    # A different active fit must not replace the saved point or interval.
    session.exec_line("teffects ipw (y) (t)")
    b = saved["_b"][0]
    critical = norm.ppf(.975)
    half = critical * np.sqrt(saved["V"][0, 0])
    for plot_call in ("coefplot (first), vertical", "coefplot (.), vertical"):
        if plot_call == "coefplot (.), vertical":
            session.exec_line("estimates restore first")
        session.exec_line(plot_call)
        interval, point = session.graph["plots"]
        np.testing.assert_allclose(point["series"][0]["y"], [b])
        np.testing.assert_allclose(interval["y1"], [b - half])
        np.testing.assert_allclose(interval["y2"], [b + half])


@pytest.mark.parametrize("form", [
    "psmatch (y) (t x), atet",
    "psmatch (y) (t x), nn(3)",
    "psmatch (y) (t x), nn(1) nn(2)",
    "psmatch (y) (t x), vce(iid)",
    "ipw (y) (t x), nn(1)",
    "ipw (y) (t x, probit)",
    "aipw (y, logit) (t x)",
    "aipw (y) (t x), pomeans",
    "aipw (y) (t x) [aw=x]",
    "ra (y x) (t x)",
])
def test_other_forms_refuse_without_replacing_estimates(session, form):
    session.exec_line("teffects ipw (y) (t x)")
    old_result = session.e
    with pytest.raises(Unsupported):
        session.exec_line("teffects " + form)
    assert session.e is old_result


def test_refuses_nonbinary_treatment(session):
    session.ds.var("t").data[0] = 2
    with pytest.raises(Unsupported, match="coded 0 and 1"):
        session.exec_line("teffects ipw (y) (t x)")




@pytest.mark.parametrize("reader, reason", [
    ("display e(b)", "teffects"),
    ("display e(V)", "teffects"),
    ("display e(N)", "teffects"),
    ("display e(cmd)", "teffects"),
    ("display e(unseen)", "teffects"),
    ("display e(sample)", r"e\(sample\)"),
    ("display `e(N)'", "teffects"),
    ("matrix result = e(b)", "teffects"),
    ("matrix result = e(V)", "teffects"),
    ("display _b[1.t]", "teffects"),
    ("display _b[unseen]", "teffects"),
    ("display _se[1.t]", "teffects"),
    ("margins, dydx(t) post", "requires logit"),
    ('outreg, keep(x) rtitle("Rate") stats(b) noautosumm store(item) '
     'starlevels(8 4 2) starloc(1)', "requires an unweighted robust regression"),
])
def test_active_and_restored_results_refuse_external_reads(session, reader, reason):
    session.exec_line("teffects psmatch (y) (t x)")
    with pytest.raises(Unsupported, match=reason):
        session.exec_line(reader)
    session.exec_line("estimates store first")
    session.exec_line("regress y x")
    session.exec_line("estimates restore first")
    with pytest.raises(Unsupported, match=reason):
        session.exec_line(reader)


@pytest.mark.parametrize("reader", [
    "esttab first, se",
    ("esttab first using result.csv, mtitle(first) se b(%12.4f) "
     "star(* 0.1 ** 0.05 *** 0.01) s(N r2_a, fmt(%9.0f %9.4f %9.4f)) compress nogaps"),
    "esttab first using result.tex, se",
    "esttab first using result.txt, tab",
    "esttab first using result.rtf, se",
    "esttab using result.rtf, se",
    ('estout, cells(b(star fmt(%9.3f)) se(par fmt(2))) label varlabels(x Score) title("Rate") '
     'stats(N ll aic bic, label("Count" "Likelihood" "AIC" "BIC")) starlevels(* 0.10 ** 0.05 *** 0.01)'),
])
def test_table_readers_refuse_stored_estimates(session, tmp_path, reader):
    session.exec_line("teffects psmatch (y) (t x)")
    session.exec_line("estimates store first")
    # Exercise implicit model selection without relying on eststo to fit the model.
    session.eststo_names = ["first"]
    with pytest.raises(Unsupported, match="first from teffects"):
        session.exec_line(reader)
    assert not list(tmp_path.glob("result.*"))


def test_regress_plot_requires_keep_or_drop(session):
    session.exec_line("regress y x")
    with pytest.raises(Unsupported, match=r"without keep\(\) or drop\(\)"):
        session.exec_line("coefplot (.), vertical")
    session.exec_line("coefplot (.), keep(x) vertical")
    assert session.graph["source"] == "coefplot"


# --- AIPW with outcome covariates, and if/in --------------------------------------------------------------------

def _reference_logit(x, t):
    b = np.zeros(x.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-(x @ b)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (t - p))
        b += step
        if np.max(np.abs(step)) < 1e-14:
            break
    return 1 / (1 + np.exp(-(x @ b)))


def _reference_aipw(y, t, x, z):
    """All parameters stacked (logit, both arms' OLS, POmean0, POmean1); V = A^-1 B A^-T with no df factor."""
    n, k, q = len(y), x.shape[1], z.shape[1]
    p = _reference_logit(x, t)
    fitted, scores, blocks = [], [x * (t - p)[:, None]], []
    for arm in (0, 1):
        inside = t == arm
        beta = np.linalg.lstsq(z[inside], y[inside], rcond=None)[0]
        fitted.append(z @ beta)
        scores.append(z * (inside * (y - fitted[arm]))[:, None])
    weights = [(1 - t) / (1 - p), t / p]
    terms = [weights[a] * (y - fitted[a]) + fitted[a] for a in (0, 1)]
    mu = [term.mean() for term in terms]
    scores += [(terms[a] - mu[a])[:, None] for a in (0, 1)]
    dim = k + 2 * q + 2
    jac = np.zeros((dim, dim))
    jac[:k, :k] = -(x * (p * (1 - p))[:, None]).T @ x
    for a in (0, 1):
        o = slice(k + a * q, k + (a + 1) * q)
        row = k + 2 * q + a
        jac[o, o] = -(z * (t == a)[:, None]).T @ z
        jac[row, o] = (1 - weights[a]) @ z
        jac[row, :k] = (weights[a] * (y - fitted[a]) * (p - a)) @ x
        jac[row, row] = -n
    stacked = np.hstack(scores)
    inverse = np.linalg.inv(jac)
    v = inverse @ (stacked.T @ stacked) @ inverse.T
    contrast = np.zeros(dim)
    contrast[-1], contrast[-2] = 1, -1
    return (np.array([mu[1] - mu[0], mu[0]]),
            np.array([np.sqrt(contrast @ v @ contrast), np.sqrt(v[-2, -2])]), p)


def _table_rows(text):
    """b and se of the ATE and POmean rows as printed."""
    rows = [line.split("|")[1].split() for line in text.splitlines()
            if line.split("|")[0].strip() in ("(1 vs 0)", "0")]
    return np.array([[float(cells[0]), float(cells[1])] for cells in rows])


def _invented(n=60, seed=7, treated_share=0.0):
    rng = np.random.default_rng(seed)
    x1, z1, z2 = rng.normal(size=n), rng.normal(size=n), rng.uniform(-1, 1, size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.4 + 0.8 * x1 + treated_share)))).astype(float)
    y = 1 + 2 * t + 0.5 * x1 - z1 + 3 * z2 * t + rng.normal(scale=0.7, size=n)
    g = np.arange(n) % 3.0
    return {"y": y, "t": t, "x1": x1, "z1": z1, "z2": z2, "g": g}


def _session(tmp_path, columns):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.ds = Dataset([Variable(name, "double", np.asarray(values, dtype=float)) for name, values in columns.items()])
    return it


def _design(columns, names, rows):
    return np.column_stack([*(columns[name][rows] for name in names), np.ones(rows.sum())])


def _check(it, columns, outcome, treatment, rows, command, rtol=1e-10):
    it.exec_line(command)
    y, t = columns["y"][rows], columns["t"][rows]
    b, se, _ = _reference_aipw(y, t, _design(columns, treatment, rows), _design(columns, outcome, rows))
    plot = it.e["_teffects_plot"]
    np.testing.assert_allclose(plot["_b"], b[:1], rtol=rtol)
    np.testing.assert_allclose(np.sqrt(plot["V"][0, 0]), se[0], rtol=rtol)
    printed = _table_rows(it.transcript.getvalue())
    # Seven significant digits as printed: within half a unit of the last printed digit.
    for shown, exact in ((printed[:, 0], b), (printed[:, 1], se)):
        assert np.all(np.abs(shown - exact) <= 5.1e-7 * np.maximum(1, np.abs(exact))), (shown, exact)
    assert it.transcript.getvalue().splitlines()[0].split("=")[1].strip() == f"{rows.sum():,}"
    label = it.transcript.getvalue().splitlines()[2].partition(":")
    assert (label[0].strip(), label[2].strip()) == ("Outcome model", "linear by ML")


def test_aipw_covariates_shared_with_the_treatment_model(tmp_path):
    columns = _invented()
    it = _session(tmp_path, columns)
    rows = np.ones(60, dtype=bool)
    _check(it, columns, ["x1", "z1", "z2"], ["x1", "z1"], rows, "teffects aipw (y x1 z1 z2) (t x1 z1)")


def test_aipw_covariates_with_a_small_treated_arm(tmp_path):
    columns = _invented(n=40, seed=3, treated_share=-2.6)
    assert 4 <= columns["t"].sum() <= 6
    it = _session(tmp_path, columns)
    _check(it, columns, ["z1", "z2"], ["x1"], np.ones(40, dtype=bool), "teffects aipw (y z1 z2) (t x1)")


def test_aipw_with_if_and_in_together(tmp_path):
    columns = _invented(n=90, seed=11)
    columns["z1"][5] = SYSMISS  # inside the range and the condition: dropped as an incomplete case
    it = _session(tmp_path, columns)
    rows = (np.arange(90) >= 2) & (np.arange(90) < 80) & (columns["g"] != 1) & (np.arange(90) != 5)
    _check(it, columns, ["z1"], ["x1"], rows, "teffects aipw (y z1) (t x1) if g != 1 in 3/80")


@pytest.mark.parametrize("method", ["psmatch", "ipw"])
def test_if_and_in_select_the_sample_for_every_method(tmp_path, method):
    columns = _invented(n=90, seed=11)
    it = _session(tmp_path, columns)
    it.exec_line(f"teffects {method} (y) (t x1) if g != 1 in 3/80")
    subset = {name: values[(np.arange(90) >= 2) & (np.arange(90) < 80) & (columns["g"] != 1)]
              for name, values in columns.items()}
    other = _session(tmp_path, subset)
    other.exec_line(f"teffects {method} (y) (t x1)")
    np.testing.assert_array_equal(it.e["_teffects_plot"]["_b"], other.e["_teffects_plot"]["_b"])
    np.testing.assert_array_equal(it.e["_teffects_plot"]["V"], other.e["_teffects_plot"]["V"])
    assert it.transcript.getvalue() == other.transcript.getvalue()


def _constant_aipw_before_covariates(y, t, x, p, information, residual):
    """The arm-mean formula as it stood before outcome covariates."""
    first_stage = np.linalg.solve(information, (residual[:, None] * x).T).T
    means, influence = [], []
    for arm, probability in ((False, 1 - p), (True, p)):
        members = t == arm
        weights = members / probability
        arm_mean = y[members].mean()
        weighted_residual = weights * (y - arm_mean)
        adjusted = weighted_residual + arm_mean
        means.append(adjusted.mean())
        score = adjusted - means[-1] + members * (y - arm_mean) * (np.sum(1 - weights) / members.sum())
        influence.append((score + first_stage @ ((weighted_residual * (p - int(arm))) @ x)) / len(y))
    effects = np.column_stack((influence[1] - influence[0], influence[0]))
    return np.array([means[1] - means[0], means[0]]), effects.T @ effects


def test_constant_outcome_model_reproduces_the_arm_mean_formula(tmp_path):
    from ose.commands import teffects
    columns = _invented()
    it = _session(tmp_path, columns)
    it.exec_line("teffects aipw (y) (t x1 z1)")
    y, t = columns["y"], columns["t"] == 1
    x = _design(columns, ["x1", "z1"], np.ones(60, dtype=bool))
    p, information, residual = teffects._propensity(x, t)
    before, covariance = _constant_aipw_before_covariates(y, t, x, p, information, residual)
    np.testing.assert_allclose(it.e["_teffects_plot"]["_b"], before[:1], rtol=1e-13)
    np.testing.assert_allclose(it.e["_teffects_plot"]["V"], covariance[:1, :1], rtol=1e-12)
    _check(_session(tmp_path, columns), columns, [], ["x1", "z1"], np.ones(60, dtype=bool),
           "teffects aipw (y) (t x1 z1)")


@pytest.mark.parametrize("arm, label", [(0, "control"), (1, "treated")])
def test_rank_deficient_outcome_arm_refuses(tmp_path, arm, label):
    columns = _invented()
    columns["z2"] = np.where(columns["t"] == arm, 2.0, columns["z2"])  # constant inside one arm
    it = _session(tmp_path, columns)
    it.exec_line("teffects aipw (y z1) (t x1)")
    fit = it.e
    with pytest.raises(Unsupported, match=f"rank deficient in the {label} arm"):
        it.exec_line("teffects aipw (y z1 z2) (t x1)")
    assert it.e is fit


def test_arm_with_fewer_rows_than_outcome_parameters_refuses(tmp_path):
    columns = _invented(n=40, seed=3, treated_share=-2.6)
    columns["w1"], columns["w2"] = columns["z1"] ** 2, np.cos(columns["z2"] * 3)
    columns["w3"] = columns["x1"] * columns["z1"]
    it = _session(tmp_path, columns)
    with pytest.raises(Unsupported, match="rank deficient in the treated arm"):
        it.exec_line("teffects aipw (y z1 z2 w1 w2 w3) (t x1)")


def test_propensity_below_the_witnessed_floor_refuses(tmp_path):
    x1 = np.concatenate([np.linspace(-12, 12, 40), [0.5, -0.5]])
    t = np.concatenate([(np.linspace(-12, 12, 40) > 0).astype(float), [0, 1]])
    columns = {"y": np.sin(np.arange(42.0)), "t": t, "x1": x1, "z1": np.cos(np.arange(42.0))}
    p = _reference_logit(np.column_stack([x1, np.ones(42)]), t)
    assert min(p.min(), 1 - p.max()) < 7e-5
    it = _session(tmp_path, columns)
    with pytest.raises(Unsupported, match="propensity score below 7e-05"):
        it.exec_line("teffects aipw (y z1) (t x1)")


@pytest.mark.parametrize("form, reason", [
    ("aipw (y z1, probit) (t x1)", "outcome-model option probit"),
    ("aipw (y z1, logit) (t x1)", "outcome-model option logit"),
    ("aipw (y z1, poisson) (t x1)", "outcome-model option poisson"),
    ("aipw (y z1, noconstant) (t x1)", "outcome-model option noconstant"),
    ("aipw (y z1) (t x1, probit)", "treatment-model option probit"),
    ("aipw (y i.g) (t x1)", "factor variables in the outcome equation"),
    ("aipw (y z1 c.z1#c.z2) (t x1)", "factor variables in the outcome equation"),
    ("aipw (y z1) (t x1), vce(robust)", r"vce\(\) is unsupported"),
    ("aipw (y z1) (t x1), vce(cluster g)", r"vce\(\) is unsupported"),
    ("psmatch (y) (t x1), vce(iid)", r"vce\(\) is unsupported"),
    ("aipw (y z1) (t x1) [pw=g]", "weights are unsupported"),
    ("ipw (y) (t x1) [fw=g]", "weights are unsupported"),
    ("aipw (y z1) (t x1), pstolerance(1e-8)", "option pstolerance is unsupported"),
    ("aipw (y z1) (t x1), osample(outside)", "option osample is unsupported"),
    ("aipw (y z1) (t x1), nls", "option nls is unsupported"),
    ("aipw (y z1) (t x1), wnls", "option wnls is unsupported"),
    ("aipw (y z1) (t x1), aequations", "option aequations is unsupported"),
    ("aipw (y z1) (t x1), pomeans", "option pomeans is unsupported"),
    ("aipw (y z1) (t x1), atet", "option atet is unsupported"),
    ("ipw (y z1) (t x1)", "ipw outcome covariates are unsupported"),
    ("psmatch (y z1) (t x1)", "psmatch outcome covariates are unsupported"),
    ("aipw (y z1) (t x1), nn(1)", r"nn\(\) only with psmatch"),
    ("psmatch (y) (t x1), nn(1) nn(2)", "given once"),
    ("ipwra (y z1) (t x1)", "teffects ipwra is unsupported"),
])
def test_named_refusals_leave_the_previous_fit(tmp_path, form, reason):
    it = _session(tmp_path, _invented())
    it.exec_line("teffects aipw (y z1) (t x1)")
    fit = it.e
    with pytest.raises(Unsupported, match=reason):
        it.exec_line("teffects " + form)
    assert it.e is fit


def test_multivalued_treatment_refuses_by_name(tmp_path):
    columns = _invented()
    columns["t"][:3] = 2
    it = _session(tmp_path, columns)
    with pytest.raises(Unsupported, match="binary treatment coded 0 and 1, not 3 levels"):
        it.exec_line("teffects aipw (y z1) (t x1)")


def test_version_prefix_leaves_the_table_unchanged(tmp_path):
    columns = _invented()
    plain, prefixed = _session(tmp_path, columns), _session(tmp_path, columns)
    plain.exec_line("teffects aipw (y x1 z1) (t x1)")
    prefixed.exec_line("version 13.1: teffects aipw (y x1 z1) (t x1)")
    assert "Coefficient  std. err." in prefixed.transcript.getvalue()
    assert plain.transcript.getvalue() == prefixed.transcript.getvalue()


def test_treatment_logit_accepts_the_rounding_floor(tmp_path):
    # Two nearly collinear covariates (condition number ~4e5) leave Newton steps between 1e-12 and 3e-11 once the
    # score is at its rounding floor. The former 1e-13 rule refused this fit as non-convergent.
    rng = np.random.default_rng(1)
    a = rng.normal(size=20000)
    columns = {"a": a + 20, "b": a + 20 + 1e-4 * rng.normal(size=20000), "c": rng.normal(size=20000)}
    columns["t"] = (rng.uniform(size=20000) < 1 / (1 + np.exp(-0.5 * a))).astype(float)
    columns["y"] = columns["c"] + columns["t"] + rng.normal(size=20000)
    it = _session(tmp_path, columns)
    rows = np.ones(20000, dtype=bool)
    # The condition number allows agreement with the reference to about 1e-10, not to rounding.
    _check(it, columns, ["c"], ["a", "b", "c"], rows, "teffects aipw (y c) (t a b c)", rtol=1e-8)
