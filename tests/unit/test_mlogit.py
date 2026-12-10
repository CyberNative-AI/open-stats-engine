"""mlogit and margins after it: numbers against an independent fit, layout, refusals. Invented data only.

Independent check: the multinomial likelihood written here with scipy's log-softmax, maximised with scipy.optimize
(BFGS with the gradient X'(Y - P) written here, then Newton steps on a finite-difference Hessian) to a gradient below 1e-8; the information is a central
finite-difference Hessian of the numerical gradient and the robust meat uses finite-difference per-row scores. It
shares no code with engine/ose/commands/mlogit.py. Margins are checked against finite differences of the
probabilities written here.
"""
import io
import os
import sys

import numpy as np
import pytest
from scipy import optimize
from scipy.special import log_softmax, softmax

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.table import coef_line  # noqa: E402

FIT = "mlogit choice i.promo spend if keep == 1, base(1)"
NAMES = ("choice", "promo", "spend", "region", "keep", "frac", "promo_offered")
FITM = "mlogit choice i.promo_offered spend if keep == 1, base(1)"


def make(fit=FIT, seed=5, n=900, linesize="100"):
    rng = np.random.default_rng(seed)
    promo = rng.integers(0, 2, n).astype(float)
    spend = rng.normal(20, 6, n)
    region = rng.integers(1, 4, n).astype(float)
    keep = (rng.random(n) < .9).astype(float)
    eta = np.column_stack([np.zeros(n), -.4 + .6 * promo + .03 * (spend - 20), .3 - .5 * promo - .05 * (spend - 20)])
    p = softmax(eta, axis=1)
    choice = 1.0 + (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    frac = choice + .5 * (rng.random(n) < .01)
    data = dict(zip(NAMES, (choice, promo, spend, region, keep, frac, promo.copy())))
    out = io.StringIO()
    it = Interp(out=out)
    it.set_width(int(linesize) - 1)
    it.ds = Dataset([Variable(name, "double", data[name].copy()) for name in NAMES])
    if fit:
        it.dispatch(fit)
    return it, out, data


def independent(data, robust):
    """(B, V) with B shaped (k, J), columns of X = [1.promo, spend, _cons], outcomes 2 and 3 against base 1."""
    rows = data["keep"] == 1
    X = np.column_stack([data["promo"][rows], data["spend"][rows], np.ones(rows.sum())])
    y = data["choice"][rows].astype(int) - 1
    N, k = X.shape

    def nll(theta):
        E = np.column_stack([np.zeros(N), X @ theta.reshape(2, k).T])
        return -log_softmax(E, axis=1)[np.arange(N), y].sum()

    Y = np.eye(3)[y]

    def grad(theta):
        E = np.column_stack([np.zeros(N), X @ theta.reshape(2, k).T])
        R = Y - softmax(E, axis=1)
        return -(X.T @ R[:, 1:]).T.ravel()

    theta = np.zeros(2 * k)
    for _ in range(3):
        theta = optimize.minimize(nll, theta, jac=grad, method="BFGS", options={"gtol": 1e-12, "maxiter": 5000}).x
    h = 1e-4

    def hessian(theta):
        H = np.empty((2 * k, 2 * k))
        for j in range(2 * k):
            step = np.zeros(2 * k)
            step[j] = h
            H[:, j] = (grad(theta + step) - grad(theta - step)) / (2 * h)
        return (H + H.T) / 2

    for _ in range(4):          # polish: Newton steps on the finite-difference Hessian
        theta = theta - np.linalg.solve(hessian(theta), grad(theta))
    assert np.max(np.abs(grad(theta))) < 1e-8
    H = hessian(theta)
    V = np.linalg.inv(H)
    if robust:
        S = np.empty((N, 2 * k))
        for j in range(2 * k):
            step = np.zeros(2 * k)
            step[j] = h

            def rowll(t):
                E = np.column_stack([np.zeros(N), X @ t.reshape(2, k).T])
                return log_softmax(E, axis=1)[np.arange(N), y]
            S[:, j] = (rowll(theta + step) - rowll(theta - step)) / (2 * h)
        V = N / (N - 1) * V @ (S.T @ S) @ V
    return theta.reshape(2, k).T, V, X


@pytest.mark.parametrize("robust", [False, True])
def test_coefficients_and_covariance_match_an_independent_fit(robust):
    it, out, data = make(FIT + (" robust" if robust else ""))
    fit = it.e["_mlogit"]
    B, V, _ = independent(data, robust)
    assert np.max(np.abs(fit["B"] - B)) < 1e-6
    assert np.max(np.abs(np.sqrt(np.diag(fit["V"])) / np.sqrt(np.diag(V)) - 1)) < 5e-6
    assert it.e["N"] == (data["keep"] == 1).sum()


def test_layout_oim_panels_and_header():
    it, out, data = make()
    lines = out.getvalue().split("\n")
    assert lines[0] == ""
    assert lines[1].startswith("Iteration 0:  Log likelihood = ") and lines[1].endswith("  ")
    head = next(i for i, x in enumerate(lines) if x.startswith("Multinomial logistic regression"))
    assert lines[head] == f"{'Multinomial logistic regression':<56}Number of obs =    {int(it.e['N'])}"
    assert lines[head + 1].startswith(" " * 56 + "LR chi2(4)    = ")
    assert lines[head + 3].startswith("Log likelihood = ") and "Pseudo R2     = " in lines[head + 3]
    table = lines[head + 5:]
    assert table[0] == "-" * 78
    assert table[1] == "      choice | Coefficient  Std. err.      z    P>|z|     [95% conf. interval]"
    assert table[2] == "-" * 13 + "+" + "-" * 64
    assert table[3] == "1            |  (base outcome)"
    assert table[4] == table[2]
    assert table[5] == "2            |"
    assert [x.split("|")[0].strip() for x in table[6:9]] == ["1.promo", "spend", "_cons"]
    assert table[9] == table[2] and table[10] == "3            |"
    assert table[14] == "-" * 78


def test_layout_robust_title_and_wald():
    it, out, data = make(FIT + " robust")
    text = out.getvalue()
    assert "Iteration 0:  Log pseudolikelihood = " in text
    assert " " * 56 + "Wald chi2(4)  = " in text
    assert "             |               Robust\n      choice | Coefficient  std. err." in text
    assert it.e["vcetype"] == "Robust" and it.e["chi2type"] == "Wald"


def test_long_regressor_name_widens_the_name_column():
    it, out, data = make(fit=None)
    it.ds.add(Variable("spend_in_local_currency", "double", data["spend"].copy()))
    it.dispatch("mlogit choice i.promo spend_in_local_currency, base(1)")
    lines = out.getvalue().split("\n")
    assert "-" * 24 + "+" + "-" * 64 in lines
    assert "1                       |  (base outcome)" in lines


def _margins_reference(it, data):
    fit = it.e["_mlogit"]
    rows = it.e["_sample"]
    means = np.array([data["spend"][rows].mean()])

    def probs(B, level):
        x = np.array([level, means[0], 1.0])
        return softmax(np.concatenate([[0.0], x @ B]))

    B = fit["B"]
    effect = probs(B, 1) - probs(B, 0)
    flat = B.T.ravel()
    J = np.zeros((3, flat.size))
    for j in range(flat.size):
        h = np.zeros(flat.size)
        h[j] = 1e-6
        up = (probs((flat + h).reshape(2, 3).T, 1) - probs((flat + h).reshape(2, 3).T, 0))
        dn = (probs((flat - h).reshape(2, 3).T, 1) - probs((flat - h).reshape(2, 3).T, 0))
        J[:, j] = (up - dn) / 2e-6
    return effect, np.sqrt(np.diag(J @ fit["V"] @ J.T))


@pytest.mark.parametrize("vce", ["", " robust"])
def test_margins_effects_and_delta_method_match_finite_differences(vce):
    it, out, data = make(FITM + vce)
    effect, se = _margins_reference(it, data)
    out.seek(0)
    out.truncate()
    it.dispatch("margins, dydx(i.promo_offered) atmeans post")
    lines = out.getvalue().split("\n")
    start = lines.index(" " * 8 + "_predict |")
    got = np.array([[float(v) for v in x.split("|")[1].split()[:2]] for x in lines[start + 1:start + 4]])
    assert np.allclose(got[:, 0], effect, atol=6e-7)
    assert np.allclose(got[:, 1], se, rtol=1e-5)
    assert abs(effect.sum()) < 1e-12
    assert it.e["cmd"] == "margins" and "_b" not in it.e


def test_margins_layout():
    it, out, data = make(FITM + " robust")
    out.seek(0)
    out.truncate()
    it.dispatch("margins, dydx(promo_offered) atmeans")
    lines = out.getvalue().split("\n")
    n = int(it.e["N"])
    assert lines[1] == f"{'Conditional marginal effects':<{78 - len(f'Number of obs = {n}')}}Number of obs = {n}"
    assert lines[2] == "Model VCE: Robust"
    assert lines[4] == "dy/dx wrt: 1.promo_offered"
    assert lines[6:9] == [f"{k}._predict: Pr(choice=={k}), predict(pr outcome({k}))" for k in (1, 2, 3)]
    assert lines[10].startswith("At: 0.promo_offered = ") and lines[10].endswith(" (mean)")
    assert lines[12].startswith("    spend           = ")
    assert lines[14] == "-" * 82
    assert lines[17] == "-" * 17 + "+" + "-" * 64
    assert lines[18] == "0.promo_offered  |  (base outcome)"
    assert lines[20] == "1.promo_offered  |"
    assert lines[21] == "        _predict |"
    assert lines[22].startswith(" " * 14 + "1  |")
    assert lines[26] == "Note: dy/dx for factor levels is the discrete change from the base level."
    assert it.e["cmd"] == "mlogit"                      # no post: the fit stays


def test_continuous_margins_with_controls_matches_finite_differences():
    it, out, data = make(fit=None)
    age = np.random.default_rng(27).normal(40, 8, it.ds.N)
    kept = data["keep"] == 1
    age[~kept] += 20
    it.ds.add(Variable("age", "double", age))
    it.dispatch("mlogit choice age i.promo spend if keep == 1, base(2) robust")
    fit = it.e["_mlogit"]
    profile = np.array([age[kept].mean(), data["promo"][kept].mean(), data["spend"][kept].mean(), 1.0])
    step = 1e-4
    change = np.array([0.0, 0.0, step, 0.0])
    theta = fit["B"].T.ravel()

    def effects(parameters):
        # Display order is 1, 2 (base), 3. The fit stacks equations 1 and 3 in V.
        coefficients = parameters.reshape(2, 4).T
        high = softmax(np.insert((profile + change) @ coefficients, 1, 0.0))
        low = softmax(np.insert((profile - change) @ coefficients, 1, 0.0))
        return (high - low) / (2 * step)

    jacobian = np.column_stack([
        (effects(theta + shift) - effects(theta - shift)) / (2 * step)
        for shift in step * np.eye(theta.size)
    ])
    covariance = jacobian @ fit["V"] @ jacobian.T
    within_equations = np.kron(np.eye(2), np.ones((4, 4)))
    dropped = jacobian @ (fit["V"] * within_equations) @ jacobian.T

    out.seek(0)
    out.truncate()
    it.dispatch("margins, dydx(spend) atmeans post")
    posted = it.e["_mlogit_margins"]
    tolerance = 5e-8
    np.testing.assert_allclose(posted["b"], effects(theta), atol=tolerance, rtol=0)
    np.testing.assert_allclose(posted["V"], covariance, atol=tolerance, rtol=0)
    assert np.max(np.abs(np.sqrt(np.diag(posted["V"])) - np.sqrt(np.diag(dropped)))) > tolerance
    assert it.e["N"] == kept.sum()
    legend = [line.split("=")[0].replace("At:", "").strip() for line in out.getvalue().splitlines()
              if line.endswith("(mean)")]
    assert legend == ["age", "0.promo", "1.promo", "spend"]


@pytest.mark.parametrize("command,match", [
    ("mlogit choice i.promo spend, baseoutcome(1)", "base"),
    ("mlogit choice i.promo spend, b(1)", "base"),
    ("mlogit choice i.promo spend", "base"),
    ("mlogit choice i.promo spend [pw=spend], base(1)", "weights"),
    ("mlogit choice i.promo spend, base(1) rrr", "option"),
    ("mlogit choice i.promo spend, base(1) constraints(1)", "option"),
    ("mlogit choice i.promo spend, base(1) noconstant", "option"),
    ("mlogit choice i.promo spend, base(1) vce(cluster region)", "cluster"),
    ("mlogit choice i.promo spend, base(1) nolog", "nolog"),
    ("mlogit choice i.promo spend, base(7)", "does not take"),
    ("mlogit frac i.promo spend, base(1)", "nonnegative integer"),
    ("mlogit choice i.promo spend if choice == 2, base(2)", "one outcome"),
    ("mlogit choice i.region spend, base(1)", "panel layout"),
    ("mlogit choice i.promo##c.spend, base(1)", "panel layout"),
])
def test_unwitnessed_forms_are_refused_and_print_nothing(command, match):
    it, out, data = make(fit=None)
    with pytest.raises(Unsupported, match=match):
        it.dispatch(command)
    assert out.getvalue() == ""


def test_collinear_regressor_is_refused():
    it, out, data = make(fit=None)
    it.ds.add(Variable("spend2", "double", 2 * data["spend"]))
    with pytest.raises(Unsupported, match="collinear"):
        it.dispatch("mlogit choice spend spend2, base(1)")
    assert out.getvalue() == ""


def test_value_labelled_outcome_is_refused():
    it, out, data = make(fit=None)
    it.dispatch("label define kinds 1 one 2 two 3 three")
    it.dispatch("label values choice kinds")
    out.seek(0)
    out.truncate()
    with pytest.raises(Unsupported, match="value-labelled"):
        it.dispatch(FIT)
    assert out.getvalue() == ""


def test_a_level_falling_wholly_in_one_outcome_is_fitted_without_a_note():
    # The witnessed form (EX9SDT): a binary regressor whose 1-level rows all choose one outcome. The coefficient grows
    # until the shared stopping rule ends the fit; no note is printed.
    it, out, data = make(fit=None)
    flag = np.zeros(it.ds.N)
    flag[np.flatnonzero(data["choice"] == 3)[:6]] = 1.0
    it.ds.add(Variable("flag", "double", flag))
    it.dispatch("mlogit choice flag spend, base(1)")
    assert "note" not in out.getvalue()
    assert 8 < it.e["_mlogit"]["B"][0, 1] < 20


def test_an_outcome_completely_determined_by_a_regressor_is_refused():
    it, out, data = make(fit=None)
    it.ds.add(Variable("flag", "double", (data["choice"] == 3).astype(float)))
    with pytest.raises(Unsupported, match="determined|extreme|converge|singular"):
        it.dispatch("mlogit choice flag spend, base(1)")
    assert out.getvalue() == ""


@pytest.mark.parametrize("command,match", [
    ("margins, dydx(i.promo_offered)", "atmeans"),
    ("margins, dydx(i.promo_offered spend) atmeans", "one variable"),
    ("margins, dydx(i.promo) atmeans", "additive regressor"),
])
def test_unwitnessed_margins_forms_are_refused(command, match):
    it, out, data = make(FITM)
    out.seek(0)
    out.truncate()
    before = it.e
    with pytest.raises(Unsupported, match=match):
        it.dispatch(command)
    assert out.getvalue() == "" and it.e is before


def test_a_value_labelled_factor_regressor_is_refused():
    it, out, data = make(fit=None)
    it.dispatch("label define yn 0 no 1 yes")
    it.dispatch("label values promo yn")
    out.seek(0)
    out.truncate()
    with pytest.raises(Unsupported, match="panel layout"):
        it.dispatch(FIT)
    assert out.getvalue() == ""


@pytest.mark.parametrize("dydx", ["i.promo_offered", "spend"])
def test_margins_with_outcomes_not_numbered_one_to_k_is_refused(dydx):
    it, out, data = make(fit=None)
    it.dispatch("replace choice = choice + 1")
    it.dispatch("mlogit choice i.promo_offered spend, base(2)")
    with pytest.raises(Unsupported, match="1..K"):
        it.dispatch(f"margins, dydx({dydx}) atmeans")


def test_margins_after_regressors_changed_is_refused():
    it, out, data = make(FITM)
    it.dispatch("replace spend = spend + 1 in 3")
    with pytest.raises(Unsupported, match="changed"):
        it.dispatch("margins, dydx(i.promo_offered) atmeans")


def test_generic_coefficient_readers_refuse_after_mlogit():
    it, out, data = make()
    with pytest.raises(Unsupported, match="no coefficient vector"):
        it.dispatch("display _b[spend]")


def test_table_cells_between_1e5_and_1e4_print_fixed_and_smaller_ones_unstripped():
    line = coef_line("x", False, -0.0000473, 0.0261358, -0.02, 0.981, -0.0512731, 0.0511785)
    assert line == "           x |  -.0000473   .0261358    -0.02   0.981    -.0512731    .0511785"
    assert coef_line("x", False, 8.2e-06, 1e-3, 1.0, .5, 1e-3, 2e-3).split("|")[1].split()[0] == "8.20e-06"


def test_replace_widening_a_string_announces_the_new_type():
    it, out, data = make(fit=None)
    it.dispatch('gen str1 tag = ""')
    out.seek(0)
    out.truncate()
    it.dispatch('replace tag = "early" in 1/3')
    assert out.getvalue().split("\n")[:2] == ["variable tag was str1 now str5", "(3 real changes made)"]
    assert it.ds.var("tag").type == "str5"
    with pytest.raises(StataError):
        it.dispatch("replace tag = 1")
