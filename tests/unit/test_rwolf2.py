"""Check robust OLS model tails and the joint bootstrap against a separate reference."""
import io
from pathlib import Path
import random
import sys

import numpy as np
import pytest
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.commands import rwolf2 as R  # noqa: E402
from ose.commands.regress import ols_robust  # noqa: E402


@pytest.fixture
def family():
    rng = np.random.default_rng(48391)
    dose, age, common, perturbation = rng.normal(size=(4, 94))
    revenue = -0.15 * dose - 0.22 * age + common
    turnover = -0.12 * dose + 0.13 * age + common + 0.16 * perturbation
    eligible = (age > -0.55).astype(float)
    retained = (age < 1.08).astype(float)
    it = Interp(out=io.StringIO())
    variables = dict(dose=dose, age=age, revenue=revenue, turnover=turnover,
                     eligible=eligible, retained=retained)
    it.ds = Dataset([Variable(name, "double", data) for name, data in variables.items()])
    it.exec_line("set seed 48319")
    design = np.column_stack((dose, age, np.ones(len(dose))))
    samples = [(design, revenue, eligible.astype(bool)),
               (design, turnover, retained.astype(bool))]
    return it, samples


MODELS = "(reg revenue dose age if eligible==1, robust) (regress turnover dose age if retained==1, vce( robust ))"


def _reference_fit(design, outcome):
    inverse = np.linalg.pinv(design)
    coefficients = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ coefficients
    n, k = design.shape
    return coefficients[0], np.linalg.norm(inverse[0] * residual) * np.sqrt(n / (n - k))


@pytest.mark.parametrize("side", [None, "positive", "negative"])
def test_model_p_values_and_saved_results(family, side):
    it, samples = family
    it.exec_line("quietly regress revenue dose age, robust")
    it.exec_line(f"rwolf2 {MODELS}, indepvars(dose, dose) reps(58)"
                 + (f' onesided("{side}")' if side else ""))
    exact = []
    for X, y, rows in samples:
        b, se = _reference_fit(X[rows], y[rows])
        df = rows.sum() - X.shape[1]
        statistic = b / se
        if side == "positive":
            exact.append(t.cdf(statistic, df))
        elif side == "negative":
            exact.append(t.sf(statistic, df))
        else:
            exact.append(2 * t.sf(abs(statistic), df))
    assert it.e["cmd"] == "rwolf2"
    assert "_b" not in it.e
    np.testing.assert_allclose(it.e["RW"][:, 0], exact, rtol=0, atol=1e-13)
    it.exec_line("matrix probability_table = e(RW)")
    np.testing.assert_array_equal(it.matrices["probability_table"].a, it.e["RW"])
    output = it.transcript.getvalue()
    assert "." * 50 + "     50\n" + "." * 8 + "\n\n\n" in output
    rows = [row.split("|")[1].split() for row in output.splitlines() if row.startswith("dose ")]
    assert [row[0] for row in rows] == [f"{p:.4f}" for p in exact]


def _reference_positive(samples, reps):
    """Scalar step-down and independent OLS fits with a different random stream."""
    rng = random.Random(42071)
    baseline = [_reference_fit(X[rows], y[rows]) for X, y, rows in samples]
    observed = [-b / se for b, se in baseline]
    order = sorted(range(len(samples)), key=lambda j: observed[j], reverse=True)
    population = np.flatnonzero(np.logical_or.reduce([rows for _, _, rows in samples])).tolist()
    stand_alone = np.ones(len(samples))
    step_down = np.ones(len(samples))
    for _ in range(reps):
        stream = []
        while any(sum(rows[i] for i in stream) < rows.sum() for _, _, rows in samples):
            stream.extend(rng.choices(population, k=len(population)))
        simulated = []
        for (X, y, rows), (original, _) in zip(samples, baseline):
            draw = [i for i in stream if rows[i]][:rows.sum()]
            b, se = _reference_fit(X[draw], y[draw])
            simulated.append((original - b) / se)
        for rank, j in enumerate(order):
            stand_alone[j] += simulated[j] >= observed[j]
            step_down[j] += max(simulated[i] for i in order[rank:]) >= observed[j]
    for previous, current in zip(order, order[1:]):
        step_down[current] = max(step_down[previous], step_down[current])
    return order, np.column_stack((stand_alone, step_down)) / (reps + 1)


def test_seeded_bootstrap_against_independent_reference(family):
    it, samples = family
    reps = 5_000
    it.exec_line(f'quietly rwolf2 {MODELS}, indepvars(dose, dose) reps({reps}) onesided("positive")')
    order, expected = _reference_positive(samples, reps)
    actual = it.e["RW"][:, 1:]
    assert np.all(actual[:, 1] >= actual[:, 0])
    assert np.all(np.diff(actual[order, 1]) >= 0)
    assert np.any(actual[:, 1] > actual[:, 0])
    pooled = (actual + expected) / 2
    monte_carlo_error = np.sqrt(2 * pooled * (1 - pooled) / reps)
    assert np.all(np.abs(actual - expected) <= 4 * monte_carlo_error + 1 / (reps + 1))
    print(f"Independent reference {expected.tolist()}, engine {actual.tolist()}")


def test_identical_models_share_draws(family):
    it, _ = family
    model = "(reg revenue dose age if eligible==1, robust)"
    it.exec_line(f"quietly rwolf2 {model} {model}, indepvars(dose, dose) reps(273)")
    rows = it.e["RW"]
    np.testing.assert_array_equal(rows[0], rows[1])
    np.testing.assert_array_equal(rows[:, 1], rows[:, 2])


@pytest.mark.parametrize("option", [
    "cluster(eligible)", "strata(eligible)", "seed(38)", "nodots", "holm", "graph",
    "plusreps", "usevalid", "varlabels", "onesided(up)", "reps(1.3)", "reps(0)",
    "indepvars(dose, age)", "indepvars(dose age)",
])
def test_refuses_unsupported_options(family, option):
    it, _ = family
    if not option.startswith("indepvars("):
        option = "indepvars(dose) " + option
    with pytest.raises(Unsupported):
        it.exec_line(f"rwolf2 (reg revenue dose age, robust), {option}")
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("model", [
    "logit revenue dose age, robust",
    "reg revenue dose age [pw=age], robust",
    "reg revenue dose age, cluster(eligible)",
    "reg revenue dose age, vce(cluster eligible)",
    "reg revenue dose age",
    "reg revenue age, robust",
    "reg revenue dose age if eligible==9, robust",
])
def test_refuses_unsupported_or_undefined_model_and_preserves_state(family, model):
    it, _ = family
    it.exec_line("quietly regress revenue dose age, robust")
    previous = it.e
    with pytest.raises(Unsupported):
        it.exec_line(f"rwolf2 ({model}), indepvars(dose)")
    assert it.e is previous
    assert it.transcript.getvalue() == ""


def test_without_set_seed_two_runs_print_the_same_columns():
    rng = np.random.default_rng(7120)
    x, z, noise = rng.normal(size=(3, 61))
    data = dict(x=x, z=z, y=0.3 * x + z + noise)
    outputs = []
    for _ in range(2):
        it = Interp(out=io.StringIO())
        it.ds = Dataset([Variable(name, "double", v) for name, v in data.items()])
        it.exec_line("rwolf2 (reg y x z, robust) (reg y z x, robust), indepvars(x, z) reps(40)")
        outputs.append(it.transcript.getvalue())
    assert outputs[0] == outputs[1]


def test_refuses_dependent_variable_wider_than_the_stub():
    rng = np.random.default_rng(7121)
    x, z = rng.normal(size=(2, 40))
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("x", "double", x), Variable("monthly_outcome_b", "double", x + z)])
    with pytest.raises(Unsupported):
        it.exec_line("rwolf2 (reg monthly_outcome_b x, robust), indepvars(x) reps(20)")
    assert it.transcript.getvalue() == ""


def _rare_dummy_model():
    rng = np.random.default_rng(7122)
    n = 30
    x, noise = rng.normal(size=(2, n))
    rare = np.zeros(n)
    rare[:2] = 1.0
    X = np.column_stack((x, rare, np.ones(n)))
    y = 0.4 * x + 0.8 * rare + noise
    b, V, _ = ols_robust(y, X)
    model = R.Model("y", "x", np.ones(n, bool), y, X, 0, b[0], b[0] / np.sqrt(V[0, 0]), n - 3)
    return model, x, y


def test_resample_that_loses_a_control_uses_the_identified_columns():
    model, x, y = _rare_dummy_model()
    index = np.arange(2, 30)  # no row with rare == 1
    b, V, _ = ols_robust(y[index], np.column_stack((x[index], np.ones(len(index)))))
    expected = (b[0] - model.coefficient) / np.sqrt(V[0, 0])
    assert R._fit_bootstrap(model, index, 1) == pytest.approx(expected, rel=1e-12)


def test_resample_where_the_tested_variable_is_collinear_refuses():
    model, x, y = _rare_dummy_model()
    model.X[:, 0] = np.where(np.arange(30) < 15, 1.0, 0.0)
    with pytest.raises(Unsupported):
        R._fit_bootstrap(model, np.arange(15), 1)
