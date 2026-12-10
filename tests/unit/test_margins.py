"""Check the delta method by numerical differentiation and replay the open log."""

import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.margins import _effects_and_gradient  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import read_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


@pytest.fixture
def fitted():
    rng = np.random.default_rng(19)
    x = rng.normal(size=900)
    flag = rng.integers(0, 2, size=len(x)).astype(float)
    group = rng.integers(1, 4, size=len(x)).astype(float)
    eta = 0.8 + 0.4 * x - 0.6 * flag + 0.3 * (group == 2) - 0.4 * (group == 3)
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-eta))).astype(float)
    x[11:22] = SYSMISS
    sample = (np.arange(len(x)) >= 9) & (np.arange(len(x)) < 799) & (x != SYSMISS)
    design = np.column_stack([x, flag, group == 2, group == 3, np.ones(len(x))])[sample]

    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", data) for name, data in
                     zip(("y", "exposure", "flag", "group"), (y, x, flag, group))])
    it.dispatch("logit y exposure flag i.group in 10/799")
    out.seek(0)
    out.truncate()
    return it, out, design


def _numerical_slopes(design, b, indices):
    """Central differences of the mean predicted probability at shifted regressors."""
    step = 2e-4

    def predicted_mean(matrix):
        return (1 / (1 + np.exp(-(matrix @ b)))).mean()

    slopes = []
    for j in indices:
        offset = np.zeros(design.shape[1])
        offset[j] = step
        slopes.append((predicted_mean(design + offset) - predicted_mean(design - offset)) / (2 * step))
    return np.array(slopes)


def test_ame_gradient_and_posted_covariance(fitted):
    it, out, design = fitted
    b, v = it.e["_b"], it.e["V"]
    indices = [1, 0]  # requested order differs from model order
    expected = _numerical_slopes(design, b, indices)
    step = 1e-4
    offsets = np.eye(len(b)) * step
    numeric_gradient = np.column_stack([
        (_numerical_slopes(design, b + offset, indices) -
         _numerical_slopes(design, b - offset, indices)) / (2 * step)
        for offset in offsets
    ])

    effects, gradient = _effects_and_gradient(design, b, indices)
    np.testing.assert_allclose(effects, expected, atol=1e-7, rtol=0)
    np.testing.assert_allclose(gradient, numeric_gradient, atol=1e-7, rtol=0)

    it.dispatch("margins, dydx(flag expo) post")
    it.dispatch("estimates store effects")
    posted = it.estimates["effects"]
    assert set(posted) == {"cmd", "_b", "V", "_colnames", "N"}
    assert posted["N"] == len(design)
    assert posted["cmd"] == "margins"
    assert posted["_colnames"] == ["flag", "exposure"]
    np.testing.assert_allclose(posted["_b"], expected, atol=1e-7, rtol=0)
    np.testing.assert_allclose(posted["V"], numeric_gradient @ v @ numeric_gradient.T, atol=1e-7, rtol=0)
    assert abs(posted["V"][0, 1]) > 1e-7
    assert f"Number of obs = {len(design):,}\n" in out.getvalue()
    assert "dy/dx wrt:  flag exposure" in out.getvalue()
    assert it.coef_value("_b", "flag") == posted["_b"][0]
    assert it.coef_value("_se", "exposure") == np.sqrt(posted["V"][1, 1])


def test_without_post_retains_logit_and_post_omits_its_sample(fitted):
    it, out, _ = fitted
    original = it.e
    it.dispatch("margins, dydx(exposure)")
    assert it.e is original
    assert "Average marginal effects" in out.getvalue()
    it.dispatch("margins, dydx(exposure) post")
    with pytest.raises(Unsupported, match="does not record its sample"):
        it.dispatch("generate selected_for_fit_probe = e(sample)")
    with pytest.raises(Unsupported, match="oim, robust or cluster"):
        it.dispatch("margins, dydx(exposure)")


@pytest.mark.parametrize("command", [
    "margins, dydx", "margins, dydx()", "margins, dydx(*)",
    "margins, dydx(expo*)", "margins, dydx(i.group)", "margins, dydx(group)",
    "margins, dydx(_cons)", "margins, dydx(unknown)", "margins, dydx(flag flag)",
    "margins, dydx(flag) post(on)", "margins, dydx(flag) nopost",
    "margins, dydx(flag) at(exposure=0)", "margins, dydx(flag) over(group)",
    "margins, eyex(flag)", "margins, eydx(flag)",
    "margins, dyex(flag)", "margins, dydx(flag) predict(xb)",
    "margins, dydx(flag) vce(unconditional)", "margins [fw=group], dydx(flag)",
    "margins if group==2, dydx(flag)", "margins in 1/5, dydx(flag)",
    "margins flag, dydx(exposure)", "marginsplot",
])
def test_refused_forms_leave_output_and_estimates_untouched(fitted, command):
    it, out, _ = fitted
    original = it.e
    with pytest.raises(Unsupported):
        it.dispatch(command)
    assert not out.getvalue()
    assert it.e is original


@pytest.mark.parametrize("record", [{}, {"cmd": "poisson"}, {"vce": "hac"}])
def test_only_logit_with_oim_robust_or_cluster_covariance(fitted, record):
    it, _, _ = fitted
    it.e = (it.e | record) if "vce" in record else record
    with pytest.raises(Unsupported, match="oim, robust or cluster"):
        it.dispatch("margins, dydx(flag)")


def test_refuses_reordered_estimation_sample(fitted):
    it, _, _ = fitted
    it.ds.take_rows(np.arange(it.ds.N)[::-1])
    with pytest.raises(Unsupported, match="original logit estimation sample"):
        it.dispatch("margins, dydx(flag)")


def test_refuses_a_slope_that_also_enters_an_interaction(fitted):
    it, _, _ = fitted
    it.set_width(99)
    it.dispatch("logit y c.exposure##i.group flag")
    with pytest.raises(Unsupported, match="requires an additive regressor"):
        it.dispatch("margins, dydx(exposure)")
    it.dispatch("margins, dydx(flag)")


def test_author_margins_blocks_are_identical():
    case_path = ROOT / "tests/cases/open/dv-5T2U2K-Replication.json"
    case = json.loads(case_path.read_text())
    data = next(entry for entry in case["files"] if entry["original"])
    log = case["expected_log"]
    cache = Path(os.environ.get("OSE_CACHE", Path.home() / ".cache/open-stats-engine")) / "dataverse"
    dta_path = cache / f"{data['file_id']}.orig"
    log_path = cache / str(log["file_id"])
    for path, entry in ((dta_path, data), (log_path, log)):
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    if not (dta_path.exists() and log_path.exists()):
        pytest.skip("open case data and log are not cached")

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    linesize = len(lines[0]) + 1  # the rule above the log header ends one column early
    model = None
    checked = 0
    for i, line in enumerate(lines):
        if line.startswith(". logit "):
            model = line[2:].strip()
        if not line.startswith(". margins,"):
            continue
        assert model is not None
        out = io.StringIO()
        it = Interp(out=out)
        it.ds = read_dta(dta_path)
        it.set_width(linesize - 1)
        it.dispatch(model)
        out.seek(0)
        out.truncate()
        it.dispatch(line[2:].strip())
        end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith(". "))
        expected = "\n".join(lines[i + 1:end]).rstrip("\n") + "\n"
        assert out.getvalue() == expected, f"{case['id']} log line {i + 1}"
        model = None
        checked += 1
    assert checked == 8


@pytest.mark.parametrize("change", [
    "replace exposure = exposure + 1 in 50", "replace flag = 1 - flag", "replace group = 4 in 100",
    "replace exposure = . in 60",
])
def test_refuses_regressors_changed_since_the_fit(fitted, change):
    it, out, _ = fitted
    it.dispatch(change)
    out.seek(0)
    out.truncate()
    with pytest.raises(Unsupported, match="regressors changed"):
        it.dispatch("margins, dydx(exposure)")
    assert not out.getvalue()


def test_unrelated_and_outcome_changes_keep_margins(fitted):
    it, out, _ = fitted
    it.dispatch("generate unrelated_probe = 1")
    it.dispatch("replace y = 1 - y")
    it.dispatch("margins, dydx(exposure)")
    assert "Average marginal effects" in out.getvalue()
