"""Check the numerical kernel against a dense observation-pair calculation."""

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.xtscc import fit_within  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import read_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.mark.parametrize("include_constant", [False, True])
def test_covariance_matches_dense_panel_projection(include_constant):
    rng = np.random.default_rng(419)
    panel, time = np.indices((12, 20))
    present = (3 * time + panel) % 7 != 0
    panel, time = panel[present], time[present]
    random_slopes = rng.normal(size=(len(panel), 2))
    year_indicator = time == 4
    x = np.column_stack((random_slopes, year_indicator))
    y = 5 + x @ [2.0, -0.3, 0.7] + panel + np.sin(time) + rng.normal(size=len(panel))
    if include_constant:
        x = np.column_stack((x, np.ones(len(panel))))

    order = rng.permutation(len(y))
    y, x, panel, time = y[order], x[order], panel[order], time[order]
    b, covariance, lag, r2 = fit_within(y, x, panel, time)

    dummy = np.eye(12)[panel]
    n, k = x.shape
    within = np.eye(n) - dummy @ np.linalg.pinv(dummy)
    centered = within + np.ones((n, n)) / n
    z = centered @ x
    outcome = centered @ y
    expected_b = np.linalg.lstsq(z, outcome, rcond=None)[0]
    residual = outcome - z @ expected_b
    influence = np.linalg.pinv(z) * residual
    # At T=20, the default cutoff is 2. Evaluate every observation pair.
    distance = abs(time[:, None] - time[None, :])
    weight = np.clip(1 - distance / 3, 0, None)
    expected_covariance = (20 / 19) * ((n - 1) / (n - k)) * (influence @ weight @ influence.T)
    expected_r2 = 1 - np.sum(residual**2) / np.sum((within @ y)**2)
    assert lag == 2
    assert r2 == pytest.approx(expected_r2, abs=1e-12)
    np.testing.assert_allclose(b, expected_b, rtol=0, atol=1e-12)
    error = np.max(np.abs(covariance - expected_covariance))
    print(f"dense oracle constant={include_constant}: max absolute covariance error {error:.3g}")
    assert error <= 1e-10


def _interp():
    it = Interp()
    it.transcript = io.StringIO()
    return it


@pytest.fixture(scope="module")
def witness():
    root = Path(__file__).resolve().parents[2]
    case = next((root / "tests/cases/open").glob("*UYWSDC*.json"))
    manifest = json.loads(case.read_text())
    cache = Path(os.environ.get("OSE_CACHE", Path.home() / ".cache/open-stats-engine")) / "dataverse"

    def cached(entry):
        path = cache / (str(entry["file_id"]) + (".orig" if entry.get("original") else ""))
        if not path.is_file():
            pytest.skip("published replication inputs are unavailable in OSE_CACHE")
        assert sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        return path

    data, source = map(cached, manifest["files"])
    log = cached(manifest["expected_log"]).read_text()
    return data, source.read_text().splitlines(), log


def test_first_witness_matches_all_306_cells_and_f(witness):
    data, source, log = witness
    it = _interp()
    it.ds = read_dta(data)
    it.exec_line(source[112])
    block = re.split(r"(?m)^\. eststo: xtscc\b", log)[1].split("\n. ", 1)[0]
    start = block.index("\n\n")
    expected = block[start:].splitlines()[1:-1]
    actual = it.transcript.getvalue().splitlines()
    assert actual[:-1] == expected  # The replay separately checks the stored estimate number.
    assert len([line for line in expected if "|" in line and len(line.split("|")[1].split()) == 6]) == 51
    assert it.e["F"] == pytest.approx(28_454_316.26, rel=0, abs=0.02)
    assert it.estimates["est1"]["cmd"] == "xtscc"


def test_second_witness_refuses_before_printing_or_storing(witness):
    data, source, _ = witness
    it = _interp()
    it.ds = read_dta(data)
    with pytest.raises(Unsupported, match=r"xtscc: model F not determined to the printed digit \(covariance condition"):
        it.exec_line(source[377])
    assert it.transcript.getvalue() == ""
    assert not it.e and not it.estimates


def _invented_panel(scale=1.0):
    rng = np.random.default_rng(71)
    panel, period = (values.ravel() for values in np.indices((25, 10)))
    observed = rng.random(len(panel)) > 0.18
    panel, period = panel[observed], period[observed]
    x, z, noise = rng.normal(size=(3, len(panel)))
    y = 1.0 + panel + x - z / 2 + np.sin(period) + noise
    it = _interp()
    variables = dict(panel=panel, period=period, x=x * scale, z=z, y=y)
    it.ds = Dataset([Variable(name, "double", values.astype(float)) for name, values in variables.items()])
    it.exec_line("xtset panel period")
    it.transcript.seek(0)
    it.transcript.truncate()
    return it


def test_rank_deficient_wald_block_prints_when_well_conditioned():
    it = _invented_panel()
    it.exec_line("xtscc y x z i.period, fe")
    v = it.e["V"][:-1, :-1]
    assert np.linalg.matrix_rank(v) == 9 < np.count_nonzero(v.diagonal())
    f_line = re.search(r"F\(\s*11,\s*9\)\s*=\s*(\S+)", it.transcript.getvalue())
    assert f_line is not None and float(f_line[1]) == round(it.e["F"], 2)


def test_ill_conditioned_wald_block_refuses_before_printing():
    it = _invented_panel(scale=1e-5)
    with pytest.raises(Unsupported, match="model F not determined to the printed digit"):
        it.exec_line("eststo: xtscc y x z i.period, fe")
    assert not it.transcript.getvalue() and not it.e and not it.estimates


@pytest.mark.parametrize("args", [
    "y x i.period", "y x i.period, fe lag(2)", "y x i.period, fe bogus",
    "y x i.period [aw=x], fe", "y x i.period in 1/9, fe",
    "y x, fe", "y x i.z, fe", "y c.x i.period, fe", "y x i.period, FE",
])
def test_other_forms_refuse(args):
    it = _invented_panel()
    with pytest.raises(Unsupported):
        it.exec_line(f"xtscc {args}")
    assert not it.transcript.getvalue() and not it.e
