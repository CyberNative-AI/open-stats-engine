"""Exercise default 3SLS through the engine using open replication inputs."""

from hashlib import sha256
import io
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))

from ose import missing as M  # noqa: E402
from ose.commands import reg3  # noqa: E402
from ose.interp import Interp  # noqa: E402

TITLE = "Three-stage least-squares regression"
SYSTEM = "(y1 x1 y2) (y2 x2 y1)"
DATA = """set obs 40
gen double x1 = mod(_n, 7)
gen double x2 = mod(_n, 11)
gen double y1 = 2*x1 + x2 + mod(_n, 13)
gen double y2 = 3*x2 - x1 + mod(_n, 17)
"""


@pytest.fixture(scope="module")
def witness():
    manifest = (ROOT / "tests/cases/open/dv-PNRXXK-ConradISQConstrainedConcessions.json")
    case = json.loads(manifest.read_text())
    cache = Path(os.environ.get("OSE_CACHE", Path.home() / ".cache/open-stats-engine")) / "dataverse"

    def cached(entry):
        path = cache / (str(entry["file_id"]) + (".orig" if entry.get("original") else ""))
        if not path.is_file():
            pytest.skip("published replication inputs are unavailable in OSE_CACHE")
        assert sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        return path

    return case["files"], [cached(entry) for entry in case["files"]], cached(case["expected_log"])


def _run_witness(tmp_path, witness):
    files, paths, _ = witness
    # Give the authored do-file its normal relative inputs in an isolated directory.
    for entry, path in zip(files, paths):
        shutil.copyfile(path, tmp_path / entry["path"])
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.settings["linesize"] = "81"
    it.run_file(tmp_path / files[1]["path"], echo=False)
    return it


def _tables(text):
    tables = []
    for block in text.split(TITLE + "\n")[1:]:
        lines = block.splitlines()
        exogenous = next(i for i, line in enumerate(lines) if line.startswith("Exogenous variables:"))
        end = lines.index("-" * 78, exogenous)
        tables.append(lines[:end + 1])
    return tables


def _plain_generated_regressors(dofile):
    """Variables the do-file makes with an untyped `gen` (default storage) and names in a reg3 system.

    The names are read from the author's do-file at test time; rule C keeps author text out of this file.
    """
    statements = [" ".join(s.split()) for s in dofile.read_text(errors="replace").split(";")]
    made = {m.group(1) for s in statements if (m := re.match(r"gen ([A-Za-z_]\w*) ?=", s))}
    used = {t for s in statements if s.startswith("reg3 ") for t in re.split(r"[\s()]+", s)}
    return sorted(made & used)


def test_reg3_tables_match_open_log(tmp_path, witness):
    it = _run_witness(tmp_path, witness)
    actual = _tables(it.transcript.getvalue())
    assert len(actual) == 2
    assert actual == _tables(witness[2].read_text())
    # Untyped `gen` stores float; the regressors built that way enter the fit at single precision.
    names = _plain_generated_regressors(tmp_path / witness[0][1]["path"])
    assert len(names) == 7
    for name in names:
        var = it.ds.var(name)
        assert var.type == "float"
        present = var.data[var.data < M.SYSMISS]
        np.testing.assert_array_equal(present, present.astype(np.float32).astype(np.float64))


def test_reg3_both_systems_against_independent_oracle(tmp_path, witness, monkeypatch):
    script = os.environ.get("OSE_3SLS_ORACLE")
    if not script:
        pytest.skip("set OSE_3SLS_ORACLE to the independent t3sls.py script")
    observed = []
    fit = reg3.fit_3sls

    def record_fit(outcomes, designs, instruments):
        b, covariance = fit(outcomes, designs, instruments)
        observed.append((len(outcomes), b, np.sqrt(covariance.diagonal())))
        return b, covariance

    monkeypatch.setattr(reg3, "fit_3sls", record_fit)
    it = _run_witness(tmp_path, witness)

    oracle = tmp_path / "oracle"
    oracle.mkdir()
    subprocess.run([sys.executable, "-I", str(Path(script).resolve()), str(witness[1][0])],
                   cwd=oracle, check=True, capture_output=True, text=True)
    expected = json.loads((oracle / "t3sls_out.json").read_text())
    assert len(observed) == len(expected) == 2
    for (n, b, se), (name, ref) in zip(observed, expected.items()):
        assert n == ref["N"]
        ref_b, ref_se = np.array([row[2:] for row in ref["coefs"]]).T
        print(f"{name}: {len(b)} pairs, max absolute/relative coefficient difference "
              f"{max(abs(b - ref_b)):.3g}/{max(abs((b - ref_b) / ref_b)):.3g}, "
              f"SE difference {max(abs(se - ref_se)):.3g}/{max(abs((se - ref_se) / ref_se)):.3g}")
        np.testing.assert_allclose(b, ref_b, rtol=1e-8, atol=0)
        np.testing.assert_allclose(se, ref_se, rtol=1e-8, atol=0)


def _run(tmp_path, text):
    script = tmp_path / "model.do"
    transcript = tmp_path / "model.log"
    script.write_text(text)
    result = subprocess.run([sys.executable, "-s", "-m", "ose", "run", str(script),
                             "--cwd", str(tmp_path), "--transcript", str(transcript)],
                            env=dict(os.environ, PYTHONPATH=str(ROOT / "engine")),
                            capture_output=True, text=True, check=False)
    return result, transcript.read_text()


@pytest.mark.parametrize("command", [
    f"ireg3 {SYSTEM}",
    *(f"reg3 {SYSTEM}, {option}" for option in (
        "ireg3", "small", "dfk", "constraints(1)", "2sls", "ols", "sure",
        "mvreg", "endog(y1)", "exog(x1)", "inst(x1 x2)", "allexog",
    )),
    *(f"reg3 {SYSTEM} [{weight}=x1]" for weight in ("aw", "fw", "iw", "pw")),
])
def test_reg3_refuses_out_of_scope_modes(tmp_path, command):
    result, transcript = _run(tmp_path, f"capture {command}\n")
    assert result.returncode == 2, result.stderr
    assert TITLE not in transcript
    assert transcript.strip().splitlines()[-1] == f"** ose: unsupported: {command.split()[0]}"


@pytest.mark.parametrize("command", [
    "test x1", "predict fitted", "lincom x1", "testparm x1", "margins",
    "estimates store model", "eststo model", "esttab using model.rtf", "display _b[x1]",
])
def test_reg3_postestimation_refuses_and_does_not_reuse_previous_fit(tmp_path, command):
    result, transcript = _run(tmp_path, DATA + f"regress y1 x1\nreg3 {SYSTEM}\ncapture {command}\n")
    assert result.returncode == 2, result.stderr
    assert transcript.count(TITLE) == 1
    assert "post-estimation after reg3" in transcript


def test_reg3_refuses_ambiguous_wald_rank_before_printing(tmp_path):
    data = DATA.replace("gen double x1 = mod(_n, 7)", "gen double x1 = mod(_n, 7) * 1e10")
    data = data.replace("2*x1", "2e-10*x1").replace("- x1", "- 1e-10*x1")
    result, transcript = _run(tmp_path, data + f"reg3 {SYSTEM}\n")
    assert result.returncode == 2, result.stderr
    assert "Wald degrees of freedom" in transcript
    assert TITLE not in transcript
