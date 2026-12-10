"""The CI example (docs/examples/ci-exit-status) must withhold a release when one do-file stops early.

Exit 0 is a clean exit, which a bare `exit` in mid-file also gives; PASS needs the completion line too.

Runs the recipe cut out of the example's README, unchanged, on a copy of the folder.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "docs" / "examples" / "ci-exit-status"
SHELLS = [s for s in ("dash", "bash") if shutil.which(s)]

pytestmark = pytest.mark.skipif(not (SHELLS and shutil.which("sha256sum")),
                                reason="needs a POSIX sh and sha256sum")


def _recipe():
    guide = (EX / "README.md").read_text()
    block = guide.split("<!-- recipe:start -->", 1)[1].split("<!-- recipe:end -->", 1)[0]
    return block.split("```sh\n", 1)[1].split("```", 1)[0]


def _run(tmp_path, shell, errexit=False, ex=None):
    copy = tmp_path / "example"
    shutil.copytree(EX, copy)
    (tmp_path / "recipe.sh").write_text(_recipe())
    env = {"PATH": "/usr/bin:/bin", "SRC": str(ROOT), "PY": sys.executable,
           "EX": str(ex if ex is not None else copy)}
    cmd = [shell] + (["-e"] if errexit else []) + [str(tmp_path / "recipe.sh")]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    return p, copy / "out"


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("errexit", [False, True])
def test_partial_run_is_withheld(tmp_path, shell, errexit):
    p, out = _run(tmp_path, shell, errexit)
    assert p.returncode == 1, p.stdout + p.stderr
    lines = p.stdout.splitlines()
    assert any(l.startswith("PASS supported exit=0 ") for l in lines), p.stdout
    assert any(l.startswith("EARLY_EXIT early exit=0 ") for l in lines), p.stdout
    assert any(l.startswith("INCOMPLETE partial exit=2 ") for l in lines), p.stdout
    assert "WITHHELD: 2 of 3 jobs did not PASS" in lines
    assert lines[-1] == "caller exit=1"
    assert (out / "RESULT").read_text() == "WITHHELD\n"
    partial = (out / "partial.transcript.log").read_text()
    assert partial.rstrip("\n").endswith("** ose: unsupported: shell")
    assert "never run" not in partial
    early = (out / "early.transcript.log").read_text()
    assert ". exit" in early and "ci-done early" not in early
    res = dict(l.split("=", 1) for l in (out / "early.result.txt").read_text().splitlines())
    assert (res["verdict"], res["exit"], res["done_line"]) == ("EARLY_EXIT", "0", "ci-done early")
    res = dict(l.split("=", 1) for l in (out / "supported.result.txt").read_text().splitlines())
    assert (res["verdict"], res["exit"], res["transcript"]) == (
        "PASS", "0", str(out / "supported.transcript.log"))


@pytest.mark.parametrize("shell", SHELLS)
def test_gate_classifies_missing_dofile_and_requires_done_line(tmp_path, shell):
    gate = EX / "ci_gate.sh"
    env = {"PATH": "/usr/bin:/bin", "OSE_SRC": str(ROOT), "OSE_PYTHON": sys.executable}
    p = subprocess.run([shell, str(gate), "gone", str(tmp_path / "no-such.do"), str(tmp_path), str(tmp_path / "out"),
                        "ci-done gone"], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0
    assert p.stdout.startswith("FAIL gone exit=1 "), p.stdout
    res = dict(l.split("=", 1) for l in (tmp_path / "out" / "gone.result.txt").read_text().splitlines())
    assert "could not find or open the do-file" in res["why"]
    # The completion line is required: without it the gate refuses to run.
    p = subprocess.run([shell, str(gate), "x", str(tmp_path / "x.do"), str(tmp_path), str(tmp_path / "out")],
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 64 and p.stdout.startswith("INFRA usage:")


def test_missing_example_folder_returns_125(tmp_path):
    p, _ = _run(tmp_path, SHELLS[0], ex=tmp_path / "no-such-folder")
    assert p.returncode == 125
    assert p.stdout.splitlines()[-1] == "caller exit=125"
