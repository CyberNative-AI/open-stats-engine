"""A case whose engine run hits a full disk is not a measurement: the harness stops with exit 5 and writes no score.

The disk is real: /dev/full answers every write with ENOSPC. A do-file saves (or logs) to a name that links there.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "harness"
ENGINE = HARNESS.parent / "engine"
sys.path.insert(0, str(HARNESS))
import cases as C  # noqa: E402
import run as R  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full (Linux)")

CASE = {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "a.do", "files": [], "expected_log": {"file_id": 2}}
LINE = "ose: engine storage failure (ENOSPC)"
FULL_SAVE = "clear\nset obs 3\ngen x = _n\nsave full.dta, replace\ndisplay 2\n"
FULL_LOG = "log using full.log, text replace\ndisplay 1\nlog close\n"
EXPECTED = ". display 1+1\n2\n"


def workspace(tmp_path, body):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.do").write_text(body)
    for name in ("full.dta", "full.log"):
        (ws / name).symlink_to("/dev/full")
    return ws


def untimed(text):
    return re.sub(r"\d\d:\d\d:\d\d", "hh:mm:ss", text)  # a log's opened/closed clock


def engine(ws, environ):
    env = {k: v for k, v in os.environ.items() if k != "OSE_REPORT_STORAGE_FAILURE"}
    env.update(environ, PYTHONPATH=str(ENGINE))
    return subprocess.run([sys.executable, "-s", "-m", "ose", "run", str(ws / "a.do"), "--cwd", str(ws),
                           "--transcript", str(ws.parent / "t.log")], env=env, cwd=ENGINE, capture_output=True,
                          text=True, timeout=120)


@pytest.mark.parametrize("body", [FULL_SAVE, FULL_LOG], ids=["save", "log"])
def test_engine_names_the_storage_failure_only_when_the_harness_asks(tmp_path, body):
    ws = workspace(tmp_path, body)
    asked = engine(ws, {"OSE_REPORT_STORAGE_FAILURE": "1"})
    transcript_asked = untimed((tmp_path / "t.log").read_text())
    plain = engine(ws, {})
    assert asked.returncode == plain.returncode == 3
    assert LINE in asked.stderr.splitlines()
    assert LINE not in plain.stderr  # a reader's own run prints what it printed before
    assert untimed((tmp_path / "t.log").read_text()) == transcript_asked  # the transcript is the same either way


def test_engine_says_nothing_for_an_ordinary_error(tmp_path):
    ws = workspace(tmp_path, f'display "{LINE}"\nuse no-such-file.dta\n')
    r = engine(ws, {"OSE_REPORT_STORAGE_FAILURE": "1"})
    assert r.returncode == 1 and LINE not in r.stderr.splitlines()


@pytest.fixture
def case_on(tmp_path, monkeypatch):
    def make(body):
        ws = workspace(tmp_path, body)
        monkeypatch.setattr(C, "workspace", lambda case, d: os.makedirs(d, exist_ok=True) or str(ws))
        monkeypatch.setattr(C, "expected_text", lambda case: EXPECTED)
        monkeypatch.setattr(R, "PY", sys.executable)
        work = tmp_path / "work"
        work.mkdir(exist_ok=True)
        return work
    return make


def test_run_case_raises_on_engine_storage_failure(case_on):
    work = case_on(FULL_SAVE)
    with pytest.raises(R.EngineStorageFailure, match=r"^c1: ose: engine storage failure \(ENOSPC\)$"):
        R.run_case(dict(CASE), str(work))


def test_printed_storage_text_is_still_a_measured_result(case_on):
    # The same words written by the do-file go to the transcript, not to the engine's stderr: the case is scored.
    work = case_on(f'display "{LINE}"\nuse no-such-file.dta\n')
    r = R.run_case(dict(CASE), str(work))
    assert r["status"] == "error" and r["exit"] == 1


def test_set_with_a_storage_failure_exits_5_and_writes_no_score(tmp_path, monkeypatch, case_on, capsys):
    case_on(FULL_SAVE)
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    (root / "tests" / "cases" / "t" / "c1.json").write_text(json.dumps(CASE))
    (root / "engine").symlink_to(ENGINE)
    monkeypatch.setattr(R, "ROOT", str(root))
    out = tmp_path / "out"
    out.mkdir()
    (out / "score.json").write_text('{"score": 1.0}')  # an earlier run's report
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--out", str(out)])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == R.ENGINE_STORAGE_FAILURE == 5
    cap = capsys.readouterr()
    assert cap.out == ""
    assert f"The score was not saved: c1: {LINE}. Free space or choose another output folder, then rerun." in cap.err
    assert not (out / "score.json").exists() and not (out / "results.json").exists()
