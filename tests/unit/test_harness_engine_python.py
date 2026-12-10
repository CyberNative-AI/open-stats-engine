"""The Python the engine runs on: named in every case record, a relative value read from the caller's folder, and an
engine that cannot be started recorded as a case, not raised as a traceback."""
import json
import os
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "harness"
sys.path.insert(0, str(HARNESS))
import cases as C  # noqa: E402
import run as R  # noqa: E402

CASE = {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "a.do", "files": [], "expected_log": {"file_id": 2}}


@pytest.fixture
def local_case(tmp_path, monkeypatch):
    """A case whose workspace is already on disk: one do-file, no download."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.do").write_text("display 1+1\n")
    monkeypatch.setattr(C, "workspace", lambda case, d: os.makedirs(d, exist_ok=True) or str(ws))
    monkeypatch.setattr(C, "expected_text", lambda case: ". display 1+1\n2\n")
    work = tmp_path / "work"
    work.mkdir()
    return work


def use(monkeypatch, environ):
    py, source = R.engine_python(environ)
    monkeypatch.setattr(R, "PY", py)
    monkeypatch.setattr(R, "PY_SOURCE", source)


def test_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert R.engine_python({}) == (sys.executable, "default")
    assert R.engine_python({"OSE_PYTHON": ""}) == (sys.executable, "default")
    assert R.engine_python({"OSE_PYTHON": ".venv/bin/python"}) == (str(tmp_path / ".venv/bin/python"), "OSE_PYTHON")
    assert R.engine_python({"OSE_PYTHON": "/opt/py/bin/python"}) == ("/opt/py/bin/python", "OSE_PYTHON")
    assert R.engine_python({"OSE_PYTHON": "python3"}) == ("python3", "OSE_PYTHON")  # PATH lookup, as before


def test_default_run_records_default(local_case, monkeypatch):
    use(monkeypatch, {})
    r = R.run_case(dict(CASE), str(local_case))
    assert r["status"] == "ok" and r["exit"] == 0 and r["engine_python"] == "default"
    assert r["summary"]["matched"] == r["summary"]["commands"] == 1


def test_relative_value_is_read_from_the_callers_folder(local_case, tmp_path, monkeypatch):
    caller = tmp_path / "caller"
    caller.mkdir()
    # The test's own environment under a relative name; correct from the caller's folder, wrong from engine/.
    (caller / "env").symlink_to(Path(sys.executable).parent.parent)
    monkeypatch.chdir(caller)
    use(monkeypatch, {"OSE_PYTHON": os.path.join("env", "bin", os.path.basename(sys.executable))})
    assert not os.path.exists(os.path.join(R.ROOT, "engine", "env"))
    r = R.run_case(dict(CASE), str(local_case))
    assert r["status"] == "ok" and r["engine_python"] == "OSE_PYTHON"


@pytest.mark.parametrize("make", ["missing", "not_executable", "directory"])
def test_unstartable_python_is_a_record_without_a_path(local_case, tmp_path, monkeypatch, make):
    target = tmp_path / "private-folder" / "python"
    target.parent.mkdir()
    if make == "not_executable":
        target.write_text("")
    elif make == "directory":
        target.mkdir()
    use(monkeypatch, {"OSE_PYTHON": str(target)})
    old = local_case / "c1.transcript.log"
    old.write_text("an earlier run's transcript")
    r = R.run_case(dict(CASE), str(local_case))
    assert r["status"] == "not_started" and r["exit"] is None and r["commands"] == []
    assert r["engine_python"] == "OSE_PYTHON" and r["summary"]["commands"] == 0
    assert r["stderr"].startswith("engine not started: OSE_PYTHON does not name a Python this harness can start (")
    assert "env -u OSE_PYTHON" in r["stderr"] and "\n" not in r["stderr"]
    assert "private-folder" not in json.dumps(r) and str(tmp_path) not in json.dumps(r)
    assert not old.exists() and os.listdir(local_case) == ["c1"]  # the workspace only: no stale transcript, no run folder


def test_set_with_an_unstartable_python_writes_its_report_and_exits_1(tmp_path, monkeypatch, capsys):
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    for cid in ("c1", "c2"):
        (root / "tests" / "cases" / "t" / f"{cid}.json").write_text(json.dumps(dict(CASE, id=cid)))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.do").write_text("display 1\n")
    monkeypatch.setattr(R, "ROOT", str(root))
    monkeypatch.setattr(C, "workspace", lambda case, d: os.makedirs(d, exist_ok=True) or str(ws))
    monkeypatch.setattr(C, "expected_text", lambda case: "")
    monkeypatch.chdir(tmp_path)
    use(monkeypatch, {"OSE_PYTHON": "no-such-folder/python"})
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--out", "out"])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 1
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert [(r["id"], r["status"], r["engine_python"]) for r in results] == [
        ("c1", "not_started", "OSE_PYTHON"), ("c2", "not_started", "OSE_PYTHON")]
    score = json.loads((tmp_path / "out" / "score.json").read_text())
    assert score["not_started"] == ["c1", "c2"] and score["cases"] == 0 and score["score"] is None
    assert "fetch_failed" not in score
    err = capsys.readouterr().err
    assert err.splitlines()[0] == R.OVERRIDE_NOTE
    assert err.count("engine not started: OSE_PYTHON") == 1  # once, not once per case
    assert "2 of 2 cases not run (engine not started)" in err and "Traceback" not in err


def test_default_run_prints_no_note(tmp_path, monkeypatch, capsys):
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    monkeypatch.setattr(R, "ROOT", str(root))
    use(monkeypatch, {})
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--out", str(tmp_path / "out")])
    R.main()
    assert "OSE_PYTHON" not in capsys.readouterr().err


def test_engine_error_output_names_folders_not_paths(monkeypatch):
    monkeypatch.setattr(R, "ROOT", "/u/reader/clones/ose")
    monkeypatch.setenv("HOME", "/u/reader")
    text = ('  File "/u/reader/clones/ose/engine/ose/distfns.py", line 8\n'
            "file /u/reader/clones/ose/out/work/c1/a.dta not found\n"
            "/u/reader/.venv/lib/x.py /u/readers/other /u/reader2 /usr/lib/python3/x.py\n")
    assert R.shareable(text, "/u/reader/clones/ose/out/work") == (
        '  File "<repo>/engine/ose/distfns.py", line 8\n'
        "file <work>/c1/a.dta not found\n"
        "~/.venv/lib/x.py /u/readers/other /u/reader2 /usr/lib/python3/x.py\n")
    monkeypatch.setenv("HOME", "/")
    assert R.shareable("/usr/lib/x", "/w") == "/usr/lib/x"
