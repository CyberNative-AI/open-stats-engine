"""A case whose staging is refused is listed in score.json, not run and not scored; the rest of the set still runs.

Invented inputs only. Without the staging_refused status a StagingRefused raised by one case would stop the set run
and leave no score for the others.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "engine"))

import cases as C  # noqa: E402
import run as R  # noqa: E402

LOOP = b'foreach k in 1 2 {\n  use "in.dta", clear\n  save "in.dta", replace\n}\n'


def _cache(tmp_path, monkeypatch, payloads):
    cache = tmp_path / "cache" / "dataverse"
    cache.mkdir(parents=True)
    monkeypatch.setattr(C, "CACHE", str(tmp_path / "cache"))
    files = []
    for fid, (name, payload) in enumerate(payloads, 1):
        p = cache / str(fid)
        p.write_bytes(payload)
        os.chmod(p, 0o600)
        files.append({"path": name, "file_id": fid, "sha256": hashlib.sha256(payload).hexdigest()})
    return files


def test_run_case_lists_a_refused_case_without_running_or_scoring_it(tmp_path, monkeypatch):
    files = _cache(tmp_path, monkeypatch, [("main.do", LOOP), ("in.dta", b"an invented deposit")])
    case = {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "main.do", "files": files,
            "expected_log": {"file_id": 1}}
    work = tmp_path / "work"
    work.mkdir()
    r = R.run_case(case, str(work))
    assert r["status"] == "staging_refused" and r["exit"] is None and r["commands"] == []
    assert r["stderr"] == "inputs not staged: staging refused for in.dta: it is written and read, and a statement " \
        "naming it is in a loop, block, program or nested do-file, or on a line the do-file reader does not settle " \
        "(do-file lines 2, 3)"
    assert "staging_refused" in R.UNSCORED
    assert os.listdir(work / "c1") == []      # refused before anything was staged
    json.dumps(r)


def test_a_refused_case_does_not_stop_the_set(tmp_path, monkeypatch, capsys):
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    for cid in ("c1", "c2"):
        (root / "tests" / "cases" / "t" / f"{cid}.json").write_text(json.dumps(
            {"id": cid, "source": {"doi": "doi:x"}, "dofile": "a.do", "files": [], "expected_log": {"file_id": 1}}))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.do").write_text("display 1\n")

    def workspace(case, d):
        if case["id"] == "c1":
            raise C.staging.StagingRefused("in.dta", [2, 3], "an invented reason")
        os.makedirs(d, exist_ok=True)
        return str(ws)
    monkeypatch.setattr(R, "ROOT", str(root))
    monkeypatch.setattr(C, "workspace", workspace)
    monkeypatch.setattr(C, "expected_text", lambda case: ". display 1\n1\n")
    monkeypatch.chdir(tmp_path)
    # c2 goes on to the engine launch; an unstartable Python keeps the test from running a real engine.
    py, source = R.engine_python({"OSE_PYTHON": "no-such-folder/python"})
    monkeypatch.setattr(R, "PY", py)
    monkeypatch.setattr(R, "PY_SOURCE", source)
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--out", "out"])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 1
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert [(r["id"], r["status"]) for r in results] == [("c1", "staging_refused"), ("c2", "not_started")]
    score = json.loads((tmp_path / "out" / "score.json").read_text())
    assert score["staging_refused"] == ["c1"] and score["not_started"] == ["c2"] and "fetch_failed" not in score
    err = capsys.readouterr().err
    assert "c1: inputs not staged: staging refused for in.dta: an invented reason (do-file lines 2, 3)" in err
    assert "2 of 2 cases not run (inputs not staged, 1 engine not started); the score covers the other 0." in err
