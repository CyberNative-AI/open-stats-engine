"""An opt-in case is left out of a set run, downloads nothing, and runs when named with --case.

Invented case ids and invented reasons only. The network is denied for every test: urlopen and socket.connect
record the request and fail, so "no request" is an observed count of zero, not an assumption.
"""
import json
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "engine"))

import cases as C  # noqa: E402
import history as H  # noqa: E402
import run as R  # noqa: E402

REASON = "invented: the files need a licence of their own"


def _case(cid, **source):
    return {"id": cid, "source": {"doi": f"doi:invented/{cid}", **source}, "dofile": "a.do",
            "files": [{"path": "a.do", "file_id": 4001, "sha256": "0" * 64}],
            "expected_log": {"file_id": 4002}}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A set `t` of three invented cases (two plain, one opt-in); returns the recorder of every network attempt."""
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    for c in (_case("inv-plain-a"), _case("inv-opt", fetch="opt-in", fetch_reason=REASON), _case("inv-plain-b")):
        (root / "tests" / "cases" / "t" / f"{c['id']}.json").write_text(json.dumps(c))
    requests = []

    def deny_urlopen(req, *args, **kwargs):
        requests.append(("urlopen", req.full_url))
        raise urllib.error.URLError("network denied")

    def deny_connect(self, address):
        requests.append(("connect", address))
        raise OSError("network denied")

    monkeypatch.setattr(urllib.request, "urlopen", deny_urlopen)
    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    monkeypatch.setattr(C, "CACHE", str(tmp_path / "empty-cache"))
    monkeypatch.setattr(R, "ROOT", str(root))
    monkeypatch.chdir(tmp_path)
    return requests


def _argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--out", "out", *args])


def _exit_code(monkeypatch, *args):
    _argv(monkeypatch, *args)
    with pytest.raises(SystemExit) as e:
        R.main()
    return e.value.code


def _stub_run_case(monkeypatch):
    """The plain cases need no engine here: a not_started record stands in for the replay."""
    ran = []

    def run_case(case, work):
        ran.append(case["id"])
        return R.unscored(case, "not_started", "engine not started (stub)", 0.0)
    monkeypatch.setattr(R, "run_case", run_case)
    return ran


def _read(tmp_path, name):
    return json.loads((tmp_path / "out" / name).read_text())


def test_set_run_skips_the_opt_in_case_and_makes_no_request(tree, monkeypatch, capsys):
    ran = _stub_run_case(monkeypatch)
    assert _exit_code(monkeypatch) == 1      # 1 comes from the two stubbed plain cases, not from the skip
    assert ran == ["inv-plain-a", "inv-plain-b"]
    assert tree == []                        # no urlopen and no socket connect, for any file of any case
    err = capsys.readouterr().err
    assert f"skipped inv-opt: {REASON}; run it with --case inv-opt\n" in err
    assert err.count("skipped ") == 1        # one line, for the one opt-in case only
    assert "2 of 2 cases not run" in err     # the skipped case is not counted as not run


def test_set_run_that_only_skips_downloads_nothing_and_exits_zero(tree, monkeypatch, capsys, tmp_path):
    for name in ("inv-plain-a", "inv-plain-b"):
        (tmp_path / "tree" / "tests" / "cases" / "t" / f"{name}.json").unlink()
    _argv(monkeypatch)
    R.main()                                 # no SystemExit: nothing failed and nothing was not run
    assert tree == []
    assert f"skipped inv-opt: {REASON}; run it with --case inv-opt" in capsys.readouterr().err
    assert _read(tmp_path, "results.json") == [
        {"id": "inv-opt", "package": "doi:invented/inv-opt", "status": "skipped_opt_in", "reason": REASON}]
    score = _read(tmp_path, "score.json")
    assert score["cases"] == 0 and score["skipped_opt_in"] == ["inv-opt"]
    assert "not_started" not in score and "fetch_failed" not in score


def test_skipped_case_is_listed_outside_the_score(tree, monkeypatch, tmp_path):
    _stub_run_case(monkeypatch)
    _exit_code(monkeypatch)
    by_id = {r["id"]: r for r in _read(tmp_path, "results.json")}
    assert by_id["inv-opt"]["status"] == "skipped_opt_in" and by_id["inv-opt"]["reason"] == REASON
    score = _read(tmp_path, "score.json")
    assert score["skipped_opt_in"] == ["inv-opt"]
    assert score["not_started"] == ["inv-plain-a", "inv-plain-b"]    # the skipped case is not among the not-run
    assert "fetch_failed" not in score and "staging_refused" not in score


def test_named_with_case_the_opt_in_case_runs_and_asks_for_its_files(tree, monkeypatch, capsys, tmp_path):
    assert _exit_code(monkeypatch, "--case", "inv-opt") == 1     # its fetch fails: the network is denied
    assert tree and all(kind == "urlopen" and "4001" in what for kind, what in tree)   # its own files were asked for
    assert "skipped" not in capsys.readouterr().err
    assert [(r["id"], r["status"]) for r in _read(tmp_path, "results.json")] == [("inv-opt", "fetch_failed")]
    assert "skipped_opt_in" not in _read(tmp_path, "score.json")


@pytest.mark.parametrize("source", [
    {"fetch": "opt_in", "fetch_reason": REASON},        # a misspelt value must not fall back to downloading
    {"fetch": "opt-in"},                                 # no reason: the stderr line would say nothing
    {"fetch": "opt-in", "fetch_reason": "  "},
    {"fetch": "opt-in", "fetch_reason": "two\nlines"},
    {"fetch": None, "fetch_reason": REASON},
])
def test_a_malformed_fetch_marker_refuses_the_set_before_any_request(tree, monkeypatch, capsys, tmp_path, source):
    (tmp_path / "tree" / "tests" / "cases" / "t" / "inv-opt.json").write_text(json.dumps(_case("inv-opt", **source)))
    assert _exit_code(monkeypatch) == 2
    assert tree == []
    assert "inv-opt: source.fetch must be" in capsys.readouterr().err
    assert not (tmp_path / "out" / "score.json").exists()


def test_opt_in_helper():
    assert C.opt_in({"id": "x", "source": {}}) is None
    assert C.opt_in({"id": "x", "source": {"fetch": "opt-in", "fetch_reason": " why "}}) == "why"


def test_the_two_shipped_r7ryiv_cases_are_the_only_opt_in_open_cases():
    marked = {}
    for p in sorted((ROOT / "tests" / "cases" / "open").glob("*.json")):
        reason = C.opt_in(C.load(p))
        if reason:
            marked[p.stem] = reason
    assert sorted(marked) == ["dv-R7RYIV-table6and7", "dv-R7RYIV-table_appendix5and6"]
    assert all(len(r) > 20 for r in marked.values())     # each says why in a sentence


def test_daily_labels_come_from_the_skipped_records():
    records = [{"id": "inv-opt-b", "status": "skipped_opt_in", "reason": "r"},
               {"id": "plain", "status": "not_started"},
               {"id": "inv-opt-a", "status": "skipped_opt_in", "reason": "r"}]
    score = H.label({"set": "open", "cases": 46}, records, "an invented note")
    assert score == {"set": "open", "cases": 46, "excluded_cases": ["inv-opt-a", "inv-opt-b"],
                     "coverage_change": "an invented note"}
    assert H.label({"cases": 3}, [{"id": "p", "status": "not_started"}], "n") == {"cases": 3}   # none skipped: no labels


def test_history_cli_labels_a_score_and_prints_the_history_line(tmp_path):
    score, results = tmp_path / "score.json", tmp_path / "results.json"
    score.write_text(json.dumps({"set": "open", "cases": 2, "first_failure_by_command": {"a": 1}}))
    results.write_text(json.dumps([{"id": "inv-x", "status": "skipped_opt_in", "reason": "r"}]))

    def history(*args):
        return subprocess.run([sys.executable, "-I", str(ROOT / "harness" / "history.py"), *args],
                              capture_output=True, text=True, check=True).stdout
    history("label", str(score), str(results), "an invented note")
    assert json.loads(score.read_text())["excluded_cases"] == ["inv-x"]
    line = json.loads(history(str(score), "none"))
    assert line["commit"] == "none" and line["excluded_cases"] == ["inv-x"]
    assert line["coverage_change"] == "an invented note"
    assert "first_failure_by_command" not in line


DAILY = ROOT / "harness" / "daily.sh"


@pytest.mark.skipif(not DAILY.exists(), reason="the daily job script is host-specific and not in the public tree")
def test_daily_runs_a_plain_set_open_and_labels_from_results():
    text = DAILY.read_text()
    assert "run.py\" --set open --out" in text
    assert "include-opt-in" not in text and "--case" not in text and "caseset" not in text
    assert 'history.py" label "$OUT/score.json" "$OUT/results.json"' in text and "individual licensing" in text
