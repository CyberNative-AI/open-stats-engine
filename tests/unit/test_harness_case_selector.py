"""`harness/run.py --case ID`: an id that selects no case is an error, never a zero-case success."""
import json
import os
import subprocess
import sys

import pytest

HARNESS = os.path.join(os.path.dirname(__file__), "..", "..", "harness")
sys.path.insert(0, HARNESS)
import run as R  # noqa: E402

OPEN_IDS = sorted(f[:-5] for f in os.listdir(os.path.join(HARNESS, "..", "tests", "cases", "open")) if f.endswith(".json"))


def _cli(tmp_path, *args):
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, "-B", os.path.join(HARNESS, "run.py"), "--out", str(out), *args],
                       capture_output=True, text=True, timeout=120)
    return p, out


@pytest.mark.parametrize("bad", ["no-such-case", "", " ", OPEN_IDS[0] + ".json", OPEN_IDS[0].upper(), OPEN_IDS[0] + " "])
def test_unmatched_case_exits_nonzero_and_names_it(tmp_path, bad):
    p, out = _cli(tmp_path, "--set", "open", "--case", bad)
    assert p.returncode == 2
    assert "unknown case ID" in p.stderr and repr(bad) in p.stderr
    assert not (out / "score.json").exists() and not (out / "results.json").exists()


def test_unmatched_case_suggests_the_close_ids(tmp_path):
    p, _ = _cli(tmp_path, "--set", "open", "--case", OPEN_IDS[0][:-1])
    assert p.returncode == 2
    assert "Close IDs:" in p.stderr and OPEN_IDS[0] in p.stderr


def test_unknown_set_with_a_case_is_an_error(tmp_path):
    p, _ = _cli(tmp_path, "--set", "no-such-set", "--case", "x")
    assert p.returncode == 2 and "unknown case ID" in p.stderr


@pytest.fixture
def stub(monkeypatch):
    ran = []

    def fake(case, work, timeout=600):
        ran.append(case["id"])
        return {"id": case["id"], "package": "p", "status": "x", "exit": 0, "commands": [],
                "summary": {"commands": 1, "matched": 1}}
    monkeypatch.setattr(R, "run_case", fake)
    monkeypatch.setattr(R, "bootstrap", lambda results: [0, 0])
    return ran


def test_valid_case_runs_exactly_that_case(stub, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "open", "--case", OPEN_IDS[1], "--out", str(tmp_path / "o")])
    R.main()
    assert stub == [OPEN_IDS[1]]
    assert json.load(open(tmp_path / "o" / "score.json"))["cases"] == 1


def _opt_in_ids():
    d = os.path.join(HARNESS, "..", "tests", "cases", "open")
    return sorted(i for i in OPEN_IDS if json.load(open(os.path.join(d, i + ".json"))).get("source", {}).get("fetch") == "opt-in")


def test_unrestricted_run_still_runs_every_case(stub, tmp_path, monkeypatch):
    # every open case except the opt-in ones, which run only when named with --case
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "open", "--out", str(tmp_path / "o")])
    R.main()
    want = [i for i in OPEN_IDS if i not in _opt_in_ids()]
    assert stub == want
    assert json.load(open(tmp_path / "o" / "score.json"))["cases"] == len(want)
