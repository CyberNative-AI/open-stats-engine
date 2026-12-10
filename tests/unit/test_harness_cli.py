"""Case selection at the scoring CLI, with no archive downloads."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import run as R  # noqa: E402


@pytest.fixture
def harness(tmp_path, monkeypatch):
    for case_set, case_ids in (("open", ("first", "second")), ("open/blocks", ("block",))):
        case_dir = tmp_path / "tests" / "cases" / case_set
        case_dir.mkdir(parents=True, exist_ok=True)
        for case_id in case_ids:
            (case_dir / f"{case_id}.json").write_text(json.dumps({"id": case_id}))

    def run_case(case, work):
        return {"id": case["id"], "package": "example", "commands": [],
                "summary": {"matched": 1, "commands": 1}}

    monkeypatch.setattr(R, "ROOT", str(tmp_path))
    monkeypatch.setattr(R, "run_case", run_case)
    return tmp_path / "out"


@pytest.mark.parametrize("case_id", ["frst", "block", "", " ", "first.json", "FIRST", "first "])
def test_unknown_case_fails_before_writing_a_score(harness, monkeypatch, capsys, case_id):
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "open", "--case", case_id])

    with pytest.raises(SystemExit) as error:
        R.main()

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert f"unknown case ID {case_id!r} for --set 'open'" in captured.err
    assert "tests/cases/open" in captured.err
    assert captured.out == ""
    assert f"Nothing was written to {harness}." in captured.err
    assert "earlier run" not in captured.err
    assert not harness.exists()


@pytest.mark.parametrize("existing", [("results.json",), ("score.json",), ("results.json", "score.json")])
@pytest.mark.parametrize("case_id", ["frst", ""])
def test_unknown_case_leaves_an_earlier_report_and_says_so(harness, monkeypatch, capsys, case_id, existing):
    harness.mkdir()
    old = {name: f'[{{"id": "old-{name}"}}]'.encode() for name in existing}
    for name, data in old.items():
        (harness / name).write_bytes(data)
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "open", "--case", case_id, "--out", str(harness)])

    with pytest.raises(SystemExit) as error:
        R.main()

    assert error.value.code == 2
    err = capsys.readouterr().err
    assert f"Nothing was written to {harness}." in err
    assert f"The {' and '.join(existing)} there {'is' if len(existing) == 1 else 'are'} from an earlier run." in err
    assert {p.name: p.read_bytes() for p in harness.iterdir()} == old


@pytest.mark.parametrize(("args", "case_ids"), [
    (["--set", "open", "--case", "second"], ["second"]),
    (["--case", "first"], ["first"]),
    (["--set", "open/blocks", "--case", "block"], ["block"]),
    (["--set", "open"], ["first", "second"]),
    (["--set", "empty"], []),
])
def test_successful_selection_writes_selected_results(harness, monkeypatch, capsys, args, case_ids):
    monkeypatch.setattr(sys, "argv", ["run.py", *args])

    R.main()

    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out)["cases"] == len(case_ids)
    assert json.loads((harness / "score.json").read_text())["cases"] == len(case_ids)
    assert [row["id"] for row in json.loads((harness / "results.json").read_text())] == case_ids
