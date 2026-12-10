"""Exercise the Figure A2 frame lifecycle with invented data through do-file entry points."""

import io
import os
from pathlib import Path
import subprocess
import sys

import pytest

ENGINE = Path(__file__).resolve().parents[2] / "engine"
sys.path.insert(0, str(ENGINE))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


SETUP = """\
quietly input id
3
1
2
end
tempfile scratch
tempname handle
postfile `handle' str8 label double score using `scratch'
post `handle' ("second") (20)
post `handle' ("first") (10)
postclose `handle'
"""
OUTER = """\
display "outer " _N " rows: " id[1] ", " id[2] ", " id[3]
"""
LOAD = """\
use `scratch', clear
display "inner " _N " rows: " label[1] ", " label[2]
sort score
display "inner " _N " rows: " label[1] ", " label[2]
"""
READ_BACK = 'frame scratch {\ndisplay "saved scores: " score[1] ", " score[2]\n}\n'
OUTER_ROWS = "\nouter 3 rows: 3, 1, 2\n"


def cli(work, script):
    script_path = work / "probe.do"
    script_path.write_text(script)
    env = dict(os.environ, PYTHONPATH=str(ENGINE), TMPDIR=str(work))
    return subprocess.run([sys.executable, "-B", "-m", "ose", "run", str(script_path)],
                          cwd=work, env=env, capture_output=True, text=True)


def test_cli_create_use_and_drop(tmp_path):
    result = cli(tmp_path, SETUP + "frame create scratch\n" + OUTER +
                 "frame scratch {\n" + LOAD + "}\n" + OUTER + READ_BACK +
                 "frame drop scratch\n" + OUTER +
                 'frame create scratch\nframe scratch {\ndisplay "new frame rows: " _N\n}\n'
                 "frame drop scratch\n" + OUTER)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.count(OUTER_ROWS) == 4
    assert "\ninner 2 rows: second, first\n" in result.stdout
    assert "\ninner 2 rows: first, second\n" in result.stdout
    assert "\nsaved scores: 10, 20\n" in result.stdout
    assert "\nnew frame rows: 0\n" in result.stdout


def test_cli_unsupported_stops_at_inner_command(tmp_path):
    result = cli(tmp_path, SETUP + "frame create scratch\nframe scratch {\n" + LOAD +
                 "graph frame_test_unsupported\n}\nframe drop scratch\n")
    assert result.returncode == 2
    assert "** ose: unsupported: graph" in result.stdout
    assert "unsupported: graph frame_test_unsupported" in result.stderr


def test_unsupported_restores_same_caller_and_keeps_inner_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    script = tmp_path / "probe.do"
    script.write_text(SETUP)
    interpreter = Interp(cwd=str(tmp_path), out=io.StringIO())
    interpreter.run_file(script)
    caller = interpreter.ds
    previous_epoch = caller.row_epoch

    script.write_text("frame create scratch\nframe scratch {\n" + LOAD + "graph frame_test_unsupported\n}\n")
    with pytest.raises(Unsupported, match="graph frame_test_unsupported") as refused:
        interpreter.run_file(script)
    assert refused.value.cmd == "graph"
    assert interpreter.ds is caller
    assert caller.changed and caller.row_epoch == previous_epoch

    script.write_text(OUTER + READ_BACK + "frame drop scratch\n" + OUTER)
    interpreter.run_file(script)
    assert interpreter.ds is caller
    assert caller.var("id").data.tolist() == [3, 1, 2]
    assert "\nsaved scores: 10, 20\n" in interpreter.transcript.getvalue()


def test_captured_inner_error_restores_caller_before_next_command(tmp_path):
    result = cli(tmp_path, SETUP + "frame create scratch\ncapture {\nframe scratch {\n" + LOAD +
                 "use no_such_dataset, clear\nreplace score = -1\n}\n}\n"
                 'display "captured error: " _rc\n' + OUTER + READ_BACK + "frame drop scratch\n" + OUTER)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "\ncaptured error: 601\n" in result.stdout
    assert result.stdout.count(OUTER_ROWS) == 2
    assert "\nsaved scores: 10, 20\n" in result.stdout


@pytest.mark.parametrize("command", ["preserve", "restore", "clear all", "set varabbrev off"])
def test_reject_unscoped_state_changes_without_mutating_caller(tmp_path, command):
    script = tmp_path / "probe.do"
    script.write_text("quietly input id\n3\n1\n2\nend\nframe create scratch\n")
    interpreter = Interp(cwd=str(tmp_path), out=io.StringIO())
    interpreter.run_file(script)
    caller = interpreter.ds

    script.write_text(f"frame scratch {{\n{command}\n}}\n")
    with pytest.raises(Unsupported, match="inside a frame block"):
        interpreter.run_file(script)
    assert interpreter.ds is caller
    assert caller.var("id").data.tolist() == [3, 1, 2]
    assert interpreter.preserved is None
    assert interpreter.settings["varabbrev"] == "on"


def test_clear_all_drops_named_frames(tmp_path):
    result = cli(tmp_path, "frame create scratch\nclear all\nframe create scratch\nframe drop scratch\n")
    assert result.returncode == 0, (result.stdout, result.stderr)


def test_do_file_frame_block_echoes_line_by_line_with_output_between(tmp_path):
    # Logs echo `frame name {` blocks like if/else blocks: each line with '. ' and its
    # indent, output right after the line that printed it, no numbers.
    result = cli(tmp_path, SETUP + "frame create scratch\nframe scratch {\n"
                 "    use `scratch', clear\n    display \"in \" _N\n    display \"again\"\n}\n"
                 "frame drop scratch\n")
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert (". frame scratch {\n.     use `scratch', clear\n.     display \"in \" _N\nin 2\n"
            ".     display \"again\"\nagain\n. }\n") in result.stdout


def test_frame_block_in_untaken_branch_echoes_without_running(tmp_path):
    result = cli(tmp_path, SETUP + "frame create scratch\nif 0 {\nframe scratch {\n"
                 "display \"ran\"\n}\n}\n" + OUTER + "frame drop scratch\n")
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert ". frame scratch {\n. display \"ran\"\n. }\n. }\n" in result.stdout
    assert "\nran\n" not in result.stdout
    assert OUTER_ROWS in result.stdout


def test_frame_block_in_loop_body_runs_on_the_frame(tmp_path):
    result = cli(tmp_path, SETUP + "frame create scratch\nforvalues i = 1/2 {\nframe scratch {\n"
                 "display \"rows \" _N\n}\n}\n" + OUTER + "frame drop scratch\n")
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.splitlines().count("rows 0") == 2
    assert "  2. frame scratch {\n" in result.stdout
    assert OUTER_ROWS in result.stdout
