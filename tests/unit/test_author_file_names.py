"""Run generated do-files with portable input and output names."""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.__main__ import main  # noqa: E402
from ose.errors import StataError  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.web import run_with_outputs  # noqa: E402


def test_relative_backslashes_and_default_suffix(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.exec_line('mkdir "input.v2"')
    it.exec_line("set obs 1")
    it.exec_line("gen signal = 4")
    it.exec_line(r'save "input.v2\Run Sheet"')
    it.exec_line("clear")
    it.exec_line(r'use "input.v2\Run Sheet"')
    assert (tmp_path / "input.v2" / "Run Sheet.dta").is_file()
    assert list(it.ds.find("signal").data) == [4]


def test_browser_reads_shipped_names_and_preserves_echo(tmp_path):
    it = Interp(cwd=str(tmp_path))
    it.exec_line("set obs 1")
    it.exec_line("gen signal = 8")
    it.exec_line('save "Run Sheet.dta"')
    dofile = r'use "SAMPLES\run sheet.DTA"' + "\nsummarize signal\n"
    data = (tmp_path / "Run Sheet.dta").read_bytes()

    transcript, _, _, code = run_with_outputs(dofile, {"samples/Run Sheet.dta": data})
    assert code == 0, transcript
    assert ". " + dofile.splitlines()[0] + "\n" in transcript
    assert "signal |" in transcript


def test_nested_do_and_cd_use_case_fallback(tmp_path):
    samples = tmp_path / "Samples"
    samples.mkdir()
    (samples / "Recipe.do").write_text("gen signal = 9\n", encoding="utf-8")
    it = Interp(cwd=str(tmp_path))
    it.exec_line("set obs 1")
    it.exec_line(r'do "samples\recipe"')
    it.exec_line("cd samples")
    assert list(it.ds.find("signal").data) == [9]
    assert Path(it.cwd) == samples


def test_append_and_merge_resolve_author_names(tmp_path):
    inputs = tmp_path / "Inputs"
    inputs.mkdir()
    it = Interp(cwd=str(tmp_path))
    it.exec_line("set obs 1")
    it.exec_line("gen id = 1")
    it.exec_line("gen signal = 6")
    it.exec_line('save "Inputs/Second.dta"')
    it.exec_line("drop signal")

    it.exec_line(r'merge 1:1 id using "inputs\second", nogenerate')
    assert list(it.ds.find("signal").data) == [6]
    it.exec_line(r'append using "INPUTS\Second.DTA"')
    assert list(it.ds.find("signal").data) == [6, 6]


def test_exact_entry_wins_and_ambiguous_fallback_lists_both(tmp_path):
    upper = tmp_path / "READINGS.do"
    lower = tmp_path / "Readings.do"
    upper.write_text("display 14\n", encoding="utf-8")
    if lower.exists():
        pytest.skip("filesystem does not support case-distinct names")
    lower.write_text("display 27\n", encoding="utf-8")
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)

    it.exec_line("do Readings")
    assert "27\n" in out.getvalue()
    with pytest.raises(StataError) as error:
        it.exec_line("do readings")
    assert "ambiguous" in str(error.value)
    assert upper.name in str(error.value) and lower.name in str(error.value)


def test_missing_input_keeps_existing_error(tmp_path):
    it = Interp(cwd=str(tmp_path))
    with pytest.raises(StataError, match=r"file Absent[.]dta not found") as error:
        it.exec_line("use Absent")
    assert error.value.rc == 601


def test_log_writes_use_the_supplied_case(tmp_path):
    existing = tmp_path / "Existing"
    existing.mkdir()
    if (tmp_path / "existing").exists():
        pytest.skip("filesystem does not support case-distinct names")
    it = Interp(cwd=str(tmp_path))
    it.exec_line("mkdir existing")
    it.exec_line(r'log using "existing\Session.log"')
    it.exec_line("display 17")
    it.exec_line("log close")
    assert "17\n" in (tmp_path / "existing" / "Session.log").read_text()
    assert list(existing.iterdir()) == []


def test_graph_export_uses_a_relative_output_path(tmp_path):
    (tmp_path / "output.v2").mkdir()
    it = Interp(cwd=str(tmp_path))
    it.exec_line("set obs 4")
    it.exec_line("gen signal = _n")
    it.exec_line("histogram signal, bin(2)")
    it.exec_line(r'graph export "output.v2\Plot", as(svg)')
    assert '<svg' in (tmp_path / "output.v2" / "Plot.svg").read_text()


@pytest.mark.parametrize("capture", [False, True])
def test_missing_log_directory_is_a_program_error(tmp_path, capsys, capture):
    script = tmp_path / "input.do"
    command = 'log using "missing/session.log"'
    script.write_text(
        f"capture {command}\ndisplay _rc\n" if capture else f"{command}\n",
        encoding="utf-8",
    )
    code = main(["run", str(script), "--cwd", str(tmp_path)])
    transcript = capsys.readouterr().out

    assert code == (0 if capture else 1)
    assert "crash" not in transcript and "9999" not in transcript
    assert not (tmp_path / "missing").exists()
    if capture:
        assert "\n603\n" in transcript
    else:
        assert "** ose: error:" in transcript
        assert "missing/session.log" in transcript
