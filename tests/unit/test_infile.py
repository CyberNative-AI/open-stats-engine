"""Plain numeric infile against generated text files."""
import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import missing as M  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def test_infile_prints_only_the_observation_count(tmp_path):
    (tmp_path / "readings.txt").write_text("".join(f"{number}\n" for number in range(173)))
    output = io.StringIO()
    engine = Interp(cwd=str(tmp_path), out=output)
    engine.exec_line("set type double")
    engine.exec_line("infile reading using readings.txt")
    assert output.getvalue() == "(173 observations read)\n"
    assert engine.ds.find("reading").type == "float"
    assert engine.ds.find("reading").data.tolist() == list(range(173))


def test_infile_reads_numeric_fields_in_order_and_can_clear(tmp_path):
    (tmp_path / "field notes.txt").write_text("1.25, -2\n\n 3e1 .a\n 4\n.\n")
    engine = Interp(cwd=str(tmp_path), out=io.StringIO())
    engine.exec_line("set obs 1")
    engine.exec_line("generate prior = 7")
    with pytest.raises(Unsupported, match="without clear"):
        engine.exec_line('infile east north using "field notes.txt"')
    assert engine.ds.find("prior").data.tolist() == [7]
    engine.exec_line('infile east north using "field notes.txt", clear')
    assert [column.name for column in engine.ds.vars] == ["east", "north"]
    assert engine.ds.find("east").data.tolist() == [1.25, 30, 4]
    assert engine.ds.find("north").data.tolist() == [-2, M.EXT["a"], M.SYSMISS]


@pytest.mark.parametrize("command", [
    "infile using readings.dct",
    "infile reading using readings.dct",
    "infile _column(1) reading using readings.txt",
    "infile str10 reading using readings.txt",
    "infile reading reading using readings.txt",
    "infile reading if reading > 10 using readings.txt",
    "infile reading using readings.txt in 1/2",
    "infile reading using readings.txt, automatic",
    "infile reading using readings.txt, byvariable(2)",
    "infile reading using readings.txt, clear force",
])
def test_infile_refuses_other_forms(tmp_path, command):
    (tmp_path / "readings.txt").write_text("1\n2\n")
    engine = Interp(cwd=str(tmp_path))
    with pytest.raises(Unsupported):
        engine.exec_line(command)


@pytest.mark.parametrize("text", ["7 apple\n", "7,,4\n", "7 1e999\n", "7\n", "", "dictionary {\n"])
def test_infile_refuses_invalid_data_without_clearing_old_data(tmp_path, text):
    (tmp_path / "readings.txt").write_text(text)
    engine = Interp(cwd=str(tmp_path), out=io.StringIO())
    engine.exec_line("set obs 1")
    engine.exec_line("generate prior = 7")
    before = engine.ds
    with pytest.raises(Unsupported):
        engine.exec_line("infile east north using readings.txt, clear")
    assert engine.ds is before
