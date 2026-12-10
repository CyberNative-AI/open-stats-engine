import io
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from ose import commands  # noqa: F401
from ose.errors import StataError, Unsupported
from ose.interp import Interp

NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_workbook(path):
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheets = {}
        for index, sheet in enumerate(workbook.findall("s:sheets/s:sheet", NS), 1):
            table = ET.fromstring(archive.read(f"xl/worksheets/sheet{index}.xml"))
            cells = {}
            for cell in table.findall("s:sheetData/s:row/s:c", NS):
                text = cell.find("s:is/s:t", NS)
                number = cell.find("s:v", NS)
                value = text.text if text is not None else float(number.text)
                cells[cell.attrib["r"]] = value, cell.get("s")
            sheets[sheet.attrib["name"]] = cells
        return sheets


def session(tmp_path):
    return Interp(cwd=str(tmp_path), out=io.StringIO())


def test_deferred_replace_and_separate_sheet_preserve_first_cells(tmp_path):
    it = session(tmp_path)
    file = tmp_path / "tables.xlsx"
    it.exec_line('putexcel set "tables.xlsx", sheet("Cover & notes") replace')
    assert not file.exists()
    it.exec_line('putexcel A1=(" <&> ") B1=("=SUM(1,2)"), bold')
    it.exec_line('putexcel AA2=(-1.25e-3)')
    it.exec_line("set type double")
    (tmp_path / "rows.csv").write_text("measure,comment\n1.2345678901234,edge\n,center\n")
    it.exec_line("insheet using rows.csv, clear")
    it.ds.var("measure").format = "%6.3f"
    it.exec_line('export excel using "tables.xlsx", sheet("By region") firstrow(variables) sheetreplace')
    assert read_workbook(file) == {
        "Cover & notes": {"A1": (" <&> ", "1"), "B1": ("=SUM(1,2)", "1"), "AA2": (-0.00125, None)},
        "By region": {"A1": ("measure", None), "B1": ("comment", None),
                      "A2": (1.2345678901234, None), "B2": ("edge", None), "B3": ("center", None)},
    }
    assert it.transcript.getvalue().splitlines().count("file tables.xlsx saved") == 3
    it.exec_line('putexcel set "tables.xlsx", sheet("Replacement") replace')
    assert len(read_workbook(file)) == 2
    it.exec_line('putexcel XFD1048576=("end")')
    assert read_workbook(file) == {"Replacement": {"XFD1048576": ("end", None)}}


@pytest.mark.parametrize("statement", [
    'putexcel A1=("<new>") B2=(not_a_literal)',
    'putexcel A1=("<new>") B0=(3)',
    'putexcel A1=(1) A1=(2)',
    'putexcel XFE1=(1)',
    'putexcel A1048577=(1)',
    'putexcel A1=(.)',
    'putexcel A1=(1), bold italic',
    'putexcel A1=("bad\x01text")',
    'export excel using "kept.xlsx", sheet("cover") firstrow(variables) sheetreplace',
    'export excel using "kept.xlsx", sheet("Different") sheetreplace',
])
def test_refused_forms_preserve_bytes_and_success_notes(tmp_path, statement):
    it = session(tmp_path)
    it.exec_line('putexcel set "kept.xlsx", sheet("Cover") replace')
    it.exec_line('putexcel A1=("original")')
    file = tmp_path / "kept.xlsx"
    old_bytes, old_log = file.read_bytes(), it.transcript.getvalue()
    with pytest.raises(Unsupported):
        it.exec_line(statement)
    assert file.read_bytes() == old_bytes
    assert it.transcript.getvalue() == old_log


def test_replace_overwrites_a_workbook_from_an_earlier_run(tmp_path):
    file = tmp_path / "other.xlsx"
    file.write_bytes(b"left by an earlier run")
    it = session(tmp_path)
    it.exec_line('putexcel set "other.xlsx", sheet("Cover") replace')
    assert file.read_bytes() == b"left by an earlier run"
    it.exec_line('putexcel A1=("fresh")')
    assert read_workbook(file) == {"Cover": {"A1": ("fresh", None)}}
    assert it.transcript.getvalue().splitlines()[-1] == "file other.xlsx saved"


def test_export_to_an_earlier_runs_workbook_is_refused(tmp_path):
    file = tmp_path / "other.xlsx"
    file.write_bytes(b"external contents")
    it = session(tmp_path)
    (tmp_path / "rows.csv").write_text("x\n1\n")
    it.exec_line("insheet using rows.csv, clear")
    with pytest.raises(Unsupported):
        it.exec_line('export excel using "other.xlsx", sheet("Rows") firstrow(variables) sheetreplace')
    assert file.read_bytes() == b"external contents"


@pytest.mark.parametrize("attribute,value", [("vlabel", "yesno"), ("format", "%td"), ("format", "%-tc")])
def test_export_refuses_columns_not_written_as_stored_numbers(tmp_path, attribute, value):
    it = session(tmp_path)
    it.exec_line('putexcel set "kept.xlsx", sheet("Cover") replace')
    it.exec_line('putexcel A1=("original")')
    (tmp_path / "rows.csv").write_text("x\n1\n")
    it.exec_line("insheet using rows.csv, clear")
    setattr(it.ds.var("x"), attribute, value)
    old_bytes = (tmp_path / "kept.xlsx").read_bytes()
    with pytest.raises(Unsupported):
        it.exec_line('export excel using "kept.xlsx", sheet("Rows") firstrow(variables) sheetreplace')
    assert (tmp_path / "kept.xlsx").read_bytes() == old_bytes


def test_changed_workbook_is_left_intact(tmp_path):
    it = session(tmp_path)
    file = tmp_path / "other.xlsx"
    it.exec_line('putexcel set "other.xlsx", sheet("Cover") replace')
    it.exec_line("putexcel A1=(1)")
    file.write_bytes(b"changed outside")
    with pytest.raises(Unsupported):
        it.exec_line("putexcel A2=(2)")
    assert file.read_bytes() == b"changed outside"


def test_missing_parent_does_not_emit_success_or_consume_replacement(tmp_path):
    it = session(tmp_path)
    it.exec_line('putexcel set "new/tables.xlsx", sheet("Cover") replace')
    with pytest.raises(StataError) as error:
        it.exec_line("putexcel A1=(1)")
    assert error.value.rc == 603
    assert " saved" not in it.transcript.getvalue()
    (tmp_path / "new").mkdir()
    it.exec_line("putexcel A2=(2)")
    assert read_workbook(tmp_path / "new" / "tables.xlsx") == {"Cover": {"A2": (2.0, None)}}
