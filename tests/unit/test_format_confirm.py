"""Format metadata, renderer boundaries, and confirm return codes on invented inputs."""

import io
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands  # noqa: E402,F401
from ose.commands.core import author_path_key, author_path_parts  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def it(tmp_path):
    session = Interp(cwd=str(tmp_path), out=io.StringIO())
    for command in ("set obs 4", "gen long count_a = _n", "gen double count_b = 5 - _n",
                    'gen str8 word = "pick"'):
        session.exec_line(command)
    return session


@pytest.mark.parametrize("spec", [
    "%6.3f", "%12.3fc", "%12.0g", "%12.4gc", "%-9.0g", "%-012.2fc",
    "%09.3f", "%td", "%tm", "%tq", "%tw", "%d", "%tdNN/DD/CCYY",
    "%-tmCCYY!mNN", "%tdMonth dd, CCYY",
])
def test_numeric_metadata_and_describe(it, spec):
    var = it.ds.var("count_a")
    before = var.data.copy()
    it.exec_line(f"format count_a {spec}")
    assert it.transcript.getvalue() == ""
    assert var.format == spec
    assert (var.data == before).all()
    it.exec_line("describe")
    assert spec in it.transcript.getvalue()
    assert "changed since last saved" in it.transcript.getvalue()


def test_wildcard_range_string_and_dta_round_trip(it):
    it.exec_line("format count_* %6.3f")
    assert [it.ds.var(name).format for name in ("count_a", "count_b", "word")] == [
        "%6.3f", "%6.3f", "%8s",
    ]
    it.exec_line("format count_a - count_b %9.2fc")
    it.exec_line("format word %-8s")
    it.exec_line("save saved")
    assert not it.ds.changed
    it.exec_line("format word %12s")
    assert it.ds.changed
    with pytest.raises(StataError) as error:
        it.exec_line("use saved")
    assert error.value.rc == 4
    it.exec_line("use saved, clear")
    assert [var.format for var in it.ds.vars] == ["%9.2fc", "%9.2fc", "%-8s"]
    it.exec_line("format word %-8s")
    assert not it.ds.changed


@pytest.mark.parametrize(("source", "rc"), [
    ("format count_* word %6.3f", 109),
    ("format word count_a %9s", 109),
    ("format word %0s", 198),
    ("format count_a %3.4f", 198),
    ("format count_a %tdBadSuffix", 198),
    ("format count_a %9.f", 198),
    ("format count_a %9.2f trailing", 198),
])
def test_invalid_format_leaves_all_metadata_untouched(it, source, rc):
    original = [var.format for var in it.ds.vars]
    with pytest.raises(StataError) as error:
        it.exec_line(source)
    assert type(error.value) is StataError and error.value.rc == rc
    assert [var.format for var in it.ds.vars] == original
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("source", [
    "form count_a %6.3f", "format count_a %8.3e", "format count_a %9.2g",
    "format count_a %9,3f", "format %6.3f count_a", "format count_a %tc",
    "format count_a", "format word %~8s",
])
def test_out_of_scope_formats_are_unsupported(it, source):
    with pytest.raises(Unsupported):
        it.exec_line(source)


def test_confirm_silent_and_captured_failures(it):
    for source, expected in [
        ("confirm variable count_* word", 0),
        ("confirm numeric variable count_a-count_b", 0),
        ("confirm string variable wor", 0),
        ("confirm string variable count_a", 7),
        ("confirm numeric variable word", 7),
        ("confirm variable absent", 111),
        ("confirm variable count", 111),
        ("confirm variable 4invalid", 198),
        ("confirm new variable count", 0),
        ("confirm new variable another other", 0),
        ("confirm new variable count_a", 110),
        ("confirm new variable another another", 110),
        ("confirm new variable _n", 198),
        ("confirm variable word", 0),
    ]:
        it.exec_line("capture " + source)
        assert it.rc == expected
    assert it.ds.names() == ["count_a", "count_b", "word"]
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("source", [
    "confirm number 4", "confirm integer number 4", "confirm matrix x", "confirm scalar n",
    "confirm names x", "confirm format %6.3f", 'confirm new file "another"',
    "conf v count_a", "confirm variable count_a, exact",
])
def test_capture_does_not_hide_unsupported_confirm_forms(it, source):
    with pytest.raises(Unsupported):
        it.exec_line("capture " + source)


@pytest.mark.parametrize("source", [
    "confirm variable absent", "confirm numeric variable word", "confirm new variable word",
    'confirm file "absent.txt"',
])
def test_unwitnessed_uncaptured_failures_name_confirm(it, source):
    with pytest.raises(Unsupported, match="confirm failure") as error:
        it.exec_line(source)
    assert error.value.cmd == "confirm"
    assert it.transcript.getvalue() == ""


def test_confirm_file_requires_an_exact_resolved_readable_file(it, tmp_path):
    folder = tmp_path / "Local"
    folder.mkdir()
    (folder / "input file.txt").write_text("local")
    author = author_path_key(author_path_parts(r"D:\study"))
    it.path_maps = ((author, folder),)
    for source, rc in [
        (r'confirm file "d:\STUDY\input file.txt"', 0),
        ('confirm file "Local/input file.txt"', 0),
        ('confirm file "input file.txt"', 601),
        ('confirm file "Local/Input file.txt"', 601),
        ('confirm file "Local"', 603),
        (r'confirm file "D:\other\input file.txt"', 603),
        (r'confirm file "D:\study\..\input file.txt"', 603),
        ('confirm file ""', 7),
    ]:
        it.exec_line("capture " + source)
        assert it.rc == rc
    it.exec_line('confirm file "Local/input file.txt"')
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("source", [
    "tab count_a", "tab count_b count_a", "display count_a",
    "display count_a[2]", "codebook count_a", "histogram count_a",
    "tsset count_a", "quietly levelsof count_a, local(levels)",
    "by count_a: summarize count_b", "ttest count_b if count_a < 3, by(count_a)",
    "mean response_value, over(count_a)", "by count_a: ameans count_b", "regress count_b i.count_a",
])
def test_unsettled_renderers_refuse_formatted_observations(it, source):
    it.exec_line("replace count_a = 1 + (_n > 2)")
    if source.startswith("mean"):
        it.exec_line("rename count_b response_value")
    if source.startswith("codebook"):
        it.exec_line("set linesize 90")
    it.exec_line("format count_a %6.3f")
    with pytest.raises(Unsupported, match=r"display format %6\.3f on count_a"):
        it.exec_line(source)


def test_tab_general_integer_format_preserves_observed_category_content(it):
    it.exec_line("tab count_a")
    baseline = it.transcript.getvalue()
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line("format count_a %5.0g")
    it.exec_line("tab count_a")
    assert it.transcript.getvalue() == baseline
    it.exec_line("replace count_a = 1000 in 1")
    it.exec_line("format count_a %3.0g")
    with pytest.raises(Unsupported, match="tabulate with display format"):
        it.exec_line("tab count_a")


def test_summary_format_option_and_explicit_display_formats(it):
    it.exec_line("summarize count_a, detail")
    baseline = it.transcript.getvalue()
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line("format count_a %6.3f")
    it.exec_line("summarize count_a, detail")
    assert it.transcript.getvalue() == baseline
    with pytest.raises(Unsupported, match="summarize, format"):
        it.exec_line("summarize count_a, detail format")
    it.exec_line("display %8.2f count_a")
    assert it.transcript.getvalue().endswith("    1.00\n")


def test_export_writes_stored_numbers_and_refuses_an_unpinned_format(it, tmp_path):
    # docs/estimators/xlsx.md: display formats do not change stored numbers.
    it.exec_line('putexcel set "book.xlsx", sheet("Start") replace')
    it.exec_line("putexcel A1=(1)")
    workbook = tmp_path / "book.xlsx"
    it.exec_line("replace count_b = count_b / 3")
    it.exec_line("format count_a %6.3f")
    it.exec_line("format count_b %-012.2fc")
    it.exec_line("format word %-20s")
    it.exec_line('export excel using "book.xlsx", sheet("Data") firstrow(variables) sheetreplace')
    sheet = ZipFile(workbook).read("xl/worksheets/sheet2.xml").decode()
    assert "<v>1.0</v>" in sheet and f"<v>{4 / 3!r}</v>" in sheet
    before = workbook.read_bytes()
    it.ds.var("count_a").format = "%10.0e"  # as read from a .dta file; `format` itself refuses it
    export = 'export excel using "book.xlsx", sheet("More") firstrow(variables) sheetreplace'
    with pytest.raises(Unsupported, match="export excel with display format %10.0e"):
        it.exec_line("capture " + export)
    assert workbook.read_bytes() == before


def test_confirm_file_refuses_an_unquoted_name(it, tmp_path):
    (tmp_path / "here.txt").write_text("x")
    for source in ("confirm file here.txt", "capture confirm file absent.txt"):
        with pytest.raises(Unsupported, match="unquoted"):
            it.exec_line(source)


def test_display_refuses_a_lagged_observation_in_a_custom_format(it):
    it.exec_line("tsset count_b")
    it.exec_line("format count_a %6.3f")
    with pytest.raises(Unsupported, match="display with display format"):
        it.exec_line("display L.count_a")


def test_esttab_uses_stored_coefficients_and_term_identifiers(tmp_path):
    from test_esttab import CALL, table

    it, _, before, _ = table(tmp_path)
    it.exec_line("format zone x1 %6.3f")
    it.exec_line(CALL)
    assert (tmp_path / "out.csv").read_text() == before
