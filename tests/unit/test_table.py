import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

import ose.commands  # noqa: E402,F401  (registers commands; this file must pass alone)
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def session(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.exec_line("set obs 4")
    it.exec_line("generate x = _n")
    return it, out


def test_table_uses_the_variable_name_and_filters_first(session):
    it, out = session
    it.exec_line("table x if x <= 2")
    assert out.getvalue().splitlines() == [
        "",
        "----------------------",
        "        x |      Freq.",
        "----------+-----------",
        "        1 |          1",
        "        2 |          1",
        "----------------------",
    ]


def test_insheet_case_only_heading_heads_the_table(tmp_path):
    # Open-case witness: after insheet, `table` heads the column with the CSV header's spelling.
    # Invented CSV and names; fixture adapted from Staff's display-only candidate.
    from ose.commands import importdelim  # noqa: F401
    (tmp_path / "results.csv").write_text(
        "MeAsUrE,measure,Part-ID\n2,4,6\n2,4,6\n3,5,7\n", encoding="utf-8"
    )
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.exec_line("insheet using results.csv, comma")
    assert it.ds.names() == ["measure", "measure1", "partid"]
    it.exec_line("preserve")
    it.exec_line("drop measure")
    it.exec_line("restore")
    out.seek(0)
    out.truncate()
    it.exec_line("table measure")
    assert out.getvalue().splitlines() == [
        "",
        "----------------------",
        "  MeAsUrE |      Freq.",
        "----------+-----------",
        "        2 |          2",
        "        3 |          1",
        "----------------------",
    ]
    it.exec_line("table measure1")
    it.exec_line("table partid")
    it.exec_line('label variable measure "Survey"')
    it.exec_line("table measure")
    headings = [line.split("|")[0].strip() for line in out.getvalue().splitlines() if "Freq." in line]
    assert headings == ["MeAsUrE", "measure1", "partid", "Survey"]


@pytest.mark.parametrize("args", [
    "x, contents(freq)", "x, c(freq)", "x, row", "x, col", "x, format(%9.0g)",
    "x x", "x x x", "(x) (x)", "x, statistic(frequency)", "x, by(x x)", "x, by(x) by(x)",
    "x, by", "x if x == 2, by(x)", "x in 1/2", "x [fw=x]", "x,",
])
def test_unwitnessed_syntax_refuses_before_printing(session, args):
    it, out = session
    with pytest.raises(Unsupported):
        it.exec_line(f"table {args}")
    assert not out.getvalue()


def test_unwitnessed_stubs_refuse_before_printing(session):
    it, out = session
    it.exec_line('label define responses 1 "A label that cannot fit in the stub"')
    it.exec_line("label values x responses")
    with pytest.raises(Unsupported, match="wider"):
        it.exec_line("table x")
    assert not out.getvalue()


def test_unsupported_group_labels_refuse_before_printing(session):
    it, out = session
    it.exec_line("generate g = x")
    it.exec_line('label define groups 1 "First"')
    it.exec_line("label values g groups")
    with pytest.raises(Unsupported, match="value-labelled by"):
        it.exec_line("table x, by(g)")
    assert not out.getvalue()


@pytest.mark.parametrize("version", ["17", "17.0", "18.5"])
def test_new_layout_refuses_when_version_is_declared(session, version):
    it, out = session
    it.exec_line(f"version {version}")
    with pytest.raises(Unsupported, match="version 17 or later"):
        it.exec_line("table x")
    assert not out.getvalue()


def test_version_prefix_and_nested_dofile_restore_the_caller_version(session):
    it, out = session
    it.exec_line("version 16.1")
    with pytest.raises(Unsupported, match="version 17 or later"):
        it.exec_line("version 17: table x")
    assert not out.getvalue()

    (Path(it.cwd) / "inner.do").write_text("version 18\n", encoding="utf-8")
    it.exec_line("run inner.do")
    it.exec_line("table x")
    assert out.getvalue().count("Freq.") == 1
