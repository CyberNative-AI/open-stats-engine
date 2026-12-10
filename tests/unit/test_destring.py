"""Exercise the bounded in-place conversion with invented input."""

import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import missing as M  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def session(tmp_path, csv, *setup):
    (tmp_path / "sample.csv").write_text(csv)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("insheet using sample.csv, clear")
    for statement in setup:
        it.dispatch(statement)
    it.ds.changed = False
    it.transcript.truncate(0)
    it.transcript.seek(0)
    return it


def test_in_place_mixed_columns_and_repeated_numeric_names(tmp_path):
    it = session(tmp_path, "key,coded,reading,other\n1,10,.23,west\n1,-2,unknown,east\n2,absent,7e-3,south\n")
    it.dispatch("sort key coded other")
    reading = it.ds.var("reading")
    reading.label = "Instrument reading"
    other = it.ds.var("other").data.copy()

    it.dispatch("destring coded key reading key, force replace")

    assert it.ds.names() == ["key", "coded", "reading", "other"]
    assert [v.type for v in it.ds.vars] == ["byte", "byte", "double", "str5"]
    assert it.ds.sortedby == ["key"]
    assert it.ds.changed
    assert it.ds.var("coded").data.tolist() == [-2, 10, M.SYSMISS]
    assert reading is it.ds.var("reading")
    assert reading.label == "Instrument reading"
    assert reading.data.tolist() == [M.SYSMISS, 0.23, 0.007]
    assert it.ds.var("other").data.tolist() == other.tolist()
    assert [line.split()[0] for line in it.transcript.getvalue().splitlines()] == [
        "coded:", "(1", "key", "reading:", "(1", "key",
    ]


@pytest.mark.parametrize("form", [
    "coded", "coded, force", "coded, generate(result) force", "coded, replace force dpcomma",
    "coded, replace(force) force", "coded, replace force force", "_all, replace force", "cod*, replace force",
    "coded-other, replace force", "coded if key, replace force", "coded in 1, replace force",
    "coded coded, replace force", "coded, REPLACE FORCE", "cod, replace force",
])
def test_unwitnessed_arguments_are_refused(tmp_path, form):
    it = session(tmp_path, "key,coded,other\n1,7,3\n2,absent,4\n")
    with pytest.raises(Unsupported):
        it.dispatch(f"destring {form}")
    assert it.ds.var("coded").isstr
    assert not it.ds.changed
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("bad", ["12kg", ".a", "101", "0.125", "1e400", "1e-400", "9007199254740993", "none"])
def test_later_unwitnessed_column_refuses_the_whole_command(tmp_path, bad):
    it = session(tmp_path, f"coded,other\n7,{bad}\nabsent,absent\n")
    with pytest.raises(Unsupported):
        it.dispatch("destring coded other, replace force")
    assert it.ds.var("coded").data.tolist() == ["7", "absent"]
    assert it.ds.var("other").data.tolist() == [bad, "absent"]
    assert not it.ds.changed
    assert it.transcript.getvalue() == ""


def test_unknown_and_ambiguous_names_raise_the_normal_error(tmp_path):
    from ose.errors import StataError
    it = session(tmp_path, "key,coded,code2\n1,7,3\n2,absent,4\n")
    for form in ["missing, replace force", "cod, replace force"]:
        with pytest.raises(StataError):
            it.dispatch(f"destring {form}")
    assert it.ds.var("coded").isstr
    assert it.transcript.getvalue() == ""


def test_replace_numeric_strings_with_and_without_empty_values(tmp_path):
    it = session(
        tmp_path, "key\n1\n2\n3\n", 'generate str12 reading = ".23" in 1',
        'generate str12 offset = "-4.27"', 'replace offset = "+9e-2" in 2',
        "sort key reading offset",
    )
    reading = it.ds.var("reading")
    reading.label = "Instrument reading"

    it.dispatch("destring reading offset, replace")

    assert reading.type == it.ds.var("offset").type == "double"
    assert reading.label == "Instrument reading"
    assert reading.data.tolist() == [0.23, M.SYSMISS, M.SYSMISS]
    assert it.ds.var("offset").data.tolist() == [-4.27, 0.09, -4.27]
    assert it.ds.sortedby == ["key"]
    assert it.ds.changed
    assert it.transcript.getvalue() == (
        "reading: all characters numeric; replaced as double\n"
        "(2 missing values generated)\n"
        "offset: all characters numeric; replaced as double\n"
    )


@pytest.mark.parametrize("form", [
    "reading, replace generate(result)", "reading, replace ignore(x)", "reading, replace percent",
    "reading, replace dpcomma", "read, replace", "_all, replace", ", replace force", ", force",
    ", replace generate(result)",
])
def test_unwitnessed_replace_arguments_without_force_are_refused(tmp_path, form):
    it = session(tmp_path, "key\n1\n2\n", 'generate str12 reading = ".23"')
    with pytest.raises(Unsupported):
        it.dispatch(f"destring {form}")
    assert it.ds.var("reading").isstr
    assert not it.ds.changed
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("token", [".125", "", "1-2", "e", "D", " 5", ".a", "100000"])
def test_replace_without_force_refusal_leaves_all_columns_unchanged(tmp_path, token):
    it = session(
        tmp_path, "key\n1\n2\n", 'generate str12 reading = ".23"',
        f'generate str12 offset = "{token}"', "sort key reading offset",
    )
    with pytest.raises(Unsupported):
        it.dispatch("destring reading offset, replace")
    assert it.ds.var("reading").data.tolist() == [".23", ".23"]
    assert it.ds.var("offset").data.tolist() == [token, token]
    assert it.ds.sortedby == ["key", "reading", "offset"]
    assert not it.ds.changed
    assert it.transcript.getvalue() == ""


def test_no_variable_names_reports_every_variable_in_dataset_order(tmp_path):
    # Invented columns covering each witnessed outcome: numeric, text, byte with "" and ".", int, double.
    it = session(
        tmp_path,
        "key,qzword,qznote\n1,yes,\n2,no,x\n3,no,y\n",
        'generate str8 qzflag = "1"', 'replace qzflag = "" in 2', 'replace qzflag = "." in 3',
        'generate str8 qzcount = "800"', 'replace qzcount = "-3" in 2', 'replace qzcount = "12" in 3',
        'generate str8 qzfrac = "0.1"', 'replace qzfrac = "0.2" in 2', 'replace qzfrac = "" in 3',
        "sort key qzword",
    )
    qzword = it.ds.var("qzword").data.copy()
    qznote = it.ds.var("qznote").data.copy()

    it.dispatch("destring, replace")

    assert it.ds.names() == ["key", "qzword", "qznote", "qzflag", "qzcount", "qzfrac"]
    assert it.ds.var("qzword").data.tolist() == qzword.tolist()
    assert it.ds.var("qznote").data.tolist() == qznote.tolist()
    assert it.ds.var("qzflag").type == "byte"
    assert it.ds.var("qzflag").data.tolist() == [1, M.SYSMISS, M.SYSMISS]
    assert it.ds.var("qzcount").type == "int"
    assert it.ds.var("qzcount").data.tolist() == [800, -3, 12]
    assert it.ds.var("qzfrac").type == "double"
    assert it.ds.var("qzfrac").data.tolist() == [0.1, 0.2, M.SYSMISS]
    assert it.ds.sortedby == ["key", "qzword"]
    assert it.ds.changed
    assert it.transcript.getvalue() == (
        "key already numeric; no replace\n"
        "qzword: contains nonnumeric characters; no replace\n"
        "qznote: contains nonnumeric characters; no replace\n"
        "qzflag: all characters numeric; replaced as byte\n"
        "(2 missing values generated)\n"
        "qzcount: all characters numeric; replaced as int\n"
        "qzfrac: all characters numeric; replaced as double\n"
        "(1 missing value generated)\n"
    )


def test_no_variable_names_refuses_before_any_change_on_an_unwitnessed_column(tmp_path):
    it = session(tmp_path, "key,qzodd\n1,1-2\n2,3\n", 'generate str8 qzflag = "1"')
    with pytest.raises(Unsupported):
        it.dispatch("destring, replace")
    assert it.ds.var("qzflag").isstr
    assert not it.ds.changed
    assert it.transcript.getvalue() == ""


def test_named_numeric_and_text_columns_without_force(tmp_path):
    it = session(tmp_path, "key,qzword\n1,yes\n2,no\n")
    it.dispatch("destring key qzword, replace")
    assert it.ds.var("qzword").isstr
    assert not it.ds.changed
    assert it.transcript.getvalue() == (
        "key already numeric; no replace\n"
        "qzword: contains nonnumeric characters; no replace\n"
    )
