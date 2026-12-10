"""import delimited with delimiters(): one named character splits the records.

Every file here is invented. The census forms the tests follow: delimiter(";") is
the most used, then the comma, then delimiter(tab); the option is spelled from
delim to delimiters.
"""

import csv
import io
from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import missing as M  # noqa: E402
from ose.commands import importdelim  # noqa: E402,F401
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def session(tmp_path, data, name="plots.txt"):
    (tmp_path / name).write_bytes(data)
    return Interp(cwd=str(tmp_path), out=io.StringIO())


def columns(it):
    return {v.name: (v.type, v.data.tolist()) for v in it.ds.vars}


def test_semicolon_file_keeps_decimal_commas_as_text(tmp_path):
    it = session(tmp_path, b"Plot;Share;Count\nnorth;0,25;12\nsouth;1,5;7\n")

    it.dispatch('import delimited using plots.txt, delimiter(";") clear')

    assert it.transcript.getvalue().splitlines() == [
        "(encoding automatically selected: ISO-8859-1)",
        "(3 vars, 2 obs)",
    ]
    assert columns(it) == {
        "plot": ("str5", ["north", "south"]),
        "share": ("str4", ["0,25", "1,5"]),
        "count": ("byte", [12, 7]),
    }
    assert [v.label for v in it.ds.vars] == ["Plot", "Share", "Count"]


@pytest.mark.parametrize("option", ['delimiters("\\t")', "delimiters(tab)", "delimiter(tab)",
                                    "delimite(tab)", 'delim("\\t")'])
def test_tab_file_reads_with_commas_inside_fields(tmp_path, option):
    it = session(tmp_path, b"site\tnote\tlevel\nA1\tdry, sandy\t3.5\nB2\twet\t-1\n")

    it.dispatch(f"import delimited plots.txt, {option} varnames(1) clear")

    assert it.transcript.getvalue().splitlines()[-1] == "(3 vars, 2 obs)"
    assert columns(it) == {
        "site": ("str2", ["A1", "B2"]),
        "note": ("str10", ["dry, sandy", "wet"]),
        "level": ("float", [3.5, -1.0]),
    }


@pytest.mark.parametrize("data, expected", [
    (b'tag;size\n"x;y";2\n"say ""a;b""";3\n', {"tag": ["x;y", 'say "a;b"'], "size": [2, 3]}),
])
def test_quoted_delimiter_stays_inside_the_field(tmp_path, data, expected):
    it = session(tmp_path, data)

    it.dispatch('import delimited plots.txt, delimiters(";") clear')

    assert {name: it.ds.var(name).data.tolist() for name in expected} == expected


def test_latin1_fallback_splits_on_the_named_delimiter(tmp_path):
    it = session(tmp_path, b"Town;Rank\nM\xfcnster;2\nG\xf6rlitz;5\n")

    it.dispatch('import delimited plots.txt, delimiters(";") clear')

    assert it.transcript.getvalue().splitlines() == [
        "(encoding automatically selected: ISO-8859-1)",
        "(2 vars, 2 obs)",
    ]
    assert columns(it) == {"town": ("str8", ["M\xfcnster", "G\xf6rlitz"]), "rank": ("byte", [2, 5])}


def test_empty_fields_are_missing_numbers_and_empty_text(tmp_path):
    it = session(tmp_path, b"left|mid|right\n1||x\n|.b|\n3|4|z\n")

    it.dispatch('import delimited plots.txt, delimiters("|") clear')

    assert columns(it) == {
        "left": ("byte", [1, M.SYSMISS, 3]),
        "mid": ("byte", [M.SYSMISS, M.EXT["b"], 4]),
        "right": ("str1", ["x", "", "z"]),
    }


def test_explicit_comma_reads_a_bare_semicolon_as_text(tmp_path):
    # Without delimiters() this file refuses: a semicolon outside quotes could be
    # its real delimiter. Naming the comma settles it.
    data = b"label,weight\nalpha,one; two\nbeta\tgamma,3\n"
    it = session(tmp_path, data)
    with pytest.raises(Unsupported, match="tab or semicolon outside quotes"):
        it.dispatch("import delimited plots.txt, clear")

    it.dispatch('import delimited plots.txt, delimiters(",") varnames(1) clear')

    assert columns(it) == {"label": ("str10", ["alpha", "beta\tgamma"]),
                           "weight": ("str8", ["one; two", "3"])}


def test_a_delimiter_split_into_different_field_counts_refuses(tmp_path):
    it = session(tmp_path, b"left;right\n1;2;3\n")

    with pytest.raises(Unsupported, match="different field counts"):
        it.dispatch('import delimited plots.txt, delimiters(";") clear')

    assert it.ds.vars == []


FIELDS = ["", ".", ".c", "0", "7", "-12", "300", "70000", "2.5", "-0.125", "1e3", "NA",
          "plain", "with space", "comma, inside", "semi; inside", "tab\tinside",
          "pipe | inside", 'quote "inside"', "line\nbreak"]


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("delimiter, option", [(";", 'delimiters(";")'), ("\t", "delimiters(tab)"),
                                               ("|", 'delimiter("|")'), (" ", 'delimiters(" ")')])
def test_any_delimiter_reads_the_same_table_as_the_comma_path(tmp_path, seed, delimiter, option):
    # Property: a table written with any one-character delimiter, quoting as the
    # csv writer does, imports to the same variables, types, labels and values as
    # the same table written with commas and read without delimiters(), whenever
    # that comma read is accepted.
    rng = random.Random(seed)
    width, height = rng.randint(1, 5), rng.randint(1, 6)
    header = [rng.choice(["Alpha", "beta two", "C", "d-e", "9lives", ""]) for _ in range(width)]
    rows = [[rng.choice(FIELDS) for _ in range(width)] for _ in range(height)]
    if all(not any(row) for row in rows):
        rows[0][0] = "1"

    def write(sep, quoting):
        out = io.StringIO(newline="")
        csv.writer(out, delimiter=sep, quoting=quoting, lineterminator="\n").writerows([header, *rows])
        return out.getvalue().encode("utf-8")

    comma = session(tmp_path, write(",", csv.QUOTE_ALL), "comma.csv")
    other = session(tmp_path, write(delimiter, csv.QUOTE_MINIMAL), "other.txt")
    try:
        comma.dispatch("import delimited comma.csv, varnames(1) clear")
    except Unsupported:
        with pytest.raises(Unsupported):
            other.dispatch(f"import delimited other.txt, {option} varnames(1) clear")
        return
    other.dispatch(f"import delimited other.txt, {option} varnames(1) clear")

    assert other.transcript.getvalue() == comma.transcript.getvalue()
    assert [(v.name, v.type, v.label) for v in other.ds.vars] == [(v.name, v.type, v.label) for v in comma.ds.vars]
    assert [v.data.tolist() for v in other.ds.vars] == [v.data.tolist() for v in comma.ds.vars]


@pytest.mark.parametrize("command", [
    'import delimited plots.txt, delimiters(";", collapse)',
    'import delimited plots.txt, delimiters(";", asstring)',
    "import delimited plots.txt, delimiters(whitespace)",
    'import delimited plots.txt, delimiters(";,")',
    'import delimited plots.txt, delimiters("")',
    "import delimited plots.txt, delimiters(;)",
    "import delimited plots.txt, delimiters",
    'import delimited plots.txt, delimiters("\\n")',
    'import delimited plots.txt, delimiters("\n")',
    'import delimited plots.txt, delimiters("\r")',
    'import delimited plots.txt, delimiters("\x00")',
    "import delimited plots.txt, delimiters(`\"\"\"')",
    'import delimited plots.txt, del(";")',
    'import delimited plots.txt, delimiterss(";")',
    'insheet using plots.txt, delimiter(";")',
])
def test_unwitnessed_delimiter_forms_refuse_and_leave_memory_alone(tmp_path, command):
    it = session(tmp_path, b"left;right\n1;2\n")

    with pytest.raises(Unsupported):
        it.dispatch(command)

    assert it.ds.vars == []
    assert it.transcript.getvalue() == ""


def test_a_quote_as_delimiter_stops_at_the_option_parser(tmp_path):
    it = session(tmp_path, b"left;right\n1;2\n")

    with pytest.raises(StataError) as stop:
        it.dispatch('import delimited plots.txt, delimiters(""")')

    assert stop.value.rc == 198
    assert it.ds.vars == []


# Stata's default bindquote(loose) binds a quote within one line only: a published
# semicolon import of a 51-line file whose quoted header spans lines prints notes on
# unmatched quotes and (5 vars, 51 obs). The reader refuses such a file instead of
# binding the field across lines, which would give fewer observations.
@pytest.mark.parametrize("command, data", [
    ("import delimited samples.csv, clear", b'place,count\n"two\nlines, here",3\n'),
    ("import delimited samples.csv, clear", b'place,count\r\n"two\r\nlines",3\r\n'),
    ("import delimited samples.csv, clear", b'place,count\n"two\rlines",3\n'),
    ('import delimited samples.csv, delimiters(";") clear', b'tag;size\n"two\nlines; here";4\n'),
    ("import delimited samples.csv, delimiters(tab) clear", b'tag\tsize\nx\t1\n"two\nlines"\t4\n'),
    ('import delimited samples.csv, delimiter(";")', b'Source\nband;yr;"a\nb\nc";"d\ne"\nq;1990;0.5;0.7\n'),
])
def test_quoted_line_break_refuses(tmp_path, command, data):
    it = session(tmp_path, data, "samples.csv")

    with pytest.raises(Unsupported, match="quoted field spans a line break"):
        it.dispatch(command)

    assert it.ds.vars == []
    assert it.transcript.getvalue() == ""
