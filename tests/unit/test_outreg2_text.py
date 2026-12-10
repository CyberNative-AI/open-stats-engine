"""outreg2 without word: engine-owned tab-delimited table, its XML copy, and the witnessed console lines."""
import io
import math
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as SS

# Run against this tree's engine whatever PYTHONPATH says.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands  # noqa: E402,F401 (registers commands)
from ose.commands import outreg2_text  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def session(tmp_path, **columns):
    stream = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=stream)
    if not columns:
        # Invented data: 12 plots, two outcomes, two regressors.
        depth = [-3, -2, -1, 0, 1, 2, 3, -2, 0, 2, 1, -1]
        shade = [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1]
        noise = [0.4, -0.3, 0.1, 0.25, -0.5, 0.2, -0.1, 0.35, -0.2, 0.05, -0.15, 0.3]
        columns = {
            "yield_a": [2.0 + 0.75 * d - 0.5 * s + e for d, s, e in zip(depth, shade, noise)],
            "yield_b": [1.0 + 0.25 * s + 2 * e for s, e in zip(shade, noise)],
            "depth": depth, "shade": shade,
        }
    it.ds = Dataset([Variable(name, "double", np.array(values, dtype=float)) for name, values in columns.items()])
    return it, stream


def fixed(value, digits):
    # Independent of the writer: exact decimal expansion of the double, ties to even.
    text = str(Decimal(value).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_EVEN))
    return text[1:] if text.startswith("-") and not value < 0 else text


def expected_column(e, digits, nocons):
    cells = {}
    for j, name in enumerate(e["_colnames"]):
        if name == "_cons" and nocons:
            continue
        b, se = float(e["_b"][j]), math.sqrt(float(e["V"][j, j]))
        p = 2 * SS.t.sf(abs(b / se), e["df_r"])
        mark = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
        cells[name] = (fixed(b, digits) + mark, f"({fixed(se, digits)})")
    return cells


def table(path):
    return [line.split("\t") for line in path.read_text("ascii").split("\n")[:-1]]


def test_replace_then_append_writes_checked_cells_and_the_witnessed_console(tmp_path):
    it, out = session(tmp_path)
    (tmp_path / "Tables").mkdir()
    it.exec_line("reg yield_a depth shade, r")
    first = expected_column(it.e, 3, nocons=True)
    n1, r2a = it.e["N"], it.e["r2"]
    it.exec_line('outreg2 using Tables\\Field, ctitle("Yield (kg, plot)") dec(3) nocons replace')
    assert out.getvalue().splitlines()[-1] == "dir : seeout"
    it.exec_line("reg yield_b shade, r")
    second = expected_column(it.e, 3, nocons=True)
    it.exec_line("outreg2 using Tables\\Field, ctitle(Second) dec(3) nocons append excel")
    shown = out.getvalue().splitlines()
    assert shown[-2:] == ["Tables\\Field.xml", "dir : seeout"]

    rows = table(tmp_path / "Tables" / "Field.txt")
    assert rows[0] == ["", "(1)", "(2)"]
    assert rows[1] == ["VARIABLES", "Yield (kg, plot)", "Second"]
    assert rows[2] == ["depth", first["depth"][0], ""] and rows[3] == ["", first["depth"][1], ""]
    assert rows[4] == ["shade", first["shade"][0], second["shade"][0]]
    assert rows[5] == ["", first["shade"][1], second["shade"][1]]
    assert "_cons" not in [row[0] for row in rows]
    assert rows[6] == ["Observations", f"{int(n1):,}", "12"]
    assert rows[7][0] == "R-squared" and rows[7][1] == fixed(r2a, 3)
    assert rows[8:] == [["Robust standard errors in parentheses"], ["*** p<0.01, ** p<0.05, * p<0.1"]]
    workbook = (tmp_path / "Tables" / "Field.xml").read_text("ascii")
    assert workbook.count("<Row>") == len(rows)
    assert '<Data ss:Type="String">Yield (kg, plot)</Data>' in workbook


def test_constant_kept_without_nocons_and_conventional_note(tmp_path):
    it, out = session(tmp_path)
    it.exec_line("reg yield_a depth")
    cells = expected_column(it.e, 2, nocons=False)
    it.exec_line("outreg2 using plain.txt, dec(2) replace")
    assert out.getvalue().splitlines()[-1] == "dir : seeout"
    rows = table(tmp_path / "plain.txt")
    assert rows[1] == ["VARIABLES", "yield_a"]  # no ctitle(): the dependent variable's name
    assert rows[4] == ["_cons", *cells["_cons"][:1]] and rows[5] == ["", cells["_cons"][1]]
    assert rows[-2] == ["Standard errors in parentheses"]


@pytest.mark.parametrize("value,digits,shown", [
    (0.0625, 3, "0.062"),       # an exact binary tie at dec(3) goes to even
    (0.1875, 3, "0.188"),       # and up when the even neighbour is above
    (0.0005, 3, "0.001"),       # 0.0005 is stored just above the tie
    (-0.0004, 3, "-0.000"),     # a negative estimate that rounds to zero keeps its sign
    (-0.0, 3, "0.000"),         # a signed zero does not
    (2.5, 1, "2.5"),
])
def test_rounding_boundaries_match_an_independent_decimal_rounding(value, digits, shown):
    assert outreg2_text._fixed(value, digits) == shown == fixed(value, digits)


def test_lagged_and_weighted_regressors_keep_their_operator_names(tmp_path):
    it, _ = session(tmp_path, t=list(range(1, 11)), x=[3, 1, 4, 1, 5, 9, 2, 6, 5, 3],
                    y=[2, 7, 1, 8, 2, 8, 1, 8, 2, 8], w=[1, 2, 1, 2, 1, 2, 1, 2, 1, 2])
    it.exec_line("tsset t")
    it.exec_line("reg y l.x l2.x [pw=w], r")
    cells = expected_column(it.e, 3, nocons=True)
    it.exec_line("outreg2 using lags, dec(3) nocons replace")
    rows = table(tmp_path / "lags.txt")
    assert [row[0] for row in rows[2:6]] == ["L.x", "", "L2.x", ""]
    assert rows[2][1] == cells["L.x"][0] and rows[5][1] == cells["L2.x"][1]


@pytest.mark.parametrize("options", [
    "keep(depth)", "tex", "addtext(FE, Yes)", "addstat(F, 1)", "bdec(2)", "sdec(2)", "se", "e(r2)",
    "sum", "title(T)", "addnote(n)", "label", "drop(shade)", "nonotes",
    "ct(x)", "dec", "nocons(1)", "asterisk(coef)", "asterisk(se coef)", "sortvar(nosuch)", "sortvar()",
])
def test_refusals_write_nothing(tmp_path, options):
    it, out = session(tmp_path)
    it.exec_line("reg yield_a depth shade, r")
    before = out.getvalue()
    with pytest.raises(Unsupported, match="outreg2"):
        it.exec_line(f"outreg2 using refused, dec(3) replace {options}")
    assert not (tmp_path / "refused.txt").exists() and out.getvalue() == before


@pytest.mark.parametrize("line,message", [
    ("outreg2 [m1 m2] using t, dec(3) replace", "stored estimates"),
    ("outreg2 using t, replace", "dec()"),
    ("outreg2 using t, dec(3)", "replace or append"),
    ("outreg2 using t, dec(3) replace append", "replace or append"),
    ("outreg2 using t, dec(12) replace", "from 1 to 9"),
    ("outreg2 using t.doc, dec(3) replace", ".txt"),
    ("outreg2 using t.xls, dec(3) replace excel", ".txt"),
    ("outreg2 using t.txt, dec(3) replace excel", "extension"),
    ('outreg2 using "t", dec(3) replace excel', "unquoted"),
    ("outreg2 using ../t, dec(3) replace", "inside the working directory"),
    ("outreg2 using /tmp/t, dec(3) replace", "inside the working directory"),
    ("outreg2 using ~/t, dec(3) replace", "inside the working directory"),
    ("outreg2 using missing/t, dec(3) replace", "does not exist"),
    ("outreg2 using t, dec(3) append", "existing table"),
    ('outreg2 using t, ctitle(`"a"b"\') dec(3) replace', "ctitle"),
])
def test_unsettled_forms_refuse(tmp_path, line, message):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth shade, r")
    with pytest.raises(Unsupported, match=message.replace("(", r"\(").replace(")", r"\)")):
        it.exec_line(line)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["C:\\out\\t", "\\\\server\\t"])
def test_foreign_paths_keep_r603(tmp_path, name):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth, r")
    with pytest.raises(StataError) as raised:
        it.exec_line(f"outreg2 using {name}, dec(3) replace")
    assert raised.value.rc == 603


def test_estimators_without_a_regress_fit_refuse(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("summarize yield_a")
    with pytest.raises(Unsupported, match="regress fit"):
        it.exec_line("outreg2 using t, dec(3) replace")


def test_append_mixing_robust_and_conventional_refuses(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth, r")
    it.exec_line("outreg2 using t, dec(3) replace")
    original = (tmp_path / "t.txt").read_bytes()
    it.exec_line("reg yield_a depth")
    with pytest.raises(Unsupported, match="mix robust"):
        it.exec_line("outreg2 using t, dec(3) append")
    assert (tmp_path / "t.txt").read_bytes() == original


@pytest.mark.parametrize("edit", [
    lambda b: b.replace(b"(1)", b"(2)", 1),
    lambda b: b.replace(b"Robust standard", b"Clustered standard", 1),
    lambda b: b + b"extra\n",
    lambda b: b[:-1],
    lambda b: b.replace(b"\t", b"  ", 1),
    lambda b: b.replace(b"VARIABLES", b"Variables", 1),
    lambda b: b.replace(b"p<0.1", b"p<0.10", 1),
    lambda b: b"\xef\xbb\xbf" + b,
])
def test_append_reads_back_only_its_own_intact_table(tmp_path, edit):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth shade, r")
    it.exec_line("outreg2 using t, dec(3) replace")
    path = tmp_path / "t.txt"
    edited = edit(path.read_bytes())
    path.write_bytes(edited)
    with pytest.raises(Unsupported, match="intact text table|outreg2"):
        it.exec_line("outreg2 using t, dec(3) append")
    assert path.read_bytes() == edited


def test_a_malformed_footer_cell_is_refused(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth shade, r")
    it.exec_line("outreg2 using t, dec(3) replace")
    path = tmp_path / "t.txt"
    rows = table(path)
    # The read-back checks layout and cell shapes; a stray space in the count does not parse.
    path.write_text(path.read_text("ascii").replace(f"\t{rows[-4][1]}\n", f"\t {rows[-4][1]}\n"), "ascii")
    with pytest.raises(Unsupported, match="intact text table"):
        it.exec_line("outreg2 using t, dec(3) append")


def test_symlink_and_directory_targets_refuse(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth, r")
    (tmp_path / "real.txt").write_text("x\n")
    (tmp_path / "alias.txt").symlink_to(tmp_path / "real.txt")
    with pytest.raises(Unsupported, match="regular local file"):
        it.exec_line("outreg2 using alias, dec(3) replace")
    (tmp_path / "folder.txt").mkdir()
    with pytest.raises(Unsupported, match="regular local file"):
        it.exec_line("outreg2 using folder, dec(3) replace")
    assert (tmp_path / "real.txt").read_text() == "x\n"


def test_write_failure_is_r603_without_console_output(tmp_path, monkeypatch):
    it, out = session(tmp_path)
    it.exec_line("reg yield_a depth, r")
    before = out.getvalue()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(outreg2_text, "write_output", broken)
    with pytest.raises(StataError) as raised:
        it.exec_line("outreg2 using t, dec(3) replace")
    assert raised.value.rc == 603 and out.getvalue() == before


def test_word_form_still_goes_to_the_word_writer(tmp_path):
    it, out = session(tmp_path, y=[1.0, 2.5, 2.0, 4.5, 3.0, 5.5, 4.0, 6.5], x=[1, 2, 3, 4, 5, 6, 7, 8],
                      g=[1, 1, 2, 2, 3, 3, 4, 4])
    it.exec_line("reg y x, cluster(g)")
    it.exec_line("outreg2 using w, word bd(2) sd(2) rd(2) alpha(0.01, 0.05, 0.1) symbol(**, *, +) lab replace")
    assert (tmp_path / "w.rtf").exists() and not (tmp_path / "w.txt").exists()
    assert out.getvalue().splitlines()[-2:] == ["w.rtf", "dir : seeout"]


def test_sortvar_puts_named_rows_first_and_the_order_survives_later_appends(tmp_path):
    it, _ = session(tmp_path, t=list(range(1, 13)), x=[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8],
                    z=[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5], y=[1, 4, 2, 6, 3, 7, 2, 5, 4, 6, 3, 8])
    it.exec_line("tsset t")
    it.exec_line("reg y x l3.z, r")
    it.exec_line("outreg2 using s, dec(3) replace")
    it.exec_line("reg y z l.x, r")
    # l1.x and l.x are the same coefficient (L.x); t is in the data but in no model yet, so it is skipped.
    it.exec_line("outreg2 using s, dec(3) append sortvar(l1.x z l.x t)")
    assert [row[0] for row in table(tmp_path / "s.txt")[2::2][:5]] == ["L.x", "z", "x", "L3.z", "_cons"]
    it.exec_line("reg y x t, r")
    it.exec_line("outreg2 using s, dec(3) append")
    # A later append keeps the sorted rows and puts its new term t before the constant.
    assert [row[0] for row in table(tmp_path / "s.txt")[2::2][:6]] == ["L.x", "z", "x", "L3.z", "t", "_cons"]


def test_asterisk_se_moves_the_stars_to_the_standard_error(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth shade, r")
    cells = expected_column(it.e, 3, nocons=True)
    it.exec_line("outreg2 using a, dec(3) nocons replace")
    it.exec_line("outreg2 using a, dec(3) nocons asterisk(se) append")
    rows = table(tmp_path / "a.txt")
    estimate, error = cells["depth"]
    stars = estimate[len(estimate.rstrip("*")):]
    assert stars  # depth is significant in the invented data
    assert rows[2] == ["depth", estimate, estimate.rstrip("*")]
    assert rows[3] == ["", error, error + stars]
    it.exec_line("outreg2 using a, dec(3) nocons append")
    assert len(table(tmp_path / "a.txt")[0]) == 4


def test_a_cell_starred_twice_is_not_read_back(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth shade, r")
    it.exec_line("outreg2 using a, dec(3) nocons replace")
    path = tmp_path / "a.txt"
    rows = table(path)
    assert rows[2][1].endswith("*")
    starred = rows[3][1] + "*"
    path.write_text(path.read_text("ascii").replace("\t" + rows[3][1] + "\n", "\t" + starred + "\n", 1), "ascii")
    assert starred in path.read_text("ascii")
    with pytest.raises(Unsupported, match="intact text table"):
        it.exec_line("outreg2 using a, dec(3) nocons append")


def test_a_tab_inside_ctitle_is_written_as_a_space(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth, r")
    it.exec_line('outreg2 using tab, ctitle("\t, All") dec(3) replace')
    assert table(tmp_path / "tab.txt")[1] == ["VARIABLES", " , All"]
