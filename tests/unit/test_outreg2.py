"""Replace and append clustered regressions without losing a written column."""
import io
import re

import numpy as np
import pytest

from ose import commands  # noqa: F401 (registers commands)

from ose.dataset import Dataset, Variable
from ose.errors import StataError, Unsupported
from ose.interp import Interp


def session(tmp_path):
    stream = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=stream)
    data = {name: [] for name in ("yield_a", "yield_b", "depth", "shade", "plot_id")}
    shifts = [(-2, 2, 0), (0, -1, 2), (1, 0, -1), (-1, -2, 1), (2, 0, -2), (0, 1, 0)]
    for plot, (level_error, depth_error, shade_error) in enumerate(shifts, 1):
        for depth in (-1, 1):
            for shade in (-1, 1):
                error = level_error + depth_error * depth
                point = (7.25 + 2.5 * depth + error,
                         6.75 - 1.25 * depth + 3.75 * shade + error + shade_error * shade,
                         depth, shade, plot)
                for values, value in zip(data.values(), point):
                    values.append(value)
    it.ds = Dataset([Variable(name, "double", np.array(values, dtype=float)) for name, values in data.items()])
    return it, stream


def export(it, mode, name='"Field models"'):
    it.exec_line(f"outreg2 using {name}, {mode} bd(2) word sd(4) lab "
                 "rd(3) alpha(.02,.06,.11) symbol(**,*,+)")


def cells(path):
    # Look only at visible cells, even if the RTF also stores append state.
    return [re.findall(r"\\(?:qc|ql) (.*?)\\cell", line)
            for line in path.read_text("ascii").splitlines() if line.startswith(r"\trowd")]


def test_cold_append_preserves_each_model_and_places_new_rows(tmp_path):
    first, out = session(tmp_path)
    path = tmp_path / "Field models.rtf"
    first.exec_line("reg yield_a depth, cluster(plot_id)")
    export(first, "replace")
    before = cells(path)
    assert out.getvalue().endswith("Field models.rtf\ndir : seeout\n")

    second, _ = session(tmp_path)
    second.exec_line("reg yield_b depth shade, cluster(plot_id)")
    export(second, "append", '"Field models.rtf"')
    after = cells(path)
    assert after[0] == ["", "(1)", "(2)"]
    assert before[:2] == [["", "(1)"], ["VARIABLES", "yield_a"]]
    assert after[1] == ["VARIABLES", "yield_a", "yield_b"]
    assert [part[:2] for part in after[:2] + after[2:4] + after[6:]] == before
    assert after[2][1].startswith("2.50")
    assert after[2][2].startswith("-1.25")
    assert after[4][0:2] == ["shade", ""]
    assert after[4][2].startswith("3.75")
    assert after[5][0:2] == ["", ""]
    assert after[5][2].startswith("(")
    assert after[-2] == ["Observations", "24", "24"]
    assert after[-1][1] != after[-1][2]

    export(second, "replace")
    numbers, titles, depth_row = cells(path)[:3]
    assert numbers == ["", "(1)"] and titles == ["VARIABLES", "yield_b"]
    assert depth_row[1].startswith("-1.25")


def test_refuses_wrong_target_or_edited_table_without_a_partial_write(tmp_path, monkeypatch):
    it, out = session(tmp_path)
    path = tmp_path / "Field models.rtf"
    it.exec_line("reg yield_a depth, cluster(plot_id)")
    with pytest.raises(Unsupported, match="existing table"):
        export(it, "append")
    with pytest.raises(Unsupported, match="local filename"):
        export(it, "replace", "../neighbor")
    export(it, "replace")
    original = path.read_bytes()
    edited = original.replace(b"2.50", b"2.51", 1)
    assert edited != original
    path.write_bytes(edited)

    before = out.getvalue()
    with pytest.raises(Unsupported, match="intact table"):
        export(it, "append")
    assert path.read_bytes() == edited
    link = tmp_path / "alias.rtf"
    link.symlink_to(path)
    with pytest.raises(Unsupported, match="regular local file"):
        export(it, "append", "alias")
    assert path.read_bytes() == edited

    def broken_write(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr("ose.commands.outreg2.write_output", broken_write)
    with pytest.raises(StataError, match="could not write"):
        export(it, "replace")
    assert path.read_bytes() == edited
    assert out.getvalue() == before


def paragraphs(path):
    text = path.read_text("ascii")
    return [line[len(r"\pard"):-len(r"\par")].replace(r"\sb120", "").strip() for line in text.splitlines()
            if line.startswith(r"\pard") and line.endswith(r"\par")]


def eight_models(tmp_path, first_alpha="alpha(.02,.06,.11)", later_alpha=None):
    path = tmp_path / "Field models.rtf"
    for n in range(8):
        it, _ = session(tmp_path)
        it.exec_line("reg yield_a depth, cluster(plot_id)" if n % 2 == 0
                     else "reg yield_b depth shade, cluster(plot_id)")
        alpha = first_alpha if n == 0 else (later_alpha or first_alpha)
        it.exec_line(f'outreg2 using "Field models", {"replace" if n == 0 else "append"} bd(2) word '
                     f"sd(4) lab rd(3) {alpha} symbol(**,*,+)")
    return path


def test_replace_and_seven_appends_write_each_note_exactly_once(tmp_path):
    path = eight_models(tmp_path)
    table = cells(path)
    assert table[0] == ["", *(f"({i})" for i in range(1, 9))]
    assert table[1] == ["VARIABLES", *("yield_a" if n % 2 == 0 else "yield_b" for n in range(8))]
    assert paragraphs(path) == ["Robust standard errors in parentheses",
                                "** p<0.02, * p<0.06, + p<0.11"]
    text = path.read_text("ascii")
    assert text.count("Robust standard errors") == 1 and text.count("p<0.11") == 1
    # The notes follow the last footer row and are not table cells.
    assert table[-1][0] == "R-squared" and all("p<" not in cell for row in table for cell in row)
    # Estimates of the first and second model do not move when later columns are appended.
    two = tmp_path / "two"
    two.mkdir()
    for n in range(2):
        it, _ = session(two)
        it.exec_line("reg yield_a depth, cluster(plot_id)" if n == 0 else "reg yield_b depth shade, cluster(plot_id)")
        it.exec_line('outreg2 using "Field models", ' + ("replace" if n == 0 else "append")
                     + " bd(2) word sd(4) lab rd(3) alpha(.02,.06,.11) symbol(**,*,+)")
    short = cells(two / "Field models.rtf")
    assert [row[:3] for row in table] == short


def test_legend_comes_from_the_replace_call_and_is_repaired_once(tmp_path):
    path = eight_models(tmp_path, "alpha(.01,.05,.1)", "alpha(.03,.07,.12)")
    assert paragraphs(path)[1] == "** p<0.01, * p<0.05, + p<0.1"
    assert "p<0.03" not in path.read_text("ascii")
    # Appended columns still use their own cut-offs for the marks; only the legend is inherited.
    again = eight_models(tmp_path, "alpha(.02,.06,.11)", "alpha(.02,.06,.11)")
    assert paragraphs(again)[1] == "** p<0.02, * p<0.06, + p<0.11"
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth, cluster(plot_id)")
    it.exec_line('outreg2 using "Field models", replace bd(2) word sd(4) lab rd(3) '
                 "alpha(0.010, 0.05, 1) symbol(**,*,+)")
    assert paragraphs(path)[1] == "** p<0.010, * p<0.05, + p<1"


def test_suppressed_notes_and_odd_alpha_text_are_refused_without_a_write(tmp_path):
    it, _ = session(tmp_path)
    it.exec_line("reg yield_a depth, cluster(plot_id)")
    for options in ("nonotes", "addnote(x)"):
        with pytest.raises((Unsupported, StataError)):
            it.exec_line(f'outreg2 using "Field models", replace bd(2) word sd(4) lab rd(3) '
                         f"alpha(.02,.06,.11) symbol(**,*,+) {options}")
    for alpha in ("1e-2,.06,.11", "0_1,.06,.11", ".02,.06,"):
        with pytest.raises(Unsupported):
            it.exec_line('outreg2 using "Field models", replace bd(2) word sd(4) lab rd(3) '
                         f"alpha({alpha}) symbol(**,*,+)")
    assert not (tmp_path / "Field models.rtf").exists()


def test_append_refuses_a_table_whose_note_was_edited_or_deleted(tmp_path):
    path = eight_models(tmp_path)
    original = path.read_bytes()
    for old, new in ((b"Robust standard errors", b"Standard errors"), (b"p<0.06", b"p<0.05")):
        assert old in original
        path.write_bytes(original.replace(old, new, 1))
        it, _ = session(tmp_path)
        it.exec_line("reg yield_a depth, cluster(plot_id)")
        with pytest.raises(Unsupported, match="intact table"):
            export(it, "append", '"Field models.rtf"')
    kept = original.replace(b"\\pard\\sb120 Robust standard errors in parentheses\\par\n", b"", 1)
    assert kept != original
    path.write_bytes(kept)
    with pytest.raises(Unsupported, match="intact table"):
        export(it, "append", '"Field models.rtf"')
    assert path.read_bytes() == kept


def test_header_row_names_each_dependent_variable_and_its_label(tmp_path):
    # Two outcomes alternate; a label replaces the name, an empty one does not.
    path = tmp_path / "Field models.rtf"
    label = "Yield, B {kg} \\ ha"
    for n in range(4):
        it, _ = session(tmp_path)
        if n in (1, 3):
            it.ds.var("yield_b").label = label
        it.exec_line("reg yield_a depth, cluster(plot_id)" if n % 2 == 0
                     else "reg yield_b depth shade, cluster(plot_id)")
        export(it, "replace" if n == 0 else "append", '"Field models.rtf"')
    text = path.read_text("ascii")
    escaped = r"Yield, B \{kg\} \\ ha"
    assert cells(path)[1] == ["VARIABLES", "yield_a", escaped, "yield_a", escaped]
    # The title row sits between the model numbers and the first coefficient, under one rule.
    rows = [line for line in text.splitlines() if line.startswith(r"\trowd")]
    assert rows[0].count(r"\clbrdrt") == 5 and r"\clbrdrb" not in rows[0]
    assert r"\clbrdrb\brdrs\brdrw10" in rows[1] and r"\clbrdrt" not in rows[1]
    assert r"\clbrdrb" not in rows[2]


def test_header_title_must_be_the_dependent_variable_and_stay_intact(tmp_path):
    it, _ = session(tmp_path)
    it.ds.var("yield_a").label = "caf\u00e9"
    it.exec_line("reg yield_a depth, cluster(plot_id)")
    with pytest.raises(Unsupported, match="printable ASCII"):
        export(it, "replace")
    assert not (tmp_path / "Field models.rtf").exists()

    it.ds.var("yield_a").label = ""
    export(it, "replace")
    path = tmp_path / "Field models.rtf"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"yield_a", b"yield_b", 1))
    with pytest.raises(Unsupported, match="intact table"):
        export(it, "append", '"Field models.rtf"')
    path.write_bytes(original)
    export(it, "append", '"Field models.rtf"')
    assert cells(path)[1] == ["VARIABLES", "yield_a", "yield_a"]
