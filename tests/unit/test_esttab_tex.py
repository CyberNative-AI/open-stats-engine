"""File-note witnesses: Dataverse 7240177:410–411, 548, 695–696, 839–840."""

from io import StringIO
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from test_esttab import CALL, _cached, compare_esttab_notes
from ose.dataset import Dataset, Variable
from ose.errors import StataError, Unsupported
from ose.interp import Interp


LABEL = "Sample & % $ # _ { } ~ ^ " + chr(92)
ESCAPED = r"Sample \& \% \$ \# \_ \{ \} \textasciitilde{} \textasciicircum{} \textbackslash{}"


def _model(kind, depvar, names, coefficients, n):
    e = {"cmd": kind, "depvar": depvar, "N": n, "_colnames": names,
         "_b": np.array(coefficients), "V": np.eye(len(names))}
    if kind != "logit":
        e.update(df_r=3, r2_a=0.5)
    if kind == "reghdfe":
        e["_fullnames"] = names
    return e


@pytest.fixture
def session(tmp_path):
    out = StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.ds = Dataset([Variable("signal", "double", np.array([1., 2., 3.]), label=LABEL)])
    it.e = _model("regress", "manual", ["signal", "_cons"], [9., 9.], 3)
    it.dispatch("estimates store side")
    it.e = _model("logit", "first_outcome", ["signal", "_cons"], [2.2, 0.], 18)
    it.dispatch("eststo")
    it.e = _model("regress", "second_outcome", ["signal", "extra_var", "_cons"], [2.2, -1., 0.], 7)
    it.dispatch("eststo")
    out.seek(0)
    out.truncate()
    return it, out


def test_tex_uses_eststo_order_and_escapes_latex_text(session, tmp_path):
    it, out = session
    it.dispatch(f'esttab using "my table.tex", label title("{LABEL}") replace se')
    assert out.getvalue().splitlines() == [
        "(file my table.tex not found)", "(output written to my table.tex)",
    ]
    rows = (tmp_path / "my table.tex").read_text().splitlines()
    assert rows == [
        r"\begin{table}", r"\centering", r"\caption{" + ESCAPED + "}", r"\begin{tabular}{lrr}",
        r" & (1) & (2) \\",
        r" & first\_outcome & second\_outcome \\",
        ESCAPED + r" & 2.2000* & 2.2000 \\",
        r" & (1.0000) & (1.0000) \\",
        r"extra\_var &  & -1.0000 \\",
        r" &  & (1.0000) \\",
        r"\_cons & 0.0000 & 0.0000 \\",
        r" & (1.0000) & (1.0000) \\",
        r"N & 18 & 7 \\",
        r"Standard errors in parentheses \\",
        r"* p<0.05, ** p<0.01, *** p<0.001 \\",
        r"\end{tabular}", r"\end{table}",
    ]


def test_tex_stars_follow_the_star_option(session, tmp_path):
    """No star(): * 0.05 ** 0.01 *** 0.001 (census, Dataverse 7077429:1035). The pinned star() keeps its cuts."""
    it, _ = session
    it.dispatch("esttab using pinned.tex, replace se star(* 0.1 ** 0.05 *** 0.01)")
    rows = (tmp_path / "pinned.tex").read_text().splitlines()
    assert r"signal & 2.2000** & 2.2000 \\" in rows
    assert r"* p<0.1, ** p<0.05, *** p<0.01 \\" in rows


def test_tex_nomtitles_omits_only_the_outcome_names(session, tmp_path):
    """The open EX9SDT Main Paper call uses nomtitles (log 10871674:243–256)."""
    it, out = session
    it.dispatch('esttab using titles.tex, se replace title("Results")')
    it.dispatch('esttab using no_titles.tex, se replace title("Results") nomtitles')

    with_titles = (tmp_path / "titles.tex").read_text().splitlines()
    without_titles = (tmp_path / "no_titles.tex").read_text().splitlines()
    title_row = r" & first\_outcome & second\_outcome \\"
    assert title_row in with_titles
    assert r" & (1) & (2) \\" in without_titles
    assert without_titles == [line for line in with_titles if line != title_row]
    assert out.getvalue().splitlines()[-2:] == [
        "(file no_titles.tex not found)", "(output written to no_titles.tex)",
    ]


def test_tex_order_keeps_first_occurrence_of_each_name(session, tmp_path):
    """EX9SDT repeats a name. The emitted order is the engine's layout."""
    it, _ = session
    it.dispatch("esttab using repeated.tex, se order(extra_var missing signal extra_var missing)")
    it.dispatch("esttab using distinct.tex, se order(extra_var missing signal)")

    repeated = tmp_path / "repeated.tex"
    assert repeated.read_bytes() == (tmp_path / "distinct.tex").read_bytes()
    labels = [row.split(" & ", 1)[0] for row in repeated.read_text().splitlines()
              if " & " in row and not row.startswith(" & ")]
    assert labels == [r"extra\_var", "missing", "signal", r"\_cons", "N"]


def _compile_tex(pdflatex, source):
    directory = source.parent
    (directory / "wrapper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n"
        f"\\input{{{source.name}}}\n"
        "\\end{document}\n"
    )
    result = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape",
                             "wrapper.tex"], cwd=directory, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Float too large" not in result.stdout
    assert (directory / "wrapper.pdf").read_bytes().startswith(b"%PDF-")


def test_tex_compiles_with_pdflatex(session, tmp_path):
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        pytest.skip("pdflatex is unavailable")
    it, _ = session
    it.dispatch(f'esttab using data.tex, label title("{LABEL}") replace se')
    _compile_tex(pdflatex, tmp_path / "data.tex")


@pytest.mark.parametrize("kind", ["csv", "rtf", "tex"])
def test_file_notes_follow_existence_and_replace(session, tmp_path, kind, monkeypatch):
    it, out = session
    if kind == "csv":
        it.e = _model("reghdfe", "synthetic", ["signal", "_cons"], [2.2, 0.], 3)
        it.dispatch("estimates store m1")
        it.dispatch("estimates store m2")
        call, target = CALL, "out.csv"
    elif kind == "rtf":
        it.dispatch("estpost summarize signal")
        call, target = 'esttab using out.rtf, replace cells("mean")', "out.rtf"
    else:
        call, target = "esttab using out.tex, se replace", "out.tex"
    path = tmp_path / target
    monkeypatch.delattr("os.link", raising=False)
    no_replace = call.replace("replace", "")
    pos = out.tell()
    it.dispatch(no_replace)
    assert out.getvalue()[pos:].splitlines() == [f"(output written to {target})"]
    original = path.read_bytes()
    pos = out.tell()
    with pytest.raises(StataError, match="already exists") as error:
        it.dispatch(no_replace)
    assert error.value.rc == 602
    assert out.tell() == pos and path.read_bytes() == original

    it.dispatch(call)
    assert out.getvalue()[pos:].splitlines() == [f"(output written to {target})"]
    assert path.read_bytes() == original
    path.unlink()
    pos = out.tell()
    it.dispatch(call)
    assert out.getvalue()[pos:].splitlines() == [
        f"(file {target} not found)", f"(output written to {target})",
    ]
    assert path.read_bytes() == original


@pytest.mark.parametrize("call, message", [
    ("esttab using out.tex, replace", "without se"),
    ("esttab using out.tex, se keep(signal)", "option keep"),
    ("esttab using out.tex, se label(yes)", "label() with an argument"),
    ("esttab using out.tex, se nomtitles()", "nomtitles() with an argument"),
    ("esttab using out.tex, se nomtitles(yes)", "nomtitles() with an argument"),
    ("esttab using out.tex, se nomtitles mtitle(First Second)", "both nomtitles and mtitle()"),
    ("esttab using out.tex, se nomtitles mtitles(First Second)", "option mtitles"),
    ("esttab using out.tex, se order()", "order() requires exact coefficient names"),
    ("esttab using out.tex, se s(N r2_a, fmt(%9.0f %9.2f %9.4f))", "pinned formats"),
    ("esttab using out.tex, se s(N r2_a, fmt(%9.0f %9.4f %9.4f))", "adjusted R-squared unavailable"),
    ("esttab using out.tex trailing, se", "single filename"),
    ("esttab missing using out.tex, se", "no stored estimate"),
])
def test_tex_refuses_unsupported_forms_without_writing(session, tmp_path, call, message):
    it, out = session
    with pytest.raises(Unsupported) as error:
        it.dispatch(call)
    assert message in str(error.value)
    assert not out.getvalue() and not (tmp_path / "out.tex").exists()


def test_tex_never_falls_back_to_active_or_manually_stored_models(session, tmp_path):
    it, out = session
    it.dispatch("eststo clear")
    with pytest.raises(Unsupported, match="requires stored eststo models"):
        it.dispatch("esttab using out.tex, se replace")
    assert not out.getvalue() and not (tmp_path / "out.tex").exists()
    it.dispatch("esttab side using out.tex, se")
    assert r" & manual \\" in (tmp_path / "out.tex").read_text()


def test_open_appendix_tex_blocks(tmp_path):
    import cases as C
    import run as R

    case_id = "dv-5T2U2K-Replication_Appendix"
    case = C.load(Path(__file__).resolve().parents[1] / "cases" / "open" / (case_id + ".json"))
    if not all(_cached(entry) for entry in case["files"] + [case["expected_log"]]):
        pytest.skip("case files not in the cache (no network in unit tests)")
    result = R.run_case(case, str(tmp_path))
    actual = (tmp_path / (case_id + ".transcript.log")).read_text()
    compare_esttab_notes(R, C.expected_text(case), actual)
    stop, = [row for row in result["commands"] if row["cls"] == "UNSUPPORTED"]
    assert result["exit"] == 2 and stop["cmd"].startswith("grc1leg ")
    tables = list((tmp_path / case_id).glob("*.tex"))
    assert len(tables) == 4
    pdflatex = shutil.which("pdflatex")
    if pdflatex:
        _compile_tex(pdflatex, max(tables, key=lambda table: len(table.read_text().splitlines())))
