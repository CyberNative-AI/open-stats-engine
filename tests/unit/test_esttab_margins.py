from io import StringIO
from math import erfc, sqrt
import shutil

import numpy as np
import pytest

from test_esttab import E
from test_esttab_tex import _compile_tex
from test_margins import fitted
from ose.errors import Unsupported
from ose.interp import Interp


def test_margin_post_preserves_estimation_sample_count(fitted):
    it, out, design = fitted
    it.dispatch("quietly eststo slope: margins, dydx(exposure) post")
    it.dispatch("esttab slope, se")
    assert it.estimates["slope"]["N"] == len(design) < it.ds.N
    assert next(row for row in out.getvalue().splitlines() if row.startswith("N ")).split() == [
        "N", str(len(design)),
    ]


def _store_margins(it):
    it.e = {"cmd": "margins", "_colnames": ["dose"], "_b": np.array([.2224]),
            "V": np.array([[.1 ** 2]]), "N": 89}
    it.dispatch("eststo slope")


def test_margins_tex_uses_normal_stars_formats_and_labels(tmp_path):
    it = Interp(cwd=str(tmp_path), out=StringIO())
    _store_margins(it)
    it.dispatch('esttab slope using results.tex, replace b( %12.3f ) se( %12.3f ) '
                'starlevels(* 0.10 ** 0.05 *** 0.01) title("Effects & uncertainty") '
                'varlabels(dose "Doses per week") coeflabels()')
    rows = (tmp_path / "results.tex").read_text().splitlines()
    assert rows[2] == r"\caption{Effects \& uncertainty}"
    assert rows[4:11] == [
        r" & (1) \\",
        r" &  \\",
        r"Doses per week & 0.222** \\",
        r" & (0.100) \\",
        r"N & 89 \\",
        E.SE_NOTE + r" \\",
        E.STAR_LEVELS_LEGEND + r" \\",
    ]


def test_explicit_stats_format_a_fit_with_adjusted_r_squared(tmp_path):
    it = Interp(cwd=str(tmp_path), out=StringIO())
    it.e = {"cmd": "regress", "_colnames": ["dose"], "_b": np.array([.2224]),
            "V": np.array([[.1 ** 2]]), "N": 89, "depvar": "score",
            "df_r": 87, "r2_a": .721}
    it.dispatch("eststo fit")
    it.dispatch('esttab using results.tex, se stats(N r2_a, fmt(0 2) labels("Count" "Adjusted fit"))')
    rows = (tmp_path / "results.tex").read_text().splitlines()
    assert rows[5:7] == [r"Count & 89 \\", r"Adjusted fit & 0.72 \\"]


def test_tex_order_and_notes_over_posted_margins(tmp_path):
    it = Interp(cwd=str(tmp_path), out=StringIO())
    posts = [
        (["1.treatment", "age", "income"], [.2224, -.0497, .1512], [.10, .07, .05], 89),
        (["1.treatment", "income"], [-.2901, .1007], [.10, .05], 72),
    ]
    for columns, effects, errors, count in posts:
        it.e = {"cmd": "margins", "_colnames": columns, "_b": np.array(effects),
                "V": np.diag(np.square(errors)), "N": count}
        it.dispatch("eststo")

    it.dispatch('esttab using results.tex, replace b(%12.3f) se(%12.3f) '
                'starlevels(* 0.10 ** 0.05 *** 0.01) stats(N r2_a, fmt(0 2) labels(N "Adj. R2")) '
                'title("Effects") order(treatment comparison income) '
                'varlabels(_cons Constant treatment Treatment missing Ignored 1.treatment "Factor & level" unused) '
                'addnotes("Delta method & 10% threshold." "Separate line.") coeflabels()')

    path = tmp_path / "results.tex"
    table = path.read_text().splitlines()
    start = table.index(r"\begin{tabular}{lrr}") + 1
    end = table.index(r"\end{tabular}")
    rows = [line.removesuffix(r" \\").split(" & ") for line in table[start:end]]
    assert rows[2:6] == [["Treatment", "", ""], ["", "", ""],
                         ["comparison", "", ""], ["", "", ""]]
    for i, (name, label) in enumerate([("income", "income"), ("1.treatment", r"Factor \& level"),
                                       ("age", "age")], start=2):
        expected_b, expected_se = [label], [""]
        for columns, effects, errors, _ in posts:
            if name not in columns:
                expected_b.append("")
                expected_se.append("")
                continue
            index = columns.index(name)
            effect, error = effects[index], errors[index]
            p = erfc(abs(effect / error) / sqrt(2))
            stars = "*" * sum(p < cut for cut in (.10, .05, .01))
            expected_b.append(f"{effect:.3f}{stars}")
            expected_se.append(f"({error:.3f})")
        row = 2 + 2 * i
        assert rows[row:row + 2] == [expected_b, expected_se]
    assert rows[12:14] == [["N", "89", "72"], ["Adj. R2", "", ""]]
    assert table[end + 1:] == [
        r"\par\smallskip", r"\begingroup\footnotesize",
        r"Delta method \& 10\% threshold.\par", r"Separate line.\par",
        r"\endgroup", r"\end{table}",
    ]
    if pdflatex := shutil.which("pdflatex"):
        _compile_tex(pdflatex, path)


def test_tex_order_keeps_constant_last_among_unlisted_rows(tmp_path):
    it = Interp(cwd=str(tmp_path), out=StringIO())
    for columns, effects in [(["dose", "_cons"], [.21, 1.4]), (["dose", "age", "_cons"], [.19, .03, 1.1])]:
        it.e = {"cmd": "regress", "_colnames": columns, "_b": np.array(effects),
                "V": np.diag(np.full(len(columns), .01)), "N": 50, "df_r": 47, "depvar": "y"}
        it.dispatch("eststo")
    it.dispatch("esttab using results.tex, replace se order(dose)")
    table = (tmp_path / "results.tex").read_text().splitlines()
    start = table.index(r"\begin{tabular}{lrr}") + 1
    labels = [line.split(" & ")[0] for line in table[start:table.index(r"\end{tabular}")]]
    assert labels[2:8:2] == ["dose", "age", r"\_cons"]


@pytest.mark.parametrize(("options", "message"), [
    ("s(N r2_a, fmt(%9.0f %9.3f))", "r2_a"),
    ("order(dos*)", r"order\(\) requires exact coefficient names"),
    ("order(eq:dose)", r"order\(\) requires exact coefficient names"),
    ("varlabels(dose Dose, prefix(Effect))", "coefficient-label pairs"),
    ("varlabels(other Label dose)", "missing label for dose"),
    ("order(absent) varlabels(other Label absent)", "missing label for absent"),
    ("addnotes", r"addnotes\(\) requires note text"),
    ("addnotes()", r"addnotes\(\) requires note text"),
    ('coeflabels(dose "Doses")', "nonempty argument"),
    ("starlevels(* 0.10 ** 0.05)", "pinned cuts"),
])
def test_unwitnessed_tex_forms_leave_destination_untouched(tmp_path, options, message):
    out = StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    _store_margins(it)
    path = tmp_path / "results.tex"
    path.write_bytes(b"previous table")
    with pytest.raises(Unsupported, match=message):
        it.dispatch(f"esttab slope using results.tex, replace se {options}")
    assert path.read_bytes() == b"previous table"
    assert out.getvalue() == ""


@pytest.mark.parametrize("b, se, refuses", [
    (.332, .0577, False), (-.00696, .0487, False),
    (123.4, .5, True), (1234.5, 50., True), (.5, 1.2, True), (.0000123, .01, True), (0., .05, True),
])
def test_screen_refuses_magnitudes_outside_witnessed_cells(b, se, refuses):
    out = StringIO()
    it = Interp(out=out)
    it.e = {"cmd": "margins", "_colnames": ["treated"], "_b": np.array([b]),
            "V": np.array([[se ** 2]]), "N": 100}
    it.dispatch("eststo m1")
    if refuses:
        with pytest.raises(Unsupported, match="witnessed magnitude range"):
            it.dispatch("esttab m1, se")
        assert "treated" not in out.getvalue()
    else:
        it.dispatch("esttab m1, se")
        assert f"{b:#.3g}" in out.getvalue()
