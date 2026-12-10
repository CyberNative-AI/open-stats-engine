"""Matching rules 8.2: what the open harness checks on the wording table, entry by entry.

Each entry needs a sample line below, written by us (no line here is copied from a log). A table entry without a
sample fails, so the check covers every entry of whichever table is installed. Two checks run on each sample:

1. the sample matches, is rewritten, and keeps its sequence of numeric tokens;
2. the same, with a digit inserted at every position of the sample: wherever the entry still matches, the rewrite
   keeps the numeric tokens of that variant.

An entry listed in TEXT_ONLY rewrites a line that never holds a number (its pattern is anchored at both ends with no
room for one); its sample has no numbers, and check 2 is what covers it. These are checks on samples, not a proof
over all lines."""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))

import logmatch as L  # noqa: E402

SAMPLES = {
    "merge-result-header": "    Result                      # of obs.",
    "merge-not-matched": "    not matched                         1,204",
    "merge-matched": "    matched                            38,417  (_merge==3)",
    "append-note-prefix": "(note: variable q12 was str9, now str24 to accommodate using data's values)",
    "coef-table-titles-t": "         y1 |      Coef.   Std. Err.      t    P>|t|     [95% Conf. Interval]",
    "coef-table-titles-z": "     passed |      Coef.   Std. Err.      z    P>|z|     [90% Conf. Interval]",
    "coef-table-titles-t-nolabel": "         y1 |      Coef.   Std. Err.      t    P>|t|     [95% Conf. Interval]",
    "coef-table-titles-z-nolabel": "     passed |      Coef.   Std. Err.      z    P>|z|     [90% Conf. Interval]",
    "cluster-note-label": "                         (Std. Err. adjusted for 1,317 clusters in town_id)",
    "panel-set-label": "       panel variable:  site2 (strongly balanced)",
    "time-set-label": "        time variable:  wave, 1984 to 2009, but with gaps",
    "delta-set-label": "                delta:  3 units",
    "iteration-ll-label": "Iteration 4:  Log pseudolikelihood = -2903.1185",
    "collinearity-note-period": "note: 2.region omitted because of collinearity",
    "summarize-header-std-dev": "    Variable |       Obs        Mean    Std. Dev.       Min        Max",
    "summarize-detail-wgt-label": "25%      2.3125            1.5       Sum of Wgt.         412",
    "summarize-detail-sd-label": "                        Largest       Std. Dev.      6.80125",
    "graph-export-written-in": "(file figures/rates_2019.png written in PNG format)",
    "replace-type-note-prefix": "income was str8 now str11",
    "graph-save-note-parens": "(file wave3_bars.gph saved)",
    "margins-header-label-pad": "2._at        : dose            =           4",
    "margins-dydx-wrt-label": "dy/dx w.r.t. : tenure 3.region",
    "margins-title-labels": "             |      dy/dx   Std. Err.      z    P>|z|     [90% Conf. Interval]",
    "xtreg-rsq-label": "R-sq:                                           Obs per group:",
    "xtreg-within-label": "     within  = 0.2716                                         min =          4",
    "xtreg-between-label": "     between = 0.0583                                         avg =        6.0",
    "xtreg-overall-label": "     overall = 0.1127                                         max =          8",
    # Invented lines for the rules .45 entries (table 42fe21f0).
    "f-header-dof-pad": "                                                F(  6,    289)      =      13.07",
    "ttest-header-titles": "   Group |     Obs        Mean    Std. Err.   Std. Dev.   [95% Conf. Interval]",
}
TEXT_ONLY = {"merge-result-header", "summarize-header-std-dev", "xtreg-rsq-label"}
NUMTOK = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:e[-+]\d+)?")


def numbers(line):
    return [t for t in NUMTOK.findall(line) if any(c.isdigit() for c in t)]


def test_every_entry_has_a_sample_and_keeps_its_numbers():
    assert L.WORDING, "wording table is empty"
    for eid, rx, rep in L.WORDING:
        literal = re.sub(r"\\\d", "", rx.pattern + rep)  # group references such as \1 are not literal digits
        assert not any(c.isdigit() for c in literal), f"{eid}: digit in regex or replacement"
        assert eid in SAMPLES, f"{eid}: no sample line in tests/unit/test_wording_table.py"
        line = SAMPLES[eid]
        assert rx.search(line), f"{eid}: sample does not match"
        out = rx.sub(rep, line)
        assert out != line, f"{eid}: sample not rewritten"
        assert numbers(out) == numbers(line), f"{eid}: numeric tokens changed: {line!r} -> {out!r}"
        assert bool(numbers(line)) != (eid in TEXT_ONLY), f"{eid}: a sample needs numbers unless the entry is TEXT_ONLY"


def test_a_digit_anywhere_in_a_sample_survives_the_rewrite():
    for eid, rx, rep in L.WORDING:
        line, matched = SAMPLES[eid], 0
        for i in range(len(line) + 1):
            variant = line[:i] + "7" + line[i:]
            if rx.search(variant):
                matched += 1
                assert numbers(rx.sub(rep, variant)) == numbers(variant), f"{eid}: digit at {i} changed"
        if eid in TEXT_ONLY:
            assert matched == 0, f"{eid}: TEXT_ONLY entry matched a line holding a digit"


def test_rewrite_reaches_the_new_wording():
    assert L.reword("    not matched                         1,204") == "    Not matched                         1,204"
    assert L.reword("    Result                      # of obs.") == "    Result Number of obs"


def test_declaration_labels_reach_the_new_wording_and_keep_the_years():
    if "time-set-label" not in {eid for eid, _, _ in L.WORDING}:
        pytest.skip("installed wording table predates the declaration-label entries (rules .12)")
    old = "        time variable:  wave, 1984 to 2009, but with gaps"
    new = " Time variable: wave, 1984 to 2009, but with gaps"
    assert L.reword(old).split() == new.split()
    assert L.line_cmp(new, old) == (True, 0)
    assert L.line_cmp(new, old, strict=True) == (False, 0)
    assert L.line_cmp(new, old.replace("2009", "2010")) == (False, 0)
    assert L.line_cmp("         Delta: 1 unit", "                delta:  2 units") == (False, 0)


def test_new_release_iteration_lines_reach_what_the_engine_prints():
    """iteration-ll-label: the line pads `Iteration N:` to two digit columns, so the new release's
    capital `Log` line, reworded, must equal the engine's own line at one and two digits (samples written by us)."""
    if "iteration-ll-label" not in {eid for eid, _, _ in L.WORDING}:
        pytest.skip("installed wording table predates iteration-ll-label (table c0ccba61)")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
    from ose.commands.logit import iteration_line

    for i, word, ll, new in [(0, "pseudolikelihood", -1384.2731, "Iteration 0:  Log pseudolikelihood = -1384.2731"),
                             (12, "likelihood", -3.2500417, "Iteration 12: Log likelihood = -3.2500417")]:
        ours = iteration_line(i, word, ll)
        assert L.reword(new) == ours.rstrip()
        assert L.line_cmp(new, ours) == (True, 0)
        assert L.reword(ours) == ours  # the engine's (old-release) form is left as printed
    one = iteration_line(0, "likelihood", -1384.2731)
    assert L.line_cmp("Iteration 1:  Log likelihood = -1384.2731", one)[0] is False
    assert L.line_cmp("Iteration 0:  Log pseudolikelihood = -1384.2731", one)[0] is False


def test_new_release_collinearity_note_reaches_what_the_engine_prints():
    """collinearity-note-period: the new release ends the built-in note with a period; the old release, reghdfe and the
    engine do not. Both sides are rewritten, so the engine's line is credited (headline, not strict) and a changed name,
    word or extra period is not (samples written by us)."""
    if "collinearity-note-period" not in {eid for eid, _, _ in L.WORDING}:
        pytest.skip("installed wording table predates collinearity-note-period (table af2ebe1a)")
    ours = "note: 3.district#c.year omitted because of collinearity"  # estimation.py / regress.py print_wrapped
    new = ours + "."
    assert L.line_cmp(new, ours) == (True, 0)
    assert L.line_cmp(new, ours, strict=True)[0] is False
    assert L.line_cmp(ours, ours) == (True, 0)
    assert L.line_cmp("note: 4.district#c.year omitted because of collinearity.", ours)[0] is False
    assert L.line_cmp(new + ".", ours)[0] is False
    assert L.line_cmp("note: 3.district#c.year omitted because of estimability.", ours)[0] is False


def test_older_xtreg_and_margins_labels_reach_what_the_engine_prints():
    """xtreg-*-label and margins-*: the older release's labels, reworded, credit the engine's own header lines (headline,
    not strict); a changed number is still a miss. The xtreg lines come from a fit on invented data."""
    ids = {eid for eid, _, _ in L.WORDING}
    if not {"xtreg-rsq-label", "xtreg-within-label", "margins-dydx-wrt-label", "margins-header-label-pad"} <= ids:
        pytest.skip("installed wording table predates the xtreg and margins label entries (table a5a0da5e)")
    sys.path.insert(0, os.path.dirname(__file__))
    from test_xtreg_fe import fe_panel, interpreter

    it, out = interpreter(fe_panel())
    it.exec_line("xtreg y x1 x2, fe vce(cluster g)")
    ours = out.getvalue().splitlines()
    header = next(line for line in ours if line.startswith("R-squared:"))
    old = header.replace("R-squared:", "R-sq:     ", 1)  # the older release pads the shorter label to the same column
    assert L.line_cmp(old, header) == (True, 0)
    for new_word, old_word in [("Within", "within"), ("Between", "between"), ("Overall", "overall")]:
        line = next(x for x in ours if x.startswith(f"     {new_word} "))
        older = line.replace(new_word, old_word, 1)
        assert L.line_cmp(older, line) == (True, 0)
        moved = re.sub(r"= (-?0?)\.(\d)", lambda m: f"= {m.group(1)}.{(int(m.group(2)) + 1) % 10}", older, count=1)
        assert moved != older and L.line_cmp(moved, line)[0] is False
    assert L.line_cmp("dy/dx w.r.t. : x1", "dy/dx wrt:  x1") == (True, 0)
    assert L.line_cmp("dy/dx w.r.t. : x2", "dy/dx wrt:  x1")[0] is False
    assert L.line_cmp("Model VCE    : Robust", "Model VCE: Robust") == (True, 0)


def test_older_summarize_detail_labels_reach_what_the_engine_prints(tmp_path):
    """summarize-detail-*: the older release's `Sum of Wgt.` and `Std. Dev.` beside the percentiles, reworded, credit the
    engine's own `summarize, detail` lines (headline, not strict); a changed number is still a miss. Invented data."""
    ids = {eid for eid, _, _ in L.WORDING}
    if not {"summarize-detail-wgt-label", "summarize-detail-sd-label"} <= ids:
        pytest.skip("installed wording table predates the summarize detail label entries (table 236dc46f)")
    sys.path.insert(0, os.path.dirname(__file__))
    from test_core import run

    _, out = run("set obs 9\ngen x = _n * _n / 4\nsummarize x, detail\n", tmp_path)
    ours = out.splitlines()
    for new, old in [("Sum of wgt.", "Sum of Wgt."), ("Std. dev.", "Std. Dev.")]:
        line = next(x for x in ours if new in x)
        older = line.replace(new, old, 1)
        assert older != line and L.line_cmp(older, line) == (True, 0)
        moved = re.sub(r"(\s)(\d)(\S*\s*)$", lambda m: f"{m.group(1)}{int(m.group(2)) % 9 + 1}{m.group(3)}", older, count=1)
        assert moved != older and L.line_cmp(moved, line)[0] is False


def test_older_graph_export_note_reaches_what_the_engine_prints(tmp_path):
    """graph-export-written-in: the older release's `(file … written in … format)`, reworded, credits the engine's own
    `file … saved as … format` line (graph.py); another file name or format is still a miss (samples written by us)."""
    if "graph-export-written-in" not in {eid for eid, _, _ in L.WORDING}:
        pytest.skip("installed wording table predates graph-export-written-in (table 10590dcc)")
    ours = "file figures/rates_2017.png saved as PNG format"
    old = "(file figures/rates_2017.png written in PNG format)"
    assert L.line_cmp(old, ours) == (True, 0)
    assert L.line_cmp(old.replace("2017", "2018"), ours)[0] is False
    assert L.line_cmp(old.replace("PNG format", "TIF format"), ours)[0] is False
    assert L.line_cmp(ours, ours) == (True, 0)
