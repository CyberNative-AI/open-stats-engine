"""Rules 2026-11-24.34, section 8.2: the wording table's context column and the old coefficient-table titles.

An old-release title (`Coef.   Std. Err. ... [95% Conf. Interval]`) is read by what is directly above it on the same side:
a blank-stub row at the same `|` column labelled Robust / AI robust / Linearized -> lowercase `std. err.`; no such row
-> capital `Std. err.`; a blank-stub row with any other label -> no rewrite (a miss). Samples are written for this file
(no line is copied from a log). Needs the installed table to carry the context column (table 0.34); run it alone:
    python3 -m pytest tests/unit/test_logmatch_titlecase.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import logmatch as L  # noqa: E402

if "coef-table-titles-t-nolabel" not in {eid for eid, _, _ in L.WORDING}:
    pytest.skip("installed wording table predates the context column (rules .34)", allow_module_level=True)

COL = 13  # the `|` of every table line below sits at this column


def row(stub, rest):
    return stub.rjust(COL - 1) + " |" + rest


def title(old=True, t="t", cap=False, split=False):
    lead = row("mpg", "")
    if old:
        head = f"      Coef.   Std. Err.      {t}    P>|{t}|"
        return lead + head + ("   " + "  [95% Con" + " " * 12 + "f. Interval]" if split else "     [95% Conf. Interval]")
    se = "Std. err." if cap else "std. err."
    return lead + f" Coefficient  {se}      {t}    P>|{t}|     [95% conf. interval]"


def stub(label, col=COL):
    return " " * col + "|" + " " * 15 + label


RULE = "-" * 13 + "+" + "-" * 66


def cmp_(exp, act):
    """lines_cmp on two outputs, the shape the scorer uses."""
    return L.lines_cmp(exp, act)


@pytest.mark.parametrize("t", ["t", "z"])
@pytest.mark.parametrize("label", ["Robust", "AI robust", "Linearized"])
def test_variance_row_above_gives_lowercase(t, label):
    old = [stub(label), title(True, t)]
    assert cmp_(old, [stub(label), title(False, t, cap=False)]) == (True, 0)
    assert cmp_(old, [stub(label), title(False, t, cap=True)])[0] is False
    assert L.block_diff(_Blk(old), _Blk([stub(label), title(False, t, cap=True)])).startswith("line 2:")


@pytest.mark.parametrize("t", ["t", "z"])
@pytest.mark.parametrize("above", [RULE, "", None])
def test_no_variance_row_gives_capital(t, above):
    old = [title(True, t)] if above is None else [above, title(True, t)]
    new = lambda cap: ([title(False, t, cap=cap)] if above is None else [above, title(False, t, cap=cap)])
    assert cmp_(old, new(True)) == (True, 0)
    assert cmp_(old, new(False))[0] is False


@pytest.mark.parametrize("t", ["t", "z"])
@pytest.mark.parametrize("label", ["Het-corrected", "Drisc/Kraay", "robust", "Robust SE"])
def test_other_label_gets_no_rewrite(t, label):
    old = [stub(label), title(True, t)]
    for cap in (True, False):
        assert cmp_(old, [stub(label), title(False, t, cap=cap)])[0] is False
    assert L.reword(old[1], old[0]) == old[1]  # neither entry fires


def test_variance_row_at_another_column_counts_as_no_variance_row():
    old = [stub("Robust", COL + 2), title(True, "t")]
    assert cmp_(old, [stub("Robust", COL + 2), title(False, "t", cap=True)]) == (True, 0)
    assert cmp_(old, [stub("Robust", COL + 2), title(False, "t", cap=False)])[0] is False
    old = [stub("Robust", COL - 1), title(True, "t")]
    assert cmp_(old, [stub("Robust", COL - 1), title(False, "t", cap=True)]) == (True, 0)


def test_a_data_row_above_is_not_a_stub_row():
    above = row("mpg", "     -.0601   .0100") + "  Robust"
    assert L.reword(title(True), above).split() == title(False, cap=True).split()
    assert L.reword(title(True), row("", "     Robust")).split() == title(False, cap=False).split()  # blank stub, same column


def test_the_line_above_is_the_sides_own_not_the_partners():
    # Both sides old-style: the expected side has Robust above, the other side a rule. Each side is read on its own.
    t = title(True)
    assert L.line_cmp(t, t, above=(stub("Robust"), RULE))[0] is False
    assert L.line_cmp(t, t, above=(stub("Robust"), stub("Robust"))) == (True, 0)
    assert L.line_cmp(t, t, above=(RULE, RULE)) == (True, 0)
    # and lines_cmp passes each side's own previous line
    assert cmp_([stub("Robust"), t], [RULE, t])[0] is False


def test_title_wrapped_by_the_older_log_is_read_with_the_split():
    old_wrapped = title(True, "t", split=True)
    assert "Con" in old_wrapped and "f. Interval]" in old_wrapped and "Conf." not in old_wrapped
    assert cmp_([RULE, old_wrapped], [RULE, title(False, "t", cap=True)]) == (True, 0)
    assert cmp_([stub("Robust"), title(True, "z", split=True)], [stub("Robust"), title(False, "z", cap=False)]) == (True, 0)
    assert cmp_([RULE, old_wrapped], [RULE, title(False, "t", cap=False)])[0] is False


def test_numbers_after_the_title_are_still_compared():
    body_a, body_b = row("mpg", "     -.0601   .0100  -6.01   0.000"), row("mpg", "     -.0601   .0100  -6.35   0.000")
    assert cmp_([RULE, title(True), body_a], [RULE, title(False, cap=True), body_a]) == (True, 0)
    assert cmp_([RULE, title(True), body_a], [RULE, title(False, cap=True), body_b])[0] is False


def test_strict_layout_does_not_use_the_table():
    assert L.line_cmp(title(True), title(False, cap=True), strict=True, above=(RULE, RULE))[0] is False


def test_entry_without_a_condition_is_read_as_before(tmp_path):
    table = tmp_path / "t.tsv"
    table.write_text("plain\t^(\\s*)not matched\\b\t\\1Not matched\tev\n"
                     "cond\t^(\\s*)old label\\b\t\\1New label\tev\tabove=nostub\n"
                     "cond2\t^(.*\\|\\s+)old two\\b\t\\1New two\tev\tabove=stub:A|B\n"
                     "empty\t^(\\s*)old three\\b\t\\1New three\tev\t\n")
    rows, ctx, _ = L._load_wording(str(table))
    assert [r[0] for r in rows] == ["plain", "cond", "cond2", "empty"]
    assert set(ctx) == {"cond", "cond2"}
    saved = L.WORDING, L.WORDING_CONTEXT
    L.WORDING, L.WORDING_CONTEXT = rows, ctx
    try:
        # no condition (no fifth column, or an empty one): the same result whatever is above
        for above in (None, "|", "   |  A", "anything"):
            assert L.reword("  not matched", above) == "  Not matched"
            assert L.reword("  old three", above) == "  New three"
        assert L.reword("  old label", None) == "  New label"        # nostub: nothing above
        assert L.reword("  old label", "  x |  A") == "  New label"   # nostub: no `|` at its column (none on this line)
        line = "   | old two"
        assert L.reword(line, "   |  A") == "   | New two"
        assert L.reword(line, "   |  B") == "   | New two"
        assert L.reword(line, "   |  C") == line
        assert L.reword(line, "  |  A") == line   # other column
        assert L.reword(line, None) == line
    finally:
        L.WORDING, L.WORDING_CONTEXT = saved


def test_an_unreadable_context_is_refused(tmp_path):
    table = tmp_path / "t.tsv"
    table.write_text("x\t^a\tb\tev\tabove=somewhere\n")
    with pytest.raises(ValueError):
        L._load_wording(str(table))


class _Blk:
    def __init__(self, lines):
        self.out = self.plain = lines
