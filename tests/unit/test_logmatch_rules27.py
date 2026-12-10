"""Rules 2026-11-24.27, section 8.5: the missing-file note before a write note is optional."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
sys.path.insert(0, os.path.dirname(__file__))
import logmatch as L  # noqa: E402
from test_logmatch_rules2 import _log  # noqa: E402

CMD = "esttab m1 using t.tex, replace"

# (name, write note) for every class the rule lists
CLASSES = [
    ("t.tex", "(output written to t.tex)"),
    ("t.dta", "file t.dta saved"),
    ("t.gph", "(file t.gph saved)"),
    ("t.pdf", "file t.pdf saved as PDF format"),
    ("t.eps", "(file t.eps written in EPS format)"),
]


def _row(exp_lines, act_lines, cmd=CMD):
    rows = L.match_logs(_log((cmd, exp_lines)), _log((cmd, act_lines)), exit_code=0)
    return rows[0]


def test_every_listed_class_matches_with_and_without_the_line_on_either_side():
    for name, note in CLASSES:
        for pre in (f"(file {name} not found)", f"(note: file {name} not found)"):
            for exp, act in (([pre, note], [note]), ([note], [pre, note]), ([pre, note], [pre, note])):
                r = _row(exp, act)
                assert r["cls"] == "MATCH" and r["ok"] and r["strict"] is True, (pre, note, exp, act)
    # the two release forms of the line are one line for the rule
    r = _row(["(file t.tex not found)", "(output written to t.tex)"],
             ["(note: file t.tex not found)", "(output written to t.tex)"])
    assert r["cls"] == "MATCH"


def test_other_missing_file_lines_stay_exact():
    # a blank line between is not "directly followed"
    assert _row(["(file t.tex not found)", "", "(output written to t.tex)"], ["", "(output written to t.tex)"])["cls"] == "WRONG"
    # a missing-file line with no write note after it (postfile, a tempfile never saved, margins) stays exact
    assert _row(["(file /a/b/S_01234.000002 not found)", "x"], ["x"])["cls"] == "WRONG"
    assert _row(["(file t.tex not found)", "(Created by command margins)"], ["(Created by command margins)"])["cls"] == "WRONG"
    # a different NAME in the write note
    assert _row(["(file t.tex not found)", "(output written to u.tex)"], ["(output written to u.tex)"])["cls"] == "WRONG"
    # a note line that is not the missing-file line is never dropped
    assert _row(["(file t.tex not found)", "(output written to t.tex)"], ["(file t.tex not found)"])["cls"] == "WRONG"
    assert _row(["(output written to t.tex)"], [])["cls"] == "WRONG"
    assert _row(["x", "(output written to t.tex)"], ["(output written to t.tex)"])["cls"] == "WRONG"


def test_dta_format_note_is_not_a_listed_class():
    # `file NAME saved as .dta format` shows one form only in the open list, so its missing-file line stays exact.
    for pre in ("(file t.dta not found)", "(note: file t.dta not found)"):
        r = _row([pre, "file t.dta saved as .dta format"], ["file t.dta saved as .dta format"], cmd="save t, replace")
        assert r["cls"] == "WRONG", pre


def test_each_missing_file_line_is_judged_with_the_note_after_it_and_names_are_not_normalised():
    exp = ["(file a.csv not found)", "(output written to a.csv)", "(file b.csv not found)", "(output written to b.csv)"]
    act = ["(output written to a.csv)", "(file b.csv not found)", "(output written to b.csv)"]
    assert _row(exp, act)["cls"] == "MATCH"
    assert _row(["(file my dir/t 1.tex not found)", "(output written to my dir/t 1.tex)"],
                ["(output written to my dir/t 1.tex)"])["cls"] == "MATCH"
    # digits are never touched: a different number in the name is a miss
    assert _row(["(output written to ta.tex)"], ["(output written to tb.tex)"])["cls"] == "WRONG"
    assert _row(["(file ta.tex not found)", "(output written to ta.tex)"], ["(output written to tb.tex)"])["cls"] == "WRONG"


def test_a_wrapped_tempfile_note_is_joined_by_8_1_and_then_dropped():
    t = "/tmp/a1/b2/c3/d4/e5/f6/g7/h8/i9/j10/k11/l12/St123.000001"
    exp = _log(("save `t', replace", [f"(file {t} not", "    found)", f"file {t}", "    saved"]))
    act = _log(("save `t', replace", ["file /w/x/ose9abc.tmp saved"]))
    r = L.match_logs(exp, act, exit_code=0)[0]
    assert r["cls"] == "MATCH" and r["ok"]


def test_the_witness_for_a_silent_command_is_not_weakened():
    # the rows that lost their rule-.18 witness: `est store` (silent) is witnessed by the esttab block after it.
    exp = _log(("est store reg4", []), (CMD, ["(output written to t.tex)"]))
    act = _log(("est store reg4", []), (CMD, ["(file t.tex not found)", "(output written to t.tex)"]))
    assert [r["cls"] for r in L.match_logs(exp, act, exit_code=0)] == ["MATCH", "MATCH"]
    act2 = _log(("est store reg4", []), (CMD, ["(file t.tex not found)", "(output written to u.tex)"]))
    assert L.match_logs(exp, act2, exit_code=0)[1]["cls"] == "WRONG"


def test_unread_echo_is_still_never_credited():
    exp = ". esttab m1 using t.tex, ///\n>     replace\n(file t.tex not found)\n(output written to t.tex)\n\n. log close\n"
    act = ". esttab m1 using t.tex, ///\n>     replace\n(output written to t.tex)\n\n. log close\n"
    assert L.match_logs(exp, act, exit_code=0)[0]["cls"] == "AMBIGUOUS"


def test_rules_version_is_27_or_later():
    assert L.MATCH_RULES_VERSION >= "2026-11-24.27"
