"""Rules 2026-11-24.36: the 8.1 save-note join also applies in the output of a plain call to a do-file program that
saves (and does not display). Invented do-file text and logs only."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
sys.path.insert(0, os.path.dirname(__file__))
import logmatch as L  # noqa: E402
from test_logmatch_rules2 import _log  # noqa: E402

AUTHOR_PATH = "/Users/ana/Library/Caches/Temp/St40864.000003"  # long enough that the authors' log wraps the note
ENGINE_PATH = "/tmp/ose1234.tmp"

PROG = """* demo
capture program drop mysave
program define 	mysave
    args		name
    tempfile 	fw
    save 		`fw'
    regress y x
end
mysave a
display 1
"""
PROG_WITH_DISPLAY = PROG.replace("    regress y x\n", "    display \"file `fw' saved\" _n \"    as .dta format\"\n")

NOTE_WRAPPED = ["file " + AUTHOR_PATH + " saved", "    as .dta format"]
NOTE_ONE_LINE = ["file " + ENGINE_PATH + " saved as .dta format"]
TABLE = ["", "Number of obs   =        100", "(dropped 3 singleton observations)", "       bd_post |   .1234   .0211"]


def _score(do, exp_blocks, act_blocks, call="mysave a"):
    exp = _log((call, exp_blocks), ("display 1", ["1"]))
    act = _log((call, act_blocks), ("display 1", ["1"]))
    rows = L.match_logs(exp, act, exit_code=0, dofile_text=do)
    return [r for r in rows if r["cmd"].startswith(call.split()[0])][0]


# ---- the rule

def test_program_with_a_save_is_joined_and_the_wrapped_note_matches_the_one_line_note():
    row = _score(PROG, NOTE_WRAPPED, NOTE_ONE_LINE)
    assert (row["cls"], row["strict"]) == ("MATCH", True), row


def test_the_same_program_without_the_do_file_is_not_joined():
    # no do-file text: the call is an ordinary plain echo, notes are compared as printed
    exp = _log(("mysave a", NOTE_WRAPPED), ("display 1", ["1"]))
    act = _log(("mysave a", NOTE_ONE_LINE), ("display 1", ["1"]))
    row = [r for r in L.match_logs(exp, act, exit_code=0) if r["cmd"] == "mysave a"][0]
    assert row["cls"] == "WRONG", row


def test_a_save_program_that_also_displays_is_not_joined_s2():
    row = _score(PROG_WITH_DISPLAY, NOTE_WRAPPED, NOTE_ONE_LINE)
    assert row["cls"] == "WRONG", row


def test_plain_display_of_note_shaped_text_is_not_joined_s1():
    exp = _log(('display "$a" _n "$b"', NOTE_WRAPPED), ("display 1", ["1"]))
    act = _log(('display "$a" _n "$b"', NOTE_ONE_LINE), ("display 1", ["1"]))
    for do in (None, PROG, "display 1\n"):
        row = [r for r in L.match_logs(exp, act, exit_code=0, dofile_text=do) if r["cmd"].startswith("display \"$a")][0]
        assert row["cls"] == "WRONG", (do, row)


def test_prefixed_and_optioned_calls_are_joined():
    for call in ("quietly mysave a", "capture noisily mysave a", "mysave a, replace"):
        row = _score(PROG, NOTE_WRAPPED, NOTE_ONE_LINE, call=call)
        assert (row["cls"], row["strict"]) == ("MATCH", True), (call, row)


def test_an_unread_echo_stays_as_printed():
    # a leading block comment makes the echo unread (section 1), as for a direct save: no join, no credit
    row = _score(PROG, NOTE_WRAPPED, NOTE_ONE_LINE, call="/* the notes */ mysave a")
    assert row["cls"] == "WRONG", row
    assert _score(PROG, NOTE_WRAPPED, NOTE_WRAPPED, call="/* the notes */ mysave a")["cls"] == "AMBIGUOUS"
    # a single trailing // comment keeps the echo plain (4c), so the call is joined
    row = _score(PROG, NOTE_WRAPPED, NOTE_ONE_LINE, call="mysave a // the notes")
    assert (row["cls"], row["strict"]) == ("MATCH", True), row


def test_not_covered_stay_as_printed():
    # a program the do-file does not define (an ado file), a caller of a saving program, a program defined
    # elsewhere: the wrapped note is compared as printed against the one-line note
    caller = PROG.replace("mysave a\ndisplay 1\n", "program define outer\n    mysave a\nend\nouter\ndisplay 1\n")
    cases = [("adoprog a", PROG), ("outer", caller), ("mysave a", "display 1\n")]
    for call, do in cases:
        row = _score(do, NOTE_WRAPPED, NOTE_ONE_LINE, call=call)
        assert row["cls"] == "WRONG", (call, row)


def test_only_the_note_wrap_is_joined_so_every_planted_defect_stays_wrong():
    ok_exp = NOTE_WRAPPED + TABLE
    muts = {
        "A1 note text": [NOTE_ONE_LINE[0].replace(".dta format", ".dtx format")] + TABLE,
        "A2 note omitted": TABLE,
        "A3 suffix omitted": [NOTE_ONE_LINE[0].replace(" as .dta format", "")] + TABLE,
        "A4 coefficient 3rd decimal": NOTE_ONE_LINE + [t.replace(".1234", ".1244") for t in TABLE],
        "A6 number of obs": NOTE_ONE_LINE + [t.replace("=        100", "=        900") for t in TABLE],
        "A5 dropped line omitted": NOTE_ONE_LINE + [t for t in TABLE if not t.startswith("(dropped")],
    }
    for name, act in muts.items():
        row = _score(PROG, ok_exp, act)
        assert row["cls"] == "WRONG", (name, row)


def test_author_side_defects_stay_wrong():
    act = NOTE_ONE_LINE + TABLE
    muts = {
        "E1 continuation omitted": ["file " + AUTHOR_PATH + " saved"] + TABLE,
        "E2 continuation indented 5": ["file " + AUTHOR_PATH + " saved", "     as .dta format"] + TABLE,
        "E3 continuation text": ["file " + AUTHOR_PATH + " saved", "    as .dta formats"] + TABLE,
    }
    for name, exp in muts.items():
        row = _score(PROG, exp, act)
        assert row["cls"] == "WRONG", (name, row)


def test_intended_invariances_still_match():
    # tempfile name differs only (A7), engine wraps like the author (A8): both match
    other = NOTE_ONE_LINE[0].replace("ose1234", "osezzzzzzzz")
    assert _score(PROG, NOTE_WRAPPED + TABLE, [other] + TABLE)["cls"] == "MATCH"
    wrapped = ["file /tmp/ose1234.tmp saved", "    as .dta format"]
    assert _score(PROG, NOTE_WRAPPED + TABLE, wrapped + TABLE)["cls"] == "MATCH"


# ---- which programs qualify (save_programs)

def test_program_forms_that_qualify():
    assert L.save_programs(PROG) == {"mysave"}
    assert L.save_programs("program def p\n sa x, replace\nend\n") == {"p"}
    assert L.save_programs("pr define p\n quietly save x\nend\n") == {"p"}
    assert L.save_programs("program p, rclass\n capture noisily save x\nend\n") == {"p"}
    assert L.save_programs("program define p\n // display \"x\"\n * di 1\n save x\nend // done\n") == {"p"}


def test_display_in_any_prefix_form_disqualifies():
    for d in ("display 1", "di 1", "dis 1", "disp 1", "noisily display 1", "quietly di 1", "capture noisily di 1",
              "if 1 {\n  di 1\n }", "local c \"display 1\""):
        text = "program define p\n  save x\n  %s\nend\n" % d
        assert L.save_programs(text) == frozenset(), d


def test_programs_that_do_not_qualify():
    assert L.save_programs("program define p\n regress y x\nend\n") == frozenset()          # no save
    assert L.save_programs("program define p\n save x ///\n   , replace\nend\n") == frozenset()  # not a plain save
    assert L.save_programs("program define p\n /* c */ save x\nend\n") == frozenset()        # block comment
    assert L.save_programs("program define p\n save x\n") == frozenset()                     # no `end`
    assert L.save_programs("program drop p\nprogram dir\n") == frozenset()
    assert L.save_programs("program define p\n save x\nend\nprogram define p\n regress y x\nend\n") == frozenset()
    assert L.save_programs("program define p\n save x\nend\nprogram define q\n use x\nend\n") == {"p"}


def test_a_program_name_is_a_whole_first_word():
    do = PROG
    exp = _log(("mysave2 a", NOTE_WRAPPED), ("display 1", ["1"]))
    act = _log(("mysave2 a", NOTE_ONE_LINE), ("display 1", ["1"]))
    row = [r for r in L.match_logs(exp, act, exit_code=0, dofile_text=do) if r["cmd"] == "mysave2 a"][0]
    assert row["cls"] == "WRONG", row
