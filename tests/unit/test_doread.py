"""Rules section 1, "Read from the do-file" (.15). Invented do-files and logs only."""
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness"))
import doread  # noqa: E402
import logmatch as L  # noqa: E402


def rd(do, pieces):
    return doread.DoFile(do).read(pieces)


def test_cr_continuation():
    do = "use a\nreg y x1 ///\n    x2, robust\nsum y\n"
    assert rd(do, ["reg y x1 ///", "    x2, robust"]) == ("stmt", "cr", "reg y x1 x2, robust")


def test_echo_wrapped_mid_line():
    do = "regress yvar xvar1 xvar2 xvar3, vce(cluster id)\n"
    assert rd(do, ["regress yvar xvar1 xv", "ar2 xvar3, vce(cluster id)"]) == \
        ("stmt", "cr", "regress yvar xvar1 xvar2 xvar3, vce(cluster id)")


def test_semi_mode_statement():
    do = "#delimit ;\nreg y x1\n  x2 ;\n#delimit cr\nsum y\n"
    assert rd(do, ["reg y x1", "  x2 ;"]) == ("stmt", "semi", "reg y x1 x2")


def test_semi_mode_two_statements_on_a_line_not_read():
    do = "#delimit ;\nsum y; sum x;\n#delimit cr\n"
    assert rd(do, ["sum y; sum x;"]) is None


def test_semi_mode_star_comment_runs_to_semicolon():
    do = "#delimit ;\n* a comment\n  over two lines;\nreg y x\n  z;\n"
    assert rd(do, ["* a comment", "  over two lines;"]) == ("comment", "semi", "")
    assert rd(do, ["reg y x", "  z;"]) == ("stmt", "semi", "reg y x z")


def test_last_statement_without_semicolon_not_read():
    do = "#delimit ;\nreg y x\n  z\n"
    assert rd(do, ["reg y x", "  z"]) is None


def test_places_with_different_lines_not_read():
    do = "reg y x ///\n z\nreg y x ///\n  , robust\n"
    # the echo "reg y x ///" + "> z" has one place; a one-line echo matching both first lines has two places that
    # are not complete statements
    assert rd(do, ["reg y x ///", " z"]) == ("stmt", "cr", "reg y x z")
    do2 = "tab a // one\n    tab a // one\n"
    assert rd(do2, ["tab a // one"]) == ("stmt", "cr", "tab a")  # leading blanks of the first line may differ...
    do3 = "tab a // one\ntab a  // one\n"
    assert rd(do3, ["tab a // one"]) is None  # ...and these lines differ


def test_repeated_identical_place_read():
    do = "tab a // one\nsum b\ntab a // one\n"
    assert rd(do, ["tab a // one"]) == ("stmt", "cr", "tab a")


def test_loop_body_is_not_a_place():
    do = "foreach v in a b {\n  reg y `v' ///\n  , robust\n}\n"
    assert rd(do, ["reg y `v' ///", "  , robust"]) is None
    assert rd(do, ["foreach v in a b {"]) == ("stmt", "cr", "foreach v in a b {")


def test_program_body_is_not_a_place_but_predict_is_not_a_program():
    do = "program define f\n  reg y x ///\n  z\nend\npredict yhat ///\n , xb\nreg y x ///\n z\n"
    assert rd(do, ["predict yhat ///", " , xb"]) == ("stmt", "cr", "predict yhat , xb")
    # the top-level copy has the same lines as the one in the body after blanks; the body copy is no place
    assert rd(do, ["reg y x ///", " z"]) is None


def test_mode_unknown_after_nested_file_once_semi_seen():
    do = "#delimit ;\ndo other.do;\nreg y x\n z;\n"
    assert rd(do, ["reg y x", " z;"]) is None
    do2 = "do other.do\nreg y x ///\n z\n"
    assert rd(do2, ["reg y x ///", " z"]) == ("stmt", "cr", "reg y x z")


def test_quote_readings_must_agree():
    do = 'di "a //b" ///\n  _n\n'
    assert rd(do, ['di "a //b" ///', "  _n"]) is None
    do2 = 'di "plain" ///\n  _n\n'
    assert rd(do2, ['di "plain" ///', "  _n"]) == ("stmt", "cr", 'di "plain" _n')


def test_block_comment_spanning_lines():
    do = "/* a\n  b */\nreg y x /* mid */ ///\n  z\n"
    assert rd(do, ["/* a", "  b */"]) == ("comment", "cr", "")
    assert rd(do, ["reg y x /* mid */ ///", "  z"]) == ("stmt", "cr", "reg y x z")


def test_star_comment_continued():
    do = "* note ///\n  more\nsum y\n"
    assert rd(do, ["* note ///", "  more"]) == ("comment", "cr", "")


def test_not_found():
    assert rd("sum y\n", ["reg y x ///", " z"]) is None


def test_in_order():
    d = doread.DoFile("use a\nsum y\ntab x\n")
    assert d.in_order([["use a"], ["sum y"], ["tab x"]])
    assert not d.in_order([["sum y"], ["use a"]])
    assert not d.in_order([["do driver_file.do"], ["use a"]])


EXP = """. use a

. reg y x1 ///
> x2, robust

  coef 1.25

. sum y

  mean 3

. log close
"""


def _act(cmd2="> x2, robust", out="  coef 1.25"):
    return EXP.replace("> x2, robust", cmd2).replace("  coef 1.25", out)


DO = "use a\nreg y x1 ///\nx2, robust\nsum y\nlog close\n"


def test_match_logs_reads_continued_command():
    rows = L.match_logs(EXP, _act(), exit_code=0, dofile_text=DO)
    r = next(r for r in rows if r["cmd"].startswith("reg"))
    assert r["cls"] == "MATCH" and r["read"] == "dofile" and r["ok"]
    rows14 = L.match_logs(EXP, _act(), exit_code=0)
    assert next(r for r in rows14 if r["cmd"].startswith("reg"))["cls"] == "AMBIGUOUS"


def test_match_logs_output_differs_is_wrong():
    rows = L.match_logs(EXP, _act(out="  coef 1.75"), exit_code=0, dofile_text=DO)
    assert next(r for r in rows if r["cmd"].startswith("reg"))["cls"] == "WRONG"


def test_match_logs_order_condition_turns_reading_off():
    # .37: an unplaced echo BEFORE the first placed echo is a preamble and does not turn reading off; one after it does.
    exp = EXP.replace(". use a", ". use a\n\n. do driver_file.do")
    rows = L.match_logs(exp, _act(), exit_code=0, dofile_text=DO)
    assert next(r for r in rows if r["cmd"].startswith("reg"))["cls"] == "AMBIGUOUS"
    exp = EXP.replace(". use a", ". do driver_file.do\n\n. use a")
    rows = L.match_logs(exp, _act(), exit_code=0, dofile_text=DO)
    r = next(r for r in rows if r["cmd"].startswith("reg"))
    assert r["cls"] == "MATCH" and r["read"] == "dofile"


def test_match_logs_actual_echo_must_be_same_command():
    # The engine's echo reads differently from the do-file: no credit.
    do = DO + "reg y x1 ///\nx3, robust\n"
    act = _act(cmd2="> x3, robust")
    rows = L.match_logs(EXP, act, exit_code=0, dofile_text=do)
    r = next(r for r in rows if r["cmd"].startswith("reg"))
    assert r["cls"] != "MATCH"


def test_order_condition_ignores_log_lines_typed_at_the_prompt():
    exp = EXP + "\n. log close\n"
    do = "use a\nreg y x1 ///\nx2, robust\nsum y\n"
    rows = L.match_logs(exp, _act(), exit_code=0, dofile_text=do)
    assert next(r for r in rows if r["cmd"].startswith("reg"))["cls"] == "MATCH"


def test_rng_command_read_from_dofile_is_volatile():
    exp = ". use a\n\n. gen r = runiform() ///\n> > 0.5\n\n. sum y\n\n  mean 3\n\n. log close\n"
    do = "use a\ngen r = runiform() ///\n> 0.5\nsum y\nlog close\n"
    rows = L.match_logs(exp, exp, exit_code=0, dofile_text=do)
    assert next(r for r in rows if r["cmd"].startswith("gen"))["excluded"] == "rng"


def test_star_comment_closed_slash_star_stays_known():
    # .25: a `/*`…`*/` pair closed inside a `*` comment line leaves the mode known
    do = '* cd "/home/*ME*/proj"\nreg y x1 ///\n    x2\n'
    assert rd(do, ["reg y x1 ///", "    x2"]) == ("stmt", "cr", "reg y x1 x2")


def test_star_comment_open_slash_star_makes_mode_unknown():
    # .25: a `/*` left open inside a `*` comment line makes every later place unread
    do = '* old path /home/*ME\nreg y x1 ///\n    x2\n'
    assert rd(do, ["reg y x1 ///", "    x2"]) is None
    do = '* note ///\n  more /* here\nreg y x1 ///\n    x2\n'
    assert rd(do, ["reg y x1 ///", "    x2"]) is None
