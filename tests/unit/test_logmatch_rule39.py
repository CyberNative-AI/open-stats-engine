"""Rules 2026-11-24.39 (section 1 (d): the order walk also covers multi-line echoes). Invented do-file text and logs
only: each control is an accept/reject pair on the same statements."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import logmatch as L  # noqa: E402


def test_version_label():
    assert int(L.MATCH_RULES_VERSION.rsplit(".", 1)[1].split("+")[0]) >= 39  # .39 or later (test_regress pins the exact label)


# Three multi-line statements (each echoes as a `///` line and a `> ` line), so the points before leave them unread
# and (d) decides whether the do-file reads them.
A = ["regress price ///", "    mpg weight"]
B = ["tabulate foreign ///", "    rep78"]
C = ["summarize price ///", "    mpg"]
X = ["generate z = ///", "    1 + 1"]
SETUP = [". use autofile, clear", "(1978 automobile data)", "", ". cd \"/work/dir\"", "/work/dir", ""]
OUT = {"regress": "  price |  coef", "tabulate": "  Foreign |  Freq.", "summarize": "  Variable |  Obs",
       "generate": ""}


def echo(stmt):
    return [". " + stmt[0], ">" + stmt[1], OUT[stmt[0].split()[0]], ""]


def dofile(*stmts):
    return "\n".join(["* demo"] + [ln for s in stmts for ln in s] + ["display 1"]) + "\n"


def log(*stmts, setup=SETUP):
    tail = [". display 1", "1", "", ". log close"]
    return "\n".join(setup + [ln for s in stmts for ln in echo(s)] + tail) + "\n"


def by_cmd(exp, act, do):
    rows = L.match_logs(exp, act, exit_code=0, dofile_text=do)
    return {r["cmd"].split()[0] + " " + r["cmd"].split()[1]: r["cls"] for r in rows
            if r["cmd"].split()[0] in ("regress", "tabulate", "summarize", "generate")}


def test_real_order_accepts():
    got = by_cmd(log(A, B, C), log(A, B, C, setup=[]), dofile(A, B, C))
    assert list(got.values()) == ["MATCH"] * 3


def test_swapped_statements_reject():
    # the do-file holds B and C the other way round from the log: the log's order is not the do-file's
    got = by_cmd(log(A, B, C), log(A, B, C, setup=[]), dofile(A, C, B))
    assert list(got.values()) == ["AMBIGUOUS"] * 3


def test_swap_in_the_log_alone_rejects_too():
    got = by_cmd(log(A, C, B), log(A, C, B, setup=[]), dofile(A, B, C))
    assert list(got.values()) == ["AMBIGUOUS"] * 3


def test_first_statement_with_all_its_places_earlier_rejects():
    got = by_cmd(log(B, A), log(B, A, setup=[]), dofile(A, B))
    assert list(got.values()) == ["AMBIGUOUS"] * 2


def test_multiline_echo_with_no_place_leaves_the_others_read():
    exp = log(A, X, B, C)
    got = by_cmd(exp, exp, dofile(A, B, C))
    assert got["generate z"] == "AMBIGUOUS"          # unread for its own row, as before
    assert [got[k] for k in ("regress price", "tabulate foreign", "summarize price")] == ["MATCH"] * 3


def test_repeated_statement_binds_to_the_first_place_after_the_previous_one():
    # B then A: A's first place is before B, its second after it; the walk takes the one after
    got = by_cmd(log(B, A), log(B, A, setup=[]), dofile(A, B, A))
    assert list(got.values()) == ["MATCH"] * 2
    # reject side: A, A, B against A, B, A; the second A takes the last place, and B has none after it
    got = by_cmd(log(A, A, B), log(A, A, B, setup=[]), dofile(A, B, A))
    assert set(got.values()) == {"AMBIGUOUS"}


def test_repeated_statement_is_not_required_to_have_one_place():
    got = by_cmd(log(A, B, A, C), log(A, B, A, C, setup=[]), dofile(A, B, A, C))
    assert set(got.values()) == {"MATCH"}


def test_one_line_unread_echo_stays_outside_the_walk():
    # a one-line echo with a quote and an inline block comment is unread; its only place is before A, yet the case holds
    one = ". display \"a\" /* x */ \"b\""
    do = "* demo\ndisplay \"a\" /* x */ \"b\"\n" + "\n".join(A + ["display 1"]) + "\n"
    exp = "\n".join(SETUP + echo(A) + [one, "a b", ""] + [". display 1", "1", "", ". log close"]) + "\n"
    rows = L.match_logs(exp, exp, exit_code=0, dofile_text=do)
    assert [r["cls"] for r in rows if r["cmd"].startswith("regress")] == ["MATCH"]
