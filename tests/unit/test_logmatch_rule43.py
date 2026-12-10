"""Rules 2026-11-24.43, section 2: blank echoes take no part in alignment.

Written from the rule text in docs/matching-rules.md; every log, do-file and output below is invented.
A blank echo (an empty prompt) is not counted. Logs and transcripts print different numbers of them, and the
transcript ends with its closing empty prompt. None of them may decide which counted block pairs with which.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import logmatch as L  # noqa: E402

BLANK = None

# Three counted statements with invented output, and the do-file that holds them.
FIT = ("regress yield rain", ["", "      yield |      Coef.", "       rain |   .4821337", "      _cons |   12.05561"])
SUM = ("summarize yield", ["", "    Variable |        Obs        Mean", "       yield |         48    17.20833"])
TAB = ("tabulate plot", ["", "       plot |      Freq.", "      north |         20", "      south |         28"])
DOFILE = "use orchard, clear\nregress yield rain\n\n\nsummarize yield\n\n\n\ntabulate plot\nlog close\n"


def _text(*blocks):
    """A log or transcript. Each block is (command, output lines) or BLANK, an empty prompt with no output."""
    out = []
    for b in blocks:
        if b is BLANK:
            out.append(". ")
            continue
        cmd, lines = b
        out.append(". " + cmd)
        out.extend(lines)
        out.append("")
    return "\n".join(out) + "\n"


USE = ("use orchard, clear", [])
CLOSE = ("log close", [])


def _rows(exp, act, code=0):
    return {r["cmd"]: r for r in L.match_logs(exp, act, exit_code=code, dofile_text=DOFILE)}


def test_closing_prompt_does_not_take_the_last_blocks_pairing():
    # The witnessed shape: the log has more blank echoes before its last counted block than the transcript has, and
    # the transcript ends with its closing empty prompt (no `log close` echo of its own).
    exp = _text(USE, FIT, BLANK, BLANK, SUM, BLANK, BLANK, BLANK, TAB, CLOSE)
    act = _text(USE, FIT, BLANK, SUM, BLANK, TAB, BLANK)
    rows = _rows(exp, act)
    assert rows["tabulate plot"]["cls"] == "MATCH", rows["tabulate plot"]
    assert rows["tabulate plot"]["approx"] == 0 and rows["tabulate plot"]["strict"]
    assert [r["cls"] for r in rows.values()] == ["MATCH"] * 4
    # Paired by content, not by place: other output in the last block is WRONG, never MATCH.
    bad = _text(USE, FIT, BLANK, SUM, BLANK, ("tabulate plot", TAB[1][:-1] + ["      south |         29"]), BLANK)
    assert _rows(exp, bad)["tabulate plot"]["cls"] == "WRONG"


def test_the_pairing_does_not_depend_on_where_the_extra_blanks_sit():
    act = _text(USE, FIT, BLANK, SUM, BLANK, TAB, BLANK)
    for exp in (_text(USE, BLANK, BLANK, BLANK, FIT, SUM, BLANK, BLANK, BLANK, BLANK, TAB, CLOSE),
                _text(USE, FIT, SUM, TAB, BLANK, BLANK, CLOSE, BLANK),
                _text(BLANK, USE, FIT, BLANK, SUM, TAB, CLOSE)):
        assert [r["cls"] for r in _rows(exp, act).values()] == ["MATCH"] * 4, exp
    # and the transcript side: extra or missing empty prompts there change nothing either
    exp = _text(USE, FIT, BLANK, BLANK, SUM, BLANK, BLANK, BLANK, TAB, CLOSE)
    for act in (_text(USE, FIT, SUM, TAB, BLANK), _text(BLANK, BLANK, USE, FIT, BLANK, BLANK, BLANK, SUM, TAB, BLANK)):
        assert [r["cls"] for r in _rows(exp, act).values()] == ["MATCH"] * 4, act


def test_a_transcript_that_stops_before_the_last_block_keeps_it_not_run():
    exp = _text(USE, FIT, BLANK, BLANK, SUM, BLANK, BLANK, BLANK, TAB, CLOSE)
    act = _text(USE, FIT, BLANK, SUM, BLANK)
    rows = _rows(exp, act)
    assert rows["summarize yield"]["cls"] == "MATCH"
    assert rows["tabulate plot"]["cls"] == "NOT_RUN" and rows["tabulate plot"]["why"] == "not run"
    # stopped with a record on the block before: the last block is after the stop
    act_stop = _text(USE, FIT, BLANK, ("summarize yield", ["variable yield not found", "r(111);"])) \
        + "** ose: error: variable yield not found\n"
    rows = _rows(exp, act_stop, code=1)
    assert rows["summarize yield"]["cls"] == "ERROR"
    assert rows["tabulate plot"]["cls"] == "NOT_RUN" and rows["tabulate plot"]["why"] == "after the engine stopped"


def test_equal_blank_counts_are_unchanged():
    exp = _text(USE, FIT, BLANK, SUM, BLANK, TAB, CLOSE)
    act = _text(USE, FIT, BLANK, SUM, BLANK, TAB, CLOSE)
    assert [r["cls"] for r in _rows(exp, act).values()] == ["MATCH"] * 4
    # the same with a wrong middle block: only that row moves
    act_bad = _text(USE, FIT, BLANK, ("summarize yield", SUM[1][:-1] + ["       yield |         47    17.20833"]),
                    BLANK, TAB, CLOSE)
    assert [r["cls"] for r in _rows(exp, act_bad).values()] == ["MATCH", "MATCH", "WRONG", "MATCH"]


def test_blank_echoes_pair_with_nothing():
    exp = L.parse_log(_text(USE, BLANK, FIT, BLANK, BLANK, TAB, CLOSE))
    act = L.parse_log(_text(BLANK, USE, BLANK, FIT, TAB, BLANK))
    pair = L.align_blocks(exp, act)
    assert all(exp[i].kind != "blank" and act[j].kind != "blank" for i, j in pair.items())
    assert [(exp[i].key, act[j].key) for i, j in sorted(pair.items())] == \
        [("use orchard, clear", "use orchard, clear"), ("regress yield rain", "regress yield rain"),
         ("tabulate plot", "tabulate plot")]


def test_comment_echoes_still_take_part():
    # Only blank echoes leave the subsequence. A comment echo is text; it is not counted and never scored, and a
    # comment pairing is allowed to steer alignment as before.
    exp = L.parse_log(_text(USE, ("* fit the model", []), FIT, CLOSE))
    act = L.parse_log(_text(USE, ("* fit the model", []), FIT, BLANK))
    pair = L.align_blocks(exp, act)
    assert pair.get(1) == 1 and exp[1].kind == "comment"


def test_a_stop_on_a_closing_blank_falls_on_the_next_counted_row():
    # The engine's stop record ends an empty prompt, its last block. That blank pairs with nothing, so the stop is
    # unaligned and .28 places it: the first counted row after the last aligned counted row takes it. Before .43 the
    # blank could pair with one of the log's blank echoes, which are not counted, and the stop showed on no row.
    exp = _text(USE, FIT, BLANK, BLANK, SUM, BLANK, TAB, CLOSE)
    act = _text(USE, FIT, BLANK) + "** ose: error: an invented stop\n"
    for code in (1, None):
        rows = _rows(exp, act, code=code)
        assert rows["regress yield rain"]["cls"] == "MATCH"
        assert rows["summarize yield"]["cls"] == "ERROR"
        assert rows["summarize yield"]["why"] == "engine stopped here (unaligned)"
        assert rows["tabulate plot"]["cls"] == "NOT_RUN" and rows["tabulate plot"]["why"] == "after the engine stopped"
