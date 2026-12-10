"""Rules 2026-11-24.45, section 2: a coefficient-table title word broken by a narrow console is one token.

Written from the rule text in docs/matching-rules.md; every log below is invented. The shape (a title row padded with
blanks to the console width, broken inside a word, the rest on a `> ` line) is the shape the open narrow logs print;
names and numbers are not theirs.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
sys.path.insert(0, os.path.dirname(__file__))
import logmatch as L  # noqa: E402
from test_logmatch_rules2 import _log  # noqa: E402

CMD = "lincom a + b"
RULE = "-" * 78
TITLE = "           y | Coefficient  Std. err.      t    P>|t|     [95% conf. interval]"
ROW = "         (1) |   .4123456   .1034567     3.99   0.000     .2088193    .6158719"


def _narrow(title, cut, pad=100):
    """`title` printed at a narrow console: the piece before `cut` padded to `pad` columns, the rest on a `> ` line."""
    return [title[:cut].ljust(pad), "> " + title[cut:]]


def _block(title_lines):
    return [RULE, *title_lines, RULE, ROW, RULE]


def _one(exp_out, act_out):
    return L.match_logs(_log((CMD, exp_out)), _log((CMD, act_out)), exit_code=0)[0]


def test_version_label():
    assert L.MATCH_RULES_VERSION.startswith("2026-11-24.46+45")  # later held rules append (test_regress pins the exact label)


def test_break_inside_title_word_joins_without_blanks():
    for word in ("conf.", "interval]", "Coefficient", "[95%"):
        cut = TITLE.index(word) + 2
        texts, _ = L.unwrap(_narrow(TITLE, cut))
        assert texts == [TITLE[:cut] + TITLE[cut:]], word


def test_narrow_authors_title_matches_engine_title():
    cut = TITLE.index("conf.") + 3  # `[95% con` / `f. interval]`
    r = _one(_block(_narrow(TITLE, cut)), _block([TITLE]))
    assert r["cls"] == "MATCH" and r["ok"]
    assert r["strict"]  # the join gives back the line Stata meant, so strict layout holds too (rule: headline and strict)


def test_plain_join_is_unchanged_at_a_break_between_whole_words():
    cut = TITLE.index("conf.")  # break before a whole vocabulary word
    texts, _ = L.unwrap(_narrow(TITLE, cut))
    assert texts == [TITLE[:cut].ljust(100) + TITLE[cut:]]
    cut = TITLE.index("t    P>|t|") + 1  # after `t`, a word outside the vocabulary on both sides of the join
    texts, _ = L.unwrap(_narrow(TITLE, cut))
    assert texts == [TITLE[:cut].ljust(100) + TITLE[cut:]]


def test_break_inside_any_other_word_is_joined_as_before():
    line = "    variable_name_long |  something"
    texts, _ = L.unwrap([line[:12].ljust(56), "> " + line[12:]])
    assert texts == [line[:12].ljust(56) + line[12:]]
    r = _one(_block([line[:12].ljust(56), "> " + line[12:]]), _block([line]))
    assert r["cls"] != "MATCH"


def test_two_whole_vocabulary_words_are_not_glued():
    # `Std.` + `err.` would read `Std.err.`, not a vocabulary word, and each piece is a vocabulary word already
    texts, _ = L.unwrap(["  Coefficient  Std.".ljust(56), "> err.      t"])
    assert texts == ["  Coefficient  Std.".ljust(56) + "err.      t"]


def test_only_blanks_removed_and_numbers_kept():
    cut = TITLE.index("[95%") + 2  # `[9` / `5% conf.`: the level prints as Stata printed it
    texts, _ = L.unwrap(_narrow(TITLE, cut))
    assert texts[0].split() == TITLE.split()
    assert texts[0].replace(" ", "") == (TITLE[:cut].ljust(100) + TITLE[cut:]).replace(" ", "")


def test_echo_lines_are_not_touched():
    echo = ". regress y x, vce(robust) level(95) title(Con"
    texts, segs = L.unwrap([echo, "> f.)"])
    assert texts == [echo + "f.)"] and segs[0] == [echo, "> f.)"]
    texts, _ = L.unwrap([". display \"[95% Con\"".ljust(56), "> f. Interval]"])
    assert texts == [". display \"[95% Con\"".ljust(56) + "f. Interval]"]


def test_changed_number_after_the_join_still_misses():
    cut = TITLE.index("interval]") + 4
    bad = ROW.replace(".4123456", ".4123999")
    r = _one([RULE, *_narrow(TITLE, cut), RULE, bad, RULE], _block([TITLE]))
    assert r["cls"] != "MATCH"
