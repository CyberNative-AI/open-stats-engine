"""Rules 2026-11-24.28: where an unaligned stop falls (section 3) and the join of wrapped output lines (8.6)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
sys.path.insert(0, os.path.dirname(__file__))
import logmatch as L  # noqa: E402
from test_logmatch_rules2 import _log  # noqa: E402

STOP = ["ose: not implemented: ssc (package installation)", "r(199);", "", "end of do-file", "** ose: unsupported: ssc"]


def _classes(exp, act):
    return [(r["cmd"], r["cls"]) for r in L.match_logs(exp, act, exit_code=2)]


def test_unaligned_stop_with_nothing_aligned_falls_on_the_first_counted_row():
    exp = _log(('cd "/Users/x/dir"', ["/Users/x/dir"]), ("display 1", ["1"]), ("display 2", ["2"]))
    act = _log(("ssc install foo", STOP), end=False)
    assert [c for _, c in _classes(exp, act)] == ["UNSUPPORTED", "NOT_RUN", "NOT_RUN"]


def test_unaligned_stop_falls_after_the_last_counted_aligned_row_not_on_a_skipped_row_before_it():
    # the authors ran `cd` first and the engine never saw it; the engine ran `display 1`, matched it, then stopped on a
    # command the authors' log does not show. Before .28 the stop fell on `cd` and `display 1` lost its match.
    exp = _log(('cd "/Users/x/dir"', ["/Users/x/dir"]), ("display 1", ["1"]), ("display 2", ["2"]), ("display 3", ["3"]))
    act = _log(("display 1", ["1"]), ("ssc install foo", STOP), end=False)
    rows = _classes(exp, act)
    assert [c for _, c in rows] == ["NOT_RUN", "MATCH", "UNSUPPORTED", "NOT_RUN"], rows


def test_a_blank_or_comment_echo_equal_to_the_engines_does_not_move_the_stop():
    # the engine echoed a comment that equals a comment later in the authors' log; no counted row is aligned
    exp = _log(("cd d", ["d"]), ("* part 1", []), ("display 1", ["1"]))
    act = _log(("* part 1", []), ("ssc install foo", STOP), end=False)
    assert [c for _, c in _classes(exp, act)] == ["UNSUPPORTED", "NOT_RUN"], _classes(exp, act)


def test_wrapped_output_line_is_one_line_when_the_continuation_follows_it():
    # Stata wraps a long line at the line width and marks the rest with "> "; the engine prints the line whole.
    exp = _log(("use towns.dta", ["(Survey of Market Towns, Harvest Ledger: Region Data, 1951", "> -1)"]))
    act = _log(("use towns.dta", ["(Survey of Market Towns, Harvest Ledger: Region Data, 1951-1)"]))
    r = L.match_logs(exp, act, exit_code=0)[0]
    assert r["cls"] == "MATCH" and r["ok"]
    # a wrap that changes a character is still a miss
    act2 = _log(("use towns.dta", ["(Survey of Market Towns, Harvest Ledger: Region Data, 1951-2)"]))
    assert L.match_logs(exp, act2, exit_code=0)[0]["cls"] == "WRONG"


def test_rules_version_is_28_or_later():
    assert L.MATCH_RULES_VERSION >= "2026-11-24.28"
