"""Rules 2026-11-24.44, section 6: a converged EE-criterion solver trace before a table is optional.

Written from the rule text in docs/matching-rules.md; every log below is invented. The layout (echo, blank line,
trace run, one blank line, table) is the layout of the open witness 5T2U2K; the numbers are not its numbers.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
sys.path.insert(0, os.path.dirname(__file__))
import logmatch as L  # noqa: E402
from test_logmatch_rules2 import _log  # noqa: E402

CMD = "teffects ipw (y) (t x1 x2)"
TABLE = [
    "Treatment-effects estimation                    Number of obs     =        412",
    "Estimator      : inverse-probability weights",
    "------------------------------------------------------------------------------",
    "             |               Robust",
    "           y | Coefficient  std. err.      z    P>|z|     [95% conf. interval]",
    "-------------+----------------------------------------------------------------",
    "ATE          |",
    "           t |",
    "   (1 vs 0)  |   .0412345   .0123456     3.34   0.001     .0170391    .0654312",
    "------------------------------------------------------------------------------",
]


def _trace(*vals):
    return [f"Iteration {k}:   EE criterion =  {v}  " for k, v in enumerate(vals)]


def _with(trace, table=TABLE, gap=("",)):
    return ["", *trace, *gap, *table]


def _rows(exp, act, code=0):
    return L.match_logs(exp, act, exit_code=code)


def _one(exp_out, act_out):
    return _rows(_log((CMD, exp_out)), _log((CMD, act_out)))[0]


def test_fixture_block_with_trace_matches_engine_block_without_it():
    r = _one(_with(_trace("2.114e-14", "3.871e-27")), ["", *TABLE])
    assert r["cls"] == "MATCH" and r["ok"] and r["strict"] and r["has_output"] and r["ee_trace_set_aside"]
    # without the rule the same pair is WRONG with every number equal (section 2: same number of lines)
    assert not L.lines_cmp(L.clean_out(_with(_trace("2.114e-14", "3.871e-27"))), L.clean_out(["", *TABLE]))[0]


def test_the_table_is_still_compared():
    bad = [*TABLE[:8], TABLE[8].replace(".0412345", ".0419283"), TABLE[9]]
    r = _one(_with(_trace("2.114e-14", "3.871e-27")), ["", *bad])
    assert r["cls"] == "WRONG" and r["ee_trace_set_aside"]


def test_a_block_without_trace_is_untouched():
    r = _one(["", *TABLE], ["", *TABLE])
    assert r["cls"] == "MATCH" and not r["ee_trace_set_aside"]


def test_a_trace_the_engine_prints_is_compared_as_usual():
    exp = _with(_trace("2.114e-14", "3.871e-27"))
    assert _one(exp, exp)["cls"] == "MATCH" and not _one(exp, exp)["ee_trace_set_aside"]
    # other digits from the engine are a mismatch, so printing a trace can only lose
    r = _one(exp, _with(_trace("1.000e-15", "2.000e-28")))
    assert r["cls"] == "WRONG" and not r["ee_trace_set_aside"]
    # one trace-shaped line anywhere in the engine's block switches the rule off for that block
    r = _one(exp, ["", *TABLE, "Iteration 0:   EE criterion =  0"])
    assert r["cls"] == "WRONG" and not r["ee_trace_set_aside"]


def test_a_value_above_the_bound_keeps_the_trace():
    for vals in (("2.114e-14", "3.5e-09"), ("1.0000001e-10", "1e-12"), (".0012", "2e-20")):
        r = _one(_with(_trace(*vals)), ["", *TABLE])
        assert r["cls"] == "WRONG" and not r["ee_trace_set_aside"], vals
    # the bound itself is converged
    assert _one(_with(_trace("1e-10")), ["", *TABLE])["cls"] == "MATCH"


def test_unreadable_negative_or_gapped_traces_stay_exact():
    for tr in (_trace("2.1e-14", "nan"), _trace("-1e-14"), _trace("."),
               ["Iteration 0:   EE criterion =  2e-14", "Iteration 2:   EE criterion =  1e-25"],
               ["Iteration 1:   EE criterion =  2e-14"]):
        r = _one(_with(tr), ["", *TABLE])
        assert r["cls"] == "WRONG" and not r["ee_trace_set_aside"], tr


def test_only_one_blank_line_after_the_run_and_only_a_leading_run():
    # no blank line between run and table, or two: not the witnessed layout, compared as printed
    assert _one(_with(_trace("2e-14"), gap=()), ["", *TABLE])["cls"] == "WRONG"
    assert _one(_with(_trace("2e-14"), gap=("", "")), ["", *TABLE])["cls"] == "WRONG"
    # a trace after other output is output
    exp = ["", TABLE[0], "", *_trace("2e-14"), "", *TABLE[1:]]
    assert _one(exp, ["", *TABLE])["cls"] == "WRONG"
    # a block whose whole output is the trace is not covered
    assert _one(["", *_trace("2e-14")], [])["cls"] == "WRONG"


def test_other_line_shapes_are_output():
    for line in ("Iteration 0:   GMM criterion Q(b) =  2.114e-14", "Iteration 0:  log likelihood = -12.5",
                 "iteration 0:   EE criterion =  2e-14", "Iteration 0:   EE criterion =  2e-14 (backed up)"):
        assert not L.EE_TRACE_LINE.match(line.strip()), line
    assert L.EE_TRACE_LINE.match("  Iteration 12:   EE criterion =  7.906e-33  ".strip())


def test_summary_counts_the_rows():
    exp = _log((CMD, _with(_trace("2e-14", "1e-25"))), ("display 1", ["1"]))
    act = _log((CMD, ["", *TABLE]), ("display 1", ["1"]))
    s = L.summarize(_rows(exp, act))
    assert s["ee_trace_set_aside"] == 1 and s["cls_WRONG"] == 0 and s["matched"] == s["commands"]
