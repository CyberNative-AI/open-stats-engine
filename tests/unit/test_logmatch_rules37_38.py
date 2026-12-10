"""Rules 2026-11-24.37 (section 1 (d): a leading preamble) and .38 (section 8.8: graph-export note paths relative to
the witnessed directory). Invented do-file text and logs only."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import logmatch as L  # noqa: E402


def _rows(exp, act, do, cwd=None):
    return L.match_logs(exp, act, exit_code=0, dofile_text=do, run_cwd=cwd)


def reg_class(exp, act, do):
    return [r for r in _rows(exp, act, do) if r["cmd"].startswith("regress")][0]["cls"]


def all_classes(exp, act, do):
    return {r["cmd"]: r["cls"] for r in _rows(exp, act, do)}


def export_row(exp, act, do, cwd):
    return [r for r in _rows(exp, act, do, cwd) if r["cmd"].startswith("graph export")][0]["cls"]


def test_version_label():
    assert int(L.MATCH_RULES_VERSION.rsplit(".", 1)[1].split("+")[0]) >= 38  # .38 or later (test_regress pins the exact label)


W = "/work/dir"
RUN = "/run/dir"
DO_PRE = """* demo
regress price ///
    mpg weight
display 1
graph export "figure1.pdf", replace
"""
PRE = [". use autofile, clear", "(1978 automobile data)", "", ". cd \"" + W + "\"", W, ""]
REG = [". regress price ///", ">     mpg weight", "  price |  coef", ""]
TAIL = [". display 1", "1", "", ". graph export \"figure1.pdf\", replace", "{note}", "", ". log close"]


def mklog(pre, notes, dolines=REG):
    return "\n".join(pre + dolines + TAIL).replace("{note}", "\n".join(notes)) + "\n"


def cls_of(rows, start):
    return [r for r in rows if r["cmd"].startswith(start)][0]["cls"]


# ---- rule .37: a leading preamble -------------------------------------------------------------------------------
def test_preamble_without_place_lets_the_multiline_echo_be_read():
    note = ["file figure1.pdf saved as PDF format"]
    assert reg_class(mklog(PRE, note), mklog([], note), DO_PRE) == "MATCH"


def test_without_the_preamble_rule_text_the_old_result_is_ambiguous_by_shape():
    # control: the same logs with a placed echo before the preamble echoes keep the old behaviour (d fails)
    pre = [". display 1", "1", ""] + PRE
    note = ["file figure1.pdf saved as PDF format"]
    assert reg_class(mklog(pre, note), mklog([], note), DO_PRE) == "AMBIGUOUS"


def test_preamble_echo_with_a_continuation_line_still_declines():
    pre = [". use autofile,", "> clear", "(1978 automobile data)", ""] + PRE[3:]
    note = ["file figure1.pdf saved as PDF format"]
    assert reg_class(mklog(pre, note), mklog([], note), DO_PRE) == "AMBIGUOUS"


def test_delimit_before_the_first_placed_echo_still_declines():
    pre = PRE + [". #delimit cr", ""]
    note = ["file figure1.pdf saved as PDF format"]
    assert reg_class(mklog(pre, note), mklog([], note), DO_PRE) == "AMBIGUOUS"
    pre = [". #delimit cr", ""] + PRE
    assert reg_class(mklog(pre, note), mklog([], note), DO_PRE) == "AMBIGUOUS"


def test_unplaced_echo_after_the_first_placed_echo_still_declines():
    note = ["file figure1.pdf saved as PDF format"]
    exp = mklog(PRE, note).replace(". graph export", ". summarize price\nx\n\n. graph export")
    assert reg_class(exp, mklog([], note), DO_PRE) == "AMBIGUOUS"


def test_preamble_echoes_gain_no_credit_from_the_rule():
    note = ["file figure1.pdf saved as PDF format"]
    cls = all_classes(mklog(PRE, note), mklog([], note), DO_PRE)
    assert cls["use autofile, clear"] == "NOT_RUN"      # the engine did not run it; the rule does not credit or read it
    assert not any(c == "MATCH" for k, c in cls.items() if k.startswith(("use ", "cd ")))


def test_no_placed_echo_at_all_declines():
    do = "* nothing\nsummarize price\n"
    exp = "\n".join(PRE + REG + [". log close"]) + "\n"
    assert L.dofile_applies(exp, L.doread.DoFile(do)) is False


def test_a_placed_multiline_echo_is_the_first_placed_echo_for_the_preamble():
    # .39: with no placed plain echo, the placed multi-line echo ends the preamble (before .39 the case declined)
    do = "* nothing\nregress price ///\n    mpg weight\n"
    exp = "\n".join(PRE + REG + [". log close"]) + "\n"
    act = "\n".join(REG + [". log close"]) + "\n"
    assert reg_class(exp, act, do) == "MATCH"


# ---- rule .38: export notes relative to the witnessed directory ---------------------------------------------------
def exp_log(note_path, cd_out=W, cd_after=None, fmt="file {p} saved as PDF format", with_cd=True, extra=None):
    pre = [". use autofile, clear", "(1978 automobile data)", ""]
    if with_cd:
        pre += [". cd \"" + (cd_out) + "\"", cd_out, ""]
    return mklog(pre, [fmt.replace("{p}", note_path)] + (extra or []))


def run_log(note_path, fmt="file {p} saved as PDF format"):
    return mklog([], [fmt.replace("{p}", note_path)])


def export_class(exp_note, run_note, **kw):
    fmt_run = kw.pop("fmt_run", "file {p} saved as PDF format")
    exp = exp_log(exp_note, **kw)
    return export_row(exp, run_log(run_note, fmt_run), DO_PRE, RUN)


def test_author_absolute_note_equals_relative_run_note():
    assert export_class(W + "/figure1.pdf", "figure1.pdf") == "MATCH"            # the open QQGCLX row


def test_run_absolute_note_in_the_run_directory_is_accepted():
    assert export_class(W + "/figure1.pdf", RUN + "/figure1.pdf") == "MATCH"


def test_literal_equal_notes_still_match():
    assert export_class("figure1.pdf", "figure1.pdf", with_cd=False) == "MATCH"
    assert export_class(W + "/figure1.pdf", W + "/figure1.pdf") == "MATCH"


def test_older_note_form():
    f = "(file {p} written in PDF format)"
    assert export_class(W + "/figure1.pdf", "figure1.pdf", fmt=f, fmt_run=f) == "MATCH"


RUN_MUTANTS = ["wrong.pdf", "figure1.png", "Figure1.pdf", "sub/figure1.pdf", "../figure1.pdf", "./figure1.pdf",
               "/elsewhere/figure1.pdf", RUN + "x/figure1.pdf", RUN + "/figure1.pdf.bak", RUN + "/sub/figure1.pdf",
               RUN + "//figure1.pdf", RUN + "/./figure1.pdf", "figure1.pdf.", "figure1.pdfx"]


def test_run_side_mutants_are_rejected():
    for m in RUN_MUTANTS:
        assert export_class(W + "/figure1.pdf", m) == "WRONG", m


def test_author_side_declines():
    assert export_class(W + "/figure1.pdf", "figure1.pdf", with_cd=False) == "WRONG"               # W removed
    assert export_class(W + "/figure1.pdf", "figure1.pdf", cd_out="/other/dir") == "WRONG"         # another directory
    assert export_class(W + "/figure1.pdf", "figure1.pdf", cd_out="/work/di") == "WRONG"           # string prefix only
    assert export_class(W + "/wrong.pdf", "figure1.pdf") == "WRONG"                                # R differs from the argument
    assert export_class(W + "/sub/figure1.pdf", "figure1.pdf") == "WRONG"
    assert export_class(W + "/./figure1.pdf", "figure1.pdf") == "WRONG"


def test_witness_after_the_row_declines():
    exp = mklog([". use autofile, clear", "(1978 automobile data)", ""], ["file " + W + "/figure1.pdf saved as PDF format"])
    exp = exp.replace(". log close", ". cd \"" + W + "\"\n" + W + "\n\n. log close")
    assert export_row(exp, run_log("figure1.pdf"), DO_PRE, RUN) == "WRONG"


def test_other_write_notes_stay_literal():
    f = "(output written to {p})"
    do = "* demo\nregress price ///\n    mpg weight\ndisplay 1\ngraph export \"figure1.pdf\", replace\n"
    assert export_class(W + "/figure1.pdf", "figure1.pdf", fmt=f, fmt_run=f) == "WRONG"
    assert export_class("~/figure1.pdf", "figure1.pdf") == "WRONG"


def test_missing_file_note_is_judged_on_the_rewritten_name():
    exp = exp_log(W + "/figure1.pdf", extra=None).replace(
        "file " + W + "/figure1.pdf saved", "(file figure1.pdf not found)\nfile " + W + "/figure1.pdf saved")
    assert export_row(exp, run_log("figure1.pdf"), DO_PRE, RUN) == "MATCH"
    exp2 = exp.replace("(file figure1.pdf not found)", "(file wrong.pdf not found)")
    assert export_row(exp2, run_log("figure1.pdf"), DO_PRE, RUN) == "WRONG"


def test_arg_without_extension_takes_one_extension():
    do = "* demo\nregress price ///\n    mpg weight\ndisplay 1\ngraph export figure1, as(pdf) replace\n"
    exp = exp_log(W + "/figure1.pdf").replace('graph export "figure1.pdf", replace', "graph export figure1, as(pdf) replace")
    act = run_log("figure1.pdf").replace('graph export "figure1.pdf", replace', "graph export figure1, as(pdf) replace")
    assert export_row(exp, act, do, RUN) == "MATCH"
    exp = exp.replace(W + "/figure1.pdf", W + "/figure1.a.b")
    assert export_row(exp, act, do, RUN) == "WRONG"


def test_a_wrong_number_elsewhere_in_the_block_is_still_wrong():
    exp = exp_log(W + "/figure1.pdf", extra=["x 1"])
    act = mklog([], ["file figure1.pdf saved as PDF format", "x 2"])
    assert export_row(exp, act, DO_PRE, RUN) == "WRONG"
