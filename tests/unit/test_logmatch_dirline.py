"""Rules 2026-11-24.31: the last output line of a block, when it is a machine directory (section 6)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import logmatch as L  # noqa: E402

AUTHOR = "U:\\Projects\\My Study\\data"
CWD = "/tmp/run/case"
TABLE = ["", "       term |   estimate     spread", "          a |     0.4821     0.0377", ""]


def _log(*blocks):
    out = []
    for cmd, lines in blocks:
        out.append(". " + cmd)
        out.extend(lines)
        out.append("")
    out += [". log close", ""]
    return "\n".join(out)


def _row(rows, cmd):
    return next(r for r in rows if r["cmd"].startswith(cmd))


def _pair(cmd="someprog y x", exp_out=None, act_out=None, after=(("count", ["  10"]),)):
    exp_out = TABLE + [AUTHOR] if exp_out is None else exp_out
    act_out = TABLE + [CWD] if act_out is None else act_out
    return (_log(("sysuse x", []), (cmd, list(exp_out)), *after),
            _log(("sysuse x", []), (cmd, list(act_out)), *after))


def test_without_the_run_directory_nothing_changes():
    exp, act = _pair()
    r = _row(L.match_logs(exp, act, exit_code=0), "someprog")
    assert r["cls"] == "WRONG" and not r["dir_set_aside"]


def test_directory_line_set_aside_block_keeps_headline_credit():
    exp, act = _pair()
    rows = L.match_logs(exp, act, exit_code=0, run_cwd=CWD)
    r = _row(rows, "someprog")
    assert r["cls"] == "MATCH" and r["dir_set_aside"] and r["has_output"]
    assert r["ok"] is True and r["strict"] is False  # a layout match counts the line as a miss
    s = L.summarize(rows)
    assert s["dir_line_set_aside"] == 1 and s["cls_WRONG"] == 0 and s["matched"] == s["commands"]


def test_no_command_name_is_involved():
    for cmd in ("someprog y x", "quietly regress y x", "otherprog, opt(1)"):
        exp, act = _pair(cmd=cmd)
        rows = L.match_logs(exp, act, exit_code=0, run_cwd=CWD)
        assert [r["cls"] for r in rows if r["cmd"] == cmd] == ["MATCH"]


def test_a_wrong_number_in_the_rest_is_still_wrong():
    exp, act = _pair(act_out=[x.replace("0.4821", "0.4899") for x in TABLE] + [CWD])
    r = _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")
    assert r["cls"] == "WRONG" and not r["dir_set_aside"]


def test_actual_line_must_be_the_run_directory():
    exp, act = _pair(act_out=TABLE + ["/somewhere/else"])
    assert _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")["cls"] == "WRONG"
    exp, act = _pair(act_out=TABLE + ["some text"])
    assert _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")["cls"] == "WRONG"


def test_expected_line_must_be_a_directory_path():
    exp, act = _pair(exp_out=TABLE + ["Number of obs = 12"])
    assert _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")["cls"] == "WRONG"


def test_the_line_must_be_the_last_non_blank_line():
    exp, act = _pair(exp_out=[AUTHOR] + TABLE, act_out=[CWD] + TABLE)
    assert _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")["cls"] == "WRONG"


def test_a_block_that_prints_only_the_directory_is_not_covered():
    exp, act = _pair(cmd="cd data", exp_out=[AUTHOR], act_out=[CWD])
    r = _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "cd")
    assert r["cls"] == "WRONG" and not r["dir_set_aside"]


def test_a_missing_line_on_one_side_is_wrong():
    exp, act = _pair(act_out=TABLE)
    assert _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")["cls"] == "WRONG"
    exp, act = _pair(exp_out=TABLE)
    assert _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")["cls"] == "WRONG"


def test_two_directory_lines_set_aside_only_the_last():
    exp, act = _pair(exp_out=TABLE + [AUTHOR, AUTHOR], act_out=TABLE + [CWD, CWD])
    assert _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")["cls"] == "WRONG"


def test_the_block_the_engine_stopped_on_is_a_stop():
    # The stop line is the transcript's last line and the failing block is the last block (as the engine writes it).
    exp = _pair()[0]
    act = "\n".join([". sysuse x", "", ". someprog y x"] + TABLE + [CWD, "** ose: error: boom"]) + "\n"
    rows = L.match_logs(exp, act, exit_code=1, run_cwd=CWD)
    r = _row(rows, "someprog")
    assert not r["dir_set_aside"] and r["cls"] == "ERROR"


def test_same_path_on_both_sides_is_a_plain_match():
    exp, act = _pair(exp_out=TABLE + [CWD])
    r = _row(L.match_logs(exp, act, exit_code=0, run_cwd=CWD), "someprog")
    assert r["cls"] == "MATCH" and not r["dir_set_aside"]


def test_rules_32_resampling_multiple_testing_commands_are_rng_volatile():
    for key in ("rwolf2 (reg y x, robust), indepvars(x)", "quietly rwolf y1 y2, indepvar(x)",
                "capture wyoung y1 y2, cmd(regress OUTCOMEVAR x) familyp(x)"):
        assert L.volatile(key) == "rng"
    for key in ("rwolfx y", "regress rwolf2 x", "display \"rwolf2\""):
        assert L.volatile(key) is None
