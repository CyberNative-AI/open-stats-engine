"""Rules 2026-11-24.16: the one output line of a `cd`/`chdir`/`pwd` block under a declared path map."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import logmatch as L  # noqa: E402

AUTHOR = "/Users/author/project"
LOCAL = "/tmp/run/project"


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


def _pair(cmd="cd data", exp_out=(AUTHOR,), act_out=(LOCAL,), after=(("count", ["  10"]), ("count", ["  10"]))):
    exp = _log(("sysuse x", []), (cmd, list(exp_out)), *after)
    act = _log(("sysuse x", []), (cmd, list(act_out)), *after)
    return exp, act


def test_without_a_map_nothing_changes():
    exp, act = _pair()
    r = _row(L.match_logs(exp, act, exit_code=0), "cd")
    assert r["cls"] == "WRONG" and not r["map_output"]


def test_mapped_cd_line_set_aside_echo_counted_no_headline_credit():
    exp, act = _pair()
    rows = L.match_logs(exp, act, exit_code=0, path_mapped=True)
    r = _row(rows, "cd")
    assert r["cls"] == "MATCH" and r["map_output"] and not r["has_output"]
    assert r["ok"] is False and r["ok_unwitnessed"] is True
    s = L.summarize(rows)
    assert s["map_output_set_aside"] == 1 and s["cls_WRONG"] == 0
    assert s["commands"] == 4 and s["matched"] == 3  # counted, never witnessed


def test_cd_is_not_a_witness_for_an_earlier_silent_block():
    # The silent `sysuse` is witnessed by the next output-bearing block, which is `count`, not the `cd` line.
    exp = _log(("sysuse x", []), ("cd data", [AUTHOR]), ("count", ["  10"]))
    act = _log(("sysuse x", []), ("cd data", [LOCAL]), ("count", ["  11"]))
    rows = L.match_logs(exp, act, exit_code=0, path_mapped=True)
    assert _row(rows, "sysuse")["ok"] is False


def test_one_optional_prefix_and_chdir():
    for cmd in ("capture cd data", "qui cd data", "noisily chdir data", "chdir data", 'cd "a b"'):
        exp, act = _pair(cmd)
        assert _row(L.match_logs(exp, act, exit_code=0, path_mapped=True), cmd)["map_output"], cmd
    for cmd in ("capture quietly cd data", "cdx data", "cd.x"):
        exp, act = _pair(cmd)
        assert not _row(L.match_logs(exp, act, exit_code=0, path_mapped=True), cmd)["map_output"], cmd


def test_other_output_stays_compared():
    exp, act = _pair(exp_out=(AUTHOR, "(note: something)"), act_out=(LOCAL, "(note: something)"))
    assert _row(L.match_logs(exp, act, exit_code=0, path_mapped=True), "cd")["cls"] == "WRONG"
    exp, act = _pair(act_out=(LOCAL, "extra"))
    assert _row(L.match_logs(exp, act, exit_code=0, path_mapped=True), "cd")["cls"] == "WRONG"
    exp, act = _pair(act_out=())
    assert _row(L.match_logs(exp, act, exit_code=0, path_mapped=True), "cd")["cls"] == "WRONG"


def test_stop_on_cd_still_classed():
    exp = _log(("cd data", [AUTHOR]), ("count", ["  10"]))
    act = "\n".join([". cd data", "unable to change to data", "r(170);", "** ose: error: r(170)", ""])
    rows = L.match_logs(exp, act, exit_code=1, path_mapped=True)
    r = _row(rows, "cd")
    assert r["cls"] == "ERROR" and not r["map_output"]
    assert _row(rows, "count")["cls"] == "NOT_RUN"


def test_pwd_stays_excluded_as_clock():
    exp, act = _pair("pwd")
    for mapped in (False, True):
        r = _row(L.match_logs(exp, act, exit_code=0, path_mapped=mapped), "pwd")
        assert r["excluded"] == "clock" and r["ok"] is None and not r["map_output"]
