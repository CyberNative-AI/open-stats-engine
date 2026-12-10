"""`ose run --release 13`: the plain summarize table as the older executable printed it, and nothing else."""
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose.__main__ import main  # noqa: E402
from ose.errors import Unsupported
from ose.interp import Interp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))

PLAIN = "set obs 1200\ngenerate x = _n\ngenerate y = mod(_n, 2)\nsummarize\n"

DEFAULT_HEAD = "    Variable |        Obs        Mean    Std. dev.       Min        Max"
OLDER_HEAD = "    Variable |       Obs        Mean    Std. Dev.       Min        Max"


def run(src, tmp_path, release=None):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.release = release
    it.run_file(str(p))
    return it, out.getvalue()


def table(out):
    """The printed table: everything after the echo of the summarize line."""
    lines = out.splitlines()
    return lines[max(i for i, l in enumerate(lines) if l.startswith('. summarize')) + 1:]


def test_default_block_is_unchanged(tmp_path):
    _, out = run(PLAIN, tmp_path)
    lines = table(out)
    assert lines[1] == DEFAULT_HEAD
    assert lines[2] == "-------------+" + "-" * 57
    assert lines[3] == "           x |      1,200       600.5    346.5545          1       1200"


def test_release_13_block_pads_one_less_and_prints_counts_without_separators(tmp_path):
    it, out = run(PLAIN, tmp_path, release=13)
    lines = table(out)
    assert lines[1] == OLDER_HEAD
    assert lines[2] == "-------------+" + "-" * 56
    assert lines[3] == "           x |      1200       600.5    346.5545          1       1200"
    assert lines[4] == "           y |      1200          .5    .5002085          0          1"
    assert it.r["N"] == 1200  # the numbers are the same in both layouts


def test_release_13_changes_nothing_but_those_three_things(tmp_path):
    _, new = run(PLAIN, tmp_path)
    _, old = run(PLAIN, tmp_path, release=13)
    assert [l.replace("1,200", "1200").replace(DEFAULT_HEAD, OLDER_HEAD).replace("-" * 57, "-" * 56)
            for l in table(new)] == table(old)


def test_release_13_keeps_the_rule_after_every_fifth_row(tmp_path):
    names = "abcdefg"
    src = "set obs 1200\n" + "".join(f"generate {c} = _n\n" for c in names) + "summarize\n"
    _, old = run(src, tmp_path, release=13)
    assert table(old)[8] == "-------------+" + "-" * 56  # after 5 of 7 rows


def test_release_13_leaves_quiet_and_meanonly_alone(tmp_path):
    it, out = run("set obs 1200\ngenerate x = _n\nquietly summarize x, detail\nsummarize x, meanonly\n", tmp_path,
                  release=13)
    assert "Variable" not in out and "Percentiles" not in out
    assert it.r["N"] == 1200


@pytest.mark.parametrize("line", [
    "summarize x, detail",
    "summarize x, separator(2)",
    "summarize x, format",
    "summarize x [aweight = y]",
    "bysort y: summarize x",
])
def test_release_13_refuses_every_other_display(tmp_path, line):
    src = "set obs 1200\ngenerate x = _n\ngenerate y = 1 + mod(_n, 2)\nsort y\n" + line + "\n"
    with pytest.raises(Unsupported, match="only the plain table has a witnessed layout"):
        run(src, tmp_path, release=13)


def test_the_same_forms_are_not_refused_by_this_rule_without_the_option(tmp_path):
    _, out = run("set obs 1200\ngenerate x = _n\nsummarize x, detail\n", tmp_path)
    assert "Percentiles" in out


def test_command_line_accepts_13_only(tmp_path):
    do = tmp_path / "t.do"
    do.write_text(PLAIN)
    ok = tmp_path / "ok.log"
    assert main(["run", str(do), "--cwd", str(tmp_path), "--transcript", str(ok), "--release", "13"]) == 0
    assert OLDER_HEAD in ok.read_text()
    plain = tmp_path / "plain.log"
    assert main(["run", str(do), "--cwd", str(tmp_path), "--transcript", str(plain)]) == 0
    assert DEFAULT_HEAD in plain.read_text()


def test_command_line_refuses_release_14_before_running(tmp_path):
    do = tmp_path / "t.do"
    do.write_text(PLAIN)
    log = tmp_path / "never.log"
    with pytest.raises(SystemExit) as stop:
        main(["run", str(do), "--cwd", str(tmp_path), "--transcript", str(log), "--release", "14"])
    assert stop.value.code != 0
    assert not log.exists()


# Invented banner (release 13.9, year 2099): the reader keys on the release number, not on any author's exact line.
BANNER = "__/ /__/ 13.9  Copyright 1985-2099 StataCorp"


@pytest.mark.parametrize("text, want", [
    ("\n".join(["", "  (logo)", BANNER, "(edition line)", ". summ"]), 13),
    ("\n".join(["", BANNER.replace("13.9", "14.9"), ". summ"]), None),
    ("\n".join(["", "no banner here", ". summ"]), None),
    ("\n".join(["", BANNER, ". summ", BANNER]), None),                       # a restart: two banners
    ("\n".join([""] * 25 + [BANNER]), None),                                  # not near the top
    ("\n".join(["", ". di \"" + BANNER + "\""]), None),                       # printed by a command, not a banner
])
def test_harness_reads_a_single_banner_for_13(text, want):
    import run as R
    assert R.log_release(text) == want


def test_release_13_count_ends_under_obs(tmp_path):
    """The older count field is 10 wide, so its last digit sits under the `s` of `Obs` (G1UYL0 `|       196`)."""
    _, out = run("set obs 173\ngenerate county = _n\nsummarize county\n", tmp_path, release=13)
    lines = table(out)
    assert lines[1].index("Obs") + 2 == lines[3].index("173") + 2  # `s` above `3`
    assert lines[3].startswith("      county |       173 ")


def test_release_13_refuses_a_count_that_would_touch_the_bar():
    from ose.commands.summ import _summary_lines
    row = {"N": 999_999_999, "mean": 1.0, "sd": 0.0, "min": 1.0, "max": 1.0}
    assert _summary_lines([("x", row)], ["x"], release=13)[3].startswith("           x | 999999999 ")
    with pytest.raises(Unsupported, match="observation count"):
        _summary_lines([("x", dict(row, N=1_000_000_000))], ["x"], release=13)
