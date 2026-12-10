"""Exercise the command through real interpreter dispatch."""
from io import StringIO
import math
import os
from pathlib import Path

import pytest

from test_core import run
from ose import missing as M
from ose.errors import StataError, Unsupported
from ose.interp import Interp


def test_plain_summary_abbreviates_long_variable_names(tmp_path):
    names = ("short", "sensor_count", "student_score", "spatial_accuracy_index")
    setup = "set obs 3\n" + "".join(f"generate {name} = _n\n" for name in names)
    _, out = run(setup + f"summarize {' '.join(names)}\n", tmp_path)

    rows = [line.partition("|") for line in out.splitlines() if "|" in line]
    assert [label for label, _, _ in rows[1:]] == [
        "       short ",
        "sensor_count ",
        "student_sc~e ",
        "spatial_ac~x ",
    ]
    assert [cells.split() for _, _, cells in rows[1:]] == [["3", "2", "1", "1", "3"]] * 4


def test_plain_summary_rules_off_every_five_rows(tmp_path):
    names = [f"v{i}" for i in range(1, 12)]
    setup = "set obs 3\n" + "".join(f"generate {name} = _n\n" for name in names)
    _, out = run(setup + f"summarize {' '.join(names)}\n", tmp_path)

    lines = [line for line in out.splitlines() if "|" in line or line.startswith("-------------+")]
    body = ["R" if line.startswith("-------------+") else "D" for line in lines[2:]]
    assert "".join(body) == "DDDDDRDDDDDRD"


@pytest.mark.parametrize("kind", ["aw", "fweight"])
def test_weighted_results_against_independent_reference(tmp_path, kind):
    values = [1.25, -2.5, 8.0, 10.5]
    weights = [2, 1, 4, 3]
    setup = """set obs 8
generate double x = .
generate double w = .
replace x = 99 in 6/8
replace w = 0 in 6
replace w = .a in 7
replace w = -1 in 8
"""
    for i, (x, weight) in enumerate(zip(values, weights), start=1):
        setup += f"replace x = {x} in {i}\nreplace w = {weight} in {i}\n"
    setup += "replace w = 17 in 5\n"
    it, _ = run(setup + f"summarize x if _n < 8 in 1/8 [{kind}=w], meanonly\n", tmp_path)

    if kind == "aw":
        total = sum(weights)
        mean = math.fsum(x * w for x, w in zip(values, weights)) / total
        # Weighted, uncentered second moment minus squared mean, with sample correction.
        second = math.fsum(x * x * w for x, w in zip(values, weights)) / total
        n = len(values)
        variance = (second - mean**2) * n / (n - 1)
    else:
        expanded = [x for x, w in zip(values, weights) for _ in range(w)]
        n = len(expanded)
        mean = math.fsum(expanded) / n
        variance = math.fsum((x - mean) ** 2 for x in expanded) / (n - 1)
    expected = {"N": n, "sum_w": sum(weights), "sum": math.fsum(x * w for x, w in zip(values, weights)),
                "mean": mean, "Var": variance, "sd": math.sqrt(variance), "min": min(values), "max": max(values)}
    assert it.r == pytest.approx(expected, rel=1e-12)


def test_analytic_weight_scaling_and_frequency_replication(tmp_path):
    setup = "set obs 3\ngenerate double x = _n\ngenerate double w = _n\n"
    aw, _ = run(setup + "sum x [aweight=w], meanonly\n", tmp_path)
    scaled, out = run(setup + "sum x [aw=w/4], meanonly\n", tmp_path)
    assert scaled.r["mean"] == pytest.approx(aw.r["mean"], rel=1e-12)
    assert scaled.r["sd"] == pytest.approx(aw.r["sd"], rel=1e-12)
    assert scaled.r["sum_w"] == 1.5
    assert scaled.r["sum"] == pytest.approx(3.5)
    assert "Variable |" not in out
    one, _ = run(setup + "sum x in 2 [aw=w], meanonly\n", tmp_path)
    assert one.r["N"] == 1 and one.r["sd"] == M.SYSMISS
    replicated, _ = run(setup + "sum x in 2 [fw=w], meanonly\n", tmp_path)
    assert replicated.r["N"] == 2 and replicated.r["sd"] == 0


@pytest.mark.parametrize("weight", ["[pw=1]", "[iweight=1]", "[aw=1], detail"])
def test_unwitnessed_weight_modes_stop(tmp_path, weight):
    with pytest.raises(Unsupported):
        run(f"set obs 1\ngen x = 1\nsum x {weight}\n", tmp_path)


@pytest.mark.parametrize(("weight", "rc"), [("aw=-1", 402), ("fw=1.5", 401), ('aw="x"', 109)])
def test_invalid_weights_fail(tmp_path, weight, rc):
    with pytest.raises(StataError) as caught:
        run(f"set obs 1\ngen x = 1\nsum x [{weight}]\n", tmp_path)
    assert caught.value.rc == rc


def test_group_summary_uses_group_relative_if_weights_and_last_returns(tmp_path):
    setup = "set obs 6\ngen g = 2 - mod(_n, 2)\ngen x = _n\n"
    it, out = run(setup + "bysort g (x): su x if _n > 1\n", tmp_path)
    assert out.index("-> g = 1") < out.index("-> g = 2")
    assert "-" * 79 in out
    assert it.r["mean"] == 5
    it, out = run(setup + "quietly bysort g (x): su x if _n > 1 [fw=_n]\n", tmp_path)
    assert "Variable |" not in out
    assert tuple(it.ds.find("x").data) == (1, 3, 5, 2, 4, 6)
    assert it.r["N"] == 5
    assert it.r["mean"] == pytest.approx((2 * 4 + 3 * 6) / 5, rel=1e-12)
    assert it.by is None
    with pytest.raises(StataError, match="not sorted"):
        run(setup + "by g: summarize x\n", tmp_path)


def test_group_detail_and_empty_last_sample(tmp_path):
    setup = "set obs 4\ngen g = ceil(_n / 2)\ngen x = _n\n"
    it, out = run(setup + "quietly by g: su x, detail\n", tmp_path)
    assert "Percentiles" not in out
    assert it.r["p50"] == 3.5
    empty, out = run(setup + "quietly by g: su x if g == 1, detail\n", tmp_path)
    assert "no observations" not in out
    assert empty.r == {"N": 0.0, "sum_w": 0.0, "sum": 0.0}


@pytest.mark.parametrize("body", [
    "clear\nset linesize 117\nsum [aw=2]",
    "sum x [fw=2]",
    "sum x [aw=2]",
    "set linesize 117\nsum x [aw=2], format",
    "set linesize 117\nsum x [aw=2], separator(0)",
    "set linesize 117\nsum x if _n == 1 [aw=2]",
    "by g: sum x [aw=2]",
    "by g: sum x, detail",
    "by g: sum x, format",
    "by g: sum x, meanonly",
    "by g: sum x g",
    "by g x: sum x",
    "by g: sum x if g == 1",
    "gen str1 s = \"g\"\nby s: sum x",
    "label define group 1 \"First\"\nlabel values g group\nby g: sum x",
    "set linesize 117\nby g: sum x",
])
def test_unwitnessed_summary_output_stops_before_printing(tmp_path, body):
    source = tmp_path / "summary.do"
    source.write_text("set obs 4\ngenerate g = ceil(_n / 2)\ngenerate x = _n\n" + body + "\n")
    out = StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    with pytest.raises(Unsupported):
        it.run_file(str(source))
    printed = out.getvalue().splitlines()
    assert not any("Variable |" in line or line.startswith("-> ") for line in printed)


@pytest.mark.skipif(not os.environ.get("OSE_CHECK_PUBLISHED_SUMMARIZE"), reason="uses open archive inputs")
def test_published_summarize_blocks(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "harness"))
    import cases
    from run import run_case

    if "OSE_CACHE" not in os.environ:
        monkeypatch.setattr(cases, "CACHE", str(tmp_path / "source"))
    witness = cases.load(root / "tests/cases/open/blocks/published-summarize.json")
    for entry in witness:
        case = cases.load(root / "tests/cases/open" / (entry["case"] + ".json"))
        result = run_case(case, str(tmp_path / "work"))
        blocks = [row for row in result["commands"] if row["cmd"].startswith(entry["command_prefix"])]
        assert len(blocks) == entry["blocks"], (case["id"], blocks)
        # Rules .14: a `;`-delimited echo is AMBIGUOUS (no credit) even when the table agrees; the printed
        # output must still compare equal, and every plain-echo block must match strictly.
        for row in blocks:
            if row["echo_ambiguous"]:
                assert row["cls"] == "AMBIGUOUS", (case["id"], row)
            else:
                assert row["cls"] == "MATCH" and row["strict"] and row["approx"] == 0, (case["id"], row)
