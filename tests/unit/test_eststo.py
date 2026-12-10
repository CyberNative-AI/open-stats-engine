"""eststo: the forms the open-list logs show (7MYOFM, LJXGBB, 5T2U2K), and refusals for the ones they do not.

Layout facts pinned here come from those logs: the line "(estN stored)" prints even after a quiet estimator,
directly under a loud estimator's table, and a blank line follows it; `eststo clear` prints nothing and
numbering starts again at est1. The replay on real data is the harness case for 5T2U2K's appendix do-file.
"""
import io
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

from test_reghdfe import panel  # noqa: E402


def mk():
    rng = np.random.default_rng(7)
    x = rng.normal(size=60)
    z = rng.normal(size=60)
    y = 1.0 + 2.0 * x - 0.5 * z + rng.normal(size=60)
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(n, "double", v) for n, v in (("y", y), ("x", x), ("z", z))])
    return it, out


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def test_quiet_prefix_prints_only_the_stored_line():
    it, out = mk()
    it.dispatch("eststo: quietly regress y x z")
    assert out.getvalue() == "(est1 stored)\n"
    assert it.estimates["est1"]["N"] == 60
    it.dispatch("eststo: qui regress y x")
    assert out.getvalue().endswith("(est2 stored)\n")
    assert it.estimates["est2"]["df_m"] == 1


def test_loud_estimator_prints_its_table_then_the_line():
    it, out = mk()
    it.dispatch("eststo: regress y x")
    lines = out.getvalue().splitlines()
    assert lines[-1] == "(est1 stored)"
    assert lines[-2].startswith("-----") and "Number of obs" in out.getvalue()


def test_same_results_as_estimates_store():
    it, _ = mk()
    it.dispatch("regress y x z")
    it.dispatch("estimates store hand")
    it.dispatch("eststo: quietly regress y x z")
    a, b = it.estimates["hand"], it.estimates["est1"]
    assert a.keys() == b.keys()
    assert np.array_equal(a["_b"], b["_b"]) and np.array_equal(a["V"], b["V"])
    assert it.e is not b  # a copy, not the live results


def test_clear_forgets_only_its_own_models_and_numbering_restarts():
    it, out = mk()
    it.dispatch("regress y x")
    it.dispatch("estimates store keep")
    it.dispatch("eststo: quietly regress y x")
    it.dispatch("eststo: quietly regress y z")
    n = len(out.getvalue())
    it.dispatch("eststo clear")
    assert len(out.getvalue()) == n  # prints nothing
    assert set(it.estimates) == {"keep"}
    it.dispatch("eststo: quietly regress y z")
    assert out.getvalue().endswith("(est1 stored)\n") and "est1" in it.estimates


def test_clear_all_resets_numbering():
    it, out = mk()
    it.dispatch("eststo: quietly regress y x")
    it.dispatch("clear all")
    it.ds = mk()[0].ds
    it.dispatch("eststo: quietly regress y x")
    assert out.getvalue().endswith("(est1 stored)\n")


def test_named_and_bare_forms():
    it, out = mk()
    it.dispatch("eststo m1: quietly regress y x")
    assert out.getvalue() == ""  # a named store prints no line (0 of 1,538 named prefixes in public logs)
    assert "m1" in it.estimates
    it.dispatch("regress y z")
    it.dispatch("eststo")
    assert out.getvalue().endswith("(est2 stored)\n")  # the count of models eststo holds, plus one
    assert it.estimates["est2"]["_colnames"] == ["z", "_cons"]


def test_titled_prefix_stores_only_a_snapshot_title():
    it, out = mk()
    it.dispatch('eststo, title("Baseline: all rows"): quietly regress y x')
    it.dispatch('eststo adjusted, title("Adjusted"): quietly regress y x z')
    assert out.getvalue() == "(est1 stored)\n"
    assert it.estimates["est1"]["_eststo_title"] == "Baseline: all rows"
    assert it.estimates["adjusted"]["_eststo_title"] == "Adjusted"
    assert "_eststo_title" not in it.e
    it.dispatch("eststo clear")
    it.dispatch("eststo: quietly regress y x")
    assert "_eststo_title" not in it.estimates["est1"]


def test_name_without_a_colon_stores_the_active_estimates_silently():
    # 672 echoes of `eststo name` in 53 census logs, none followed by output (EX9SDT stores margins posts so).
    it, out = mk()
    it.dispatch("quietly regress y x")
    it.dispatch("eststo m1")
    assert out.getvalue() == ""
    assert it.estimates["m1"]["_colnames"] == ["x", "_cons"]
    it.dispatch("quietly regress y z")
    it.dispatch("eststo")
    assert out.getvalue() == "(est2 stored)\n"
    it.dispatch("eststo m1")                 # a named set is replaced, silently (public help; YVFD9A log)
    assert out.getvalue() == "(est2 stored)\n"
    assert it.estimates["m1"]["_colnames"] == ["z", "_cons"]
    it.dispatch("eststo clear")
    assert "m1" not in it.estimates


def test_name_without_a_colon_and_no_estimates_is_an_error():
    it, _ = mk()
    with pytest.raises(StataError) as e:
        it.dispatch("eststo m1")
    assert e.value.rc == 301


def test_bare_with_no_estimates_is_an_error():
    it, _ = mk()
    with pytest.raises(StataError) as e:
        it.dispatch("eststo")
    assert e.value.rc == 301


def test_estimator_failure_stores_nothing():
    it, out = mk()
    with pytest.raises(StataError):
        it.dispatch("eststo: quietly regress y nosuchvar")
    assert it.estimates == {} and "stored" not in out.getvalue()


@pytest.mark.parametrize("line", [
    "eststo drop est1",                    # no log shows what it prints
    "eststo m1 m2: quietly regress y x",   # two names
    "eststo, title(a): quietly regress y x",
    'eststo, title(""): quietly regress y x',
    'eststo, title("A") prefix(m): quietly regress y x',
    'eststo m1, title("A")',              # even a quoted title needs a prefix command
    "eststo m1, title(a)",                 # options without a colon: no log shows them
    "eststo: summarize x",                 # the command stores no estimates
])
def test_unwitnessed_forms_raise_unsupported(line):
    it, _ = mk()
    it.dispatch("regress y x")  # active estimates exist, so a bare-form mistake would store them
    it.estimates.clear()
    with pytest.raises(Unsupported):
        it.dispatch(line)
    assert it.estimates == {}


def test_unbuilt_estimator_stops_at_the_estimator():
    it, _ = mk()
    with pytest.raises(Unsupported) as e:
        it.dispatch("eststo: quietly xtreg y x, fe")
    assert e.value.cmd == "xtreg" and it.estimates == {}


def test_do_file_layout(tmp_path):
    it, _ = mk()
    write_dta(it.ds, str(tmp_path / "d.dta"))
    src = ("use d, clear\n eststo clear\n\neststo: quietly regress y x\n\neststo: quietly regress y x z\n"
           "estimates store byhand\neststo clear\n")
    it2, out = run(src, tmp_path)
    assert out.splitlines()[2:13] == [". ", ". eststo: quietly regress y x", "(est1 stored)", "", ". ",
                                      ". eststo: quietly regress y x z", "(est2 stored)", "",
                                      ". estimates store byhand", ". eststo clear", ". "]
    assert set(it2.estimates) == {"byhand"}


def test_esttab_reads_eststo_models_like_hand_stored(tmp_path):
    d = panel()
    d["post"] = (d["year"] >= 4).astype(float)
    vs = [Variable(k, "double", d[k].astype(float)) for k in ("y", "x1", "g", "firm", "year", "ind_year", "post")]
    write_dta(Dataset(vs), str(tmp_path / "p.dta"))
    est = ("reghdfe y c.x1##i.post, absorb(firm ind_year) cluster(firm)\n",
           "reghdfe y c.x1##i.post i.g, absorb(firm ind_year) cluster(firm)\n")
    tab = ('esttab {} using "{}.csv", replace mtitle(a b) se b(%12.4f) star(* 0.1 ** 0.05 *** 0.01) '
           's(N r2_a, fmt(%9.0f %9.4f %9.4f)) compress nogaps\n')
    run("use p, clear\n" + est[0] + "est store m1\n" + est[1] + "est store m2\n" + tab.format("m1 m2", "hand"), tmp_path)
    run("use p, clear\neststo clear\neststo: quietly " + est[0] + "eststo: quietly " + est[1]
        + tab.format("est1 est2", "viaeststo"), tmp_path)
    assert (tmp_path / "hand.csv").read_bytes() == (tmp_path / "viaeststo.csv").read_bytes()


def test_named_prefix_replaces_an_eststo_model_silently(tmp_path):
    # YVFD9A Covidrisk_appendix stores m1a and m1b for one table, stores them again with other models for the
    # next and reads them by name in esttab; the log prints the new fit and no error. Invented data and models.
    it, _ = mk()
    write_dta(it.ds, str(tmp_path / "d.dta"))
    tab = 'esttab {} using "{}.rtf", replace se\n'
    _, out = run("use d, clear\neststo a: quietly regress y x\neststo b: quietly regress y z\n"
                 "eststo a: quietly regress y x z\n" + tab.format("a b", "replaced"), tmp_path)
    assert "stored" not in out and "error" not in out.lower()
    run("use d, clear\nquietly regress y x z\nest store a\nquietly regress y z\nest store b\n"
        + tab.format("a b", "hand"), tmp_path)
    assert (tmp_path / "replaced.rtf").read_bytes() == (tmp_path / "hand.rtf").read_bytes()


def test_replacement_leaves_the_unnamed_list_refused_until_clear():
    # No log shows where a replaced name sits in eststo's own list, which esttab/estout read when given no names.
    from ose.commands.eststo import listed
    it, _ = mk()
    it.dispatch("eststo a: quietly regress y x")
    it.dispatch("eststo b: quietly regress y z")
    assert listed(it) == ["a", "b"]
    it.dispatch("eststo a: quietly regress y x z")
    assert it.estimates["a"]["_colnames"] == ["x", "z", "_cons"]
    with pytest.raises(Unsupported):
        listed(it)
    with pytest.raises(Unsupported):
        it.dispatch('esttab using "t.rtf", replace')
    it.dispatch("eststo: quietly regress y x")   # numbering still counts eststo's models once each
    assert "est3" in it.estimates
    it.dispatch("eststo clear")
    it.dispatch("eststo a: quietly regress y x")
    assert listed(it) == ["a"]


def test_replacing_a_model_stored_by_hand_stays_refused():
    it, _ = mk()
    it.dispatch("quietly regress y x")
    it.dispatch("estimates store a")
    with pytest.raises(Unsupported):
        it.dispatch("eststo a: quietly regress y z")
    assert it.estimates["a"]["_colnames"] == ["x", "_cons"]
