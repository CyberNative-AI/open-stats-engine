"""`xi: logit depvar i.var ...`: the one witnessed xi form (8K9BBR, substitute-21 syntax.do l.18).

The prefix must print xi's one-line map and then exactly what `logit` prints on the indicator columns written out
by hand (`gen _I<var>_<k> = (<var>==<k>) if <var><.`, lowest level omitted). A wrong reference must not pass that
comparison. Every form the witness does not show refuses.
"""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def write(tmp_path, g=None, n=600, seed=5, extra=None):
    rng = np.random.default_rng(seed)
    if g is None:
        g = np.tile([1.0, 2.0, 3.0, 4.0], n // 4)
    x = rng.normal(size=n)
    t = (rng.random(n) > 0.5).astype(float)
    eta = -1.0 + 0.5 * x - 0.4 * (g == 2) + 0.3 * (g == 3) - 0.2 * t
    d = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    cols = dict(d=d, g=np.asarray(g, dtype=float), x=x, t=t)
    cols.update(extra or {})
    write_dta(Dataset([Variable(k, "double", v) for k, v in cols.items()]), str(tmp_path / "d.dta"))


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def explicit(levels, ref, varlist, opts=", r"):
    gens = "".join(f"gen _Ig_{k} = (g=={k}) if g<.\n" for k in levels if k != ref)
    cols = " ".join(f"_Ig_{k}" for k in levels if k != ref)
    return gens + f"logit d {varlist.replace('i.g', cols)}{opts}\n"


def after_echo(out, word):
    lines = out.splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith(". ") and word in x)
    return lines[start + 1:]


@pytest.mark.parametrize("varlist", ["i.g x t", "x i.g t", "x t i.g"])
@pytest.mark.parametrize("opts", [", r", ""])
def test_xi_prints_the_map_then_the_explicit_column_fit(tmp_path, varlist, opts):
    write(tmp_path)
    it, got = run(f"use d, clear\nxi: logit d {varlist}{opts}\n", tmp_path)
    _, ref = run("use d, clear\n" + explicit([1, 2, 3, 4], 1, varlist, opts), tmp_path)
    body = after_echo(got, "xi: logit")
    assert body[0] == "i.g" + " " * 15 + "_Ig_1-4" + " " * 13 + "(naturally coded; _Ig_1 omitted)"
    assert body[1:] == after_echo(ref, "logit d")
    for k in (2, 3, 4):
        v = it.ds.var(f"_Ig_{k}")
        assert v.type == "byte" and np.array_equal(v.data, (it.ds.var("g").data == k).astype(float))
    assert not it.ds.has("_Ig_1")


def test_a_wrong_reference_does_not_match(tmp_path):
    # control: the comparison above must be able to fail; reference 4 moves the constant and the dummy rows
    write(tmp_path)
    _, got = run("use d, clear\nxi: logit d i.g x t, r\n", tmp_path)
    _, wrong = run("use d, clear\n" + explicit([1, 2, 3, 4], 4, "i.g x t"), tmp_path)
    a, b = after_echo(got, "xi: logit")[1:], after_echo(wrong, "logit d")
    assert a != b
    cons = [r for r in a if r.strip().startswith("_cons |")], [r for r in b if r.strip().startswith("_cons |")]
    assert cons[0] != cons[1]
    same = [r for r in a if r.strip().startswith(("x |", "t |"))]
    assert same and all(r in b for r in same)  # the other regressors do not depend on the reference


def test_quietly_xi_prints_nothing(tmp_path):
    write(tmp_path)
    _, out = run("use d, clear\nquietly xi: logit d i.g x\n", tmp_path)
    assert [x for x in after_echo(out, "xi: logit") if x.rstrip() != "."] == []  # only the closing prompt


def test_the_xi_label_is_not_guessed(tmp_path):
    write(tmp_path)
    it, _ = run("use d, clear\nxi: logit d i.g x\n", tmp_path)
    with pytest.raises(Unsupported, match="variable label xi writes"):
        it.ds.var("_Ig_2").label


@pytest.mark.parametrize("cmd", [
    "xi: probit d i.g x",   # was `xi: regress` until the 4YXPHO form was added: that estimator now builds
    "xi: logistic d i.g x",
    "xi logit d i.g x",
    "xi: logit d i.g i.t x",
    "xi: logit d i.g*i.t x",
    "xi: logit d i.g*x",
    "xi: logit d I.g x",
    "xi: logit d ib2.g x",
    "xi: logit d g#t x",
    "xi: logit d x",
    "xi: logit d i.g x if t==1",
    "xi: logit d i.g x in 1/100",
    "xi: logit d i.g x [pw=t]",
    "xi: logit d i.g x*",
    "xi: logit d i.g x-t",
])
def test_unwitnessed_statements_refuse(tmp_path, cmd):
    write(tmp_path)
    with pytest.raises(Unsupported, match="not implemented: xi: "):
        run("use d, clear\n" + cmd + "\n", tmp_path)


@pytest.mark.parametrize("g, why", [
    (np.tile([1.0, 2.0, 4.0], 200), "levels"),               # gap
    (np.tile([0.5, 1.5, 2.5], 200), "levels"),               # not integers
    (np.tile([-1.0, 0.0, 1.0], 200), "levels"),              # negative
    (np.tile([8.0, 9.0, 10.0], 200), "levels"),              # two digits
    (np.ones(600), "levels"),                                # one level
    (np.where(np.arange(600) == 7, np.nan, np.tile([1.0, 2.0, 3.0], 200)), "missing"),
])
def test_unwitnessed_levels_refuse(tmp_path, g, why):
    write(tmp_path, g=g, n=600)
    with pytest.raises(Unsupported, match=why):
        run("use d, clear\nxi: logit d i.g x\n", tmp_path)


def test_existing_indicator_variables_refuse(tmp_path):
    write(tmp_path, extra={"_Iold": np.zeros(600)})
    with pytest.raises(Unsupported, match="existing _I"):
        run("use d, clear\nxi: logit d i.g x\n", tmp_path)


def test_names_xi_may_truncate_refuse(tmp_path):
    write(tmp_path, extra={"groupnumber": np.tile([1.0, 2.0, 3.0], 200)})
    with pytest.raises(Unsupported, match="longer than 9"):
        run("use d, clear\nxi: logit d i.groupnumber x\n", tmp_path)


def test_abbreviated_names_refuse(tmp_path):
    write(tmp_path, extra={"grp": np.tile([1.0, 2.0, 3.0], 200)})
    with pytest.raises(Unsupported, match="abbreviated"):
        run("use d, clear\nxi: logit d i.gr x\n", tmp_path)


def test_an_omit_characteristic_refuses(tmp_path):
    write(tmp_path)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.exec_line("use d, clear")
    it.ds.chars["g"] = {"omit": "3"}
    with pytest.raises(Unsupported, match="omit characteristic"):
        it.exec_line("xi: logit d i.g x")


def test_an_unknown_variable_is_the_usual_error(tmp_path):
    write(tmp_path)
    with pytest.raises(StataError):
        run("use d, clear\nxi: logit d i.nosuch x\n", tmp_path)
