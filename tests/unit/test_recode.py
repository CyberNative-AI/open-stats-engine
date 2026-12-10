"""recode on data of ours, shaped on authors' logs from the open list.

Witnessed (open-list logs): QSUKIB study 1 and 2 (file ids 7240999, 7241004): `generate()` message, variable
label with and without a source label, value label not carried, a rule to missing counted as a difference; the
counts 1255/2084 reproduce on the package's own data. JBOGC9 (3535358): in-place message per variable, 0 changes.
HNPXO1 (14443865, 2026 release): thousands comma in the count. Everything else here pins recorded behaviour
(docs/estimators/recode.md) or a refusal.
"""

import io
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import missing as M  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

S = M.SYSMISS


def mk(cols, labels=None, typ="double"):
    vs = [Variable(n, typ, np.asarray(v, dtype=np.float64), label=lab, vlabel=vl) for n, v, lab, vl in cols]
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs, value_labels=labels or {})
    return it, out


def test_generate_message_label_and_counts():
    # Invented counts; the layout (generate() message with a thousands comma, label) is witnessed in QSUKIB.
    q = np.repeat([1.0, 2, 3, 4, S], [1460, 590, 520, 140, 1])
    it, out = mk([("q7", q, "", "")])
    it.dispatch("recode q7 (1=1) (2=0) (3=0) (4=0), gen(dem7)")
    it.dispatch("recode q7 (1=0) (2=1) (3=0) (4=0), generate(rep7)")
    assert out.getvalue() == ("(1,250 differences between q7 and dem7)\n"
                              "(2,710 differences between q7 and rep7)\n")
    dem = it.ds.var("dem7")
    assert dem.label == "RECODE of q7"
    assert dem.data[-1] == S  # an unmatched missing value is copied
    assert dem.data[:1460].tolist() == [1.0] * 1460 and set(dem.data[1460:-1]) == {0.0}
    assert it.ds.var("q7").data.tolist() == q.tolist()  # the source is untouched
    it.dispatch("tab q7 dem7")
    assert "|     RECODE of q7\n" in out.getvalue()


def test_generate_one_letter_abbreviation():
    # `g()` is accepted as generate() (QQGCLX Main_analysis l.9/13); values and counts are ours.
    it, out = mk([("k", np.array([0.0, 1, 2, 3, 4, 5]), "", "")])
    it.dispatch("recode k (0 1=1) (2 3=2) (4 5=3), g(k3)")
    assert out.getvalue() == "(4 differences between k and k3)\n"  # 0, 3, 4, 5 change
    assert it.ds.var("k3").data.tolist() == [1.0, 1, 2, 2, 3, 3]


def test_generate_label_carries_source_label_but_not_value_labels():
    it, out = mk([("r3", [1, 2, 3], "Rating", "lab")], {"lab": {1: "control"}})
    it.dispatch("recode r3 (1=1) (2=0) (3=0), gen(d)")
    d = it.ds.var("d")
    assert d.label == "RECODE of r3 (Rating)"
    assert d.vlabel == ""


def test_rule_to_missing_counts_as_a_difference():
    g = np.repeat([1.0, 2, 3, 4, 5], [372, 366, 381, 357, 349])
    it, out = mk([("g5", g, "", "")])
    it.dispatch("recode g5 (1=.) (2=0) (3=0) (4=1) (5=1), gen(x)")
    assert out.getvalue() == "(1,825 differences between g5 and x)\n"
    x = it.ds.var("x").data
    assert int((x == S).sum()) == 372 and int((x == 0).sum()) == 747 and int((x == 1).sum()) == 706


def test_in_place_message_per_variable_and_sort_order():
    it, out = mk([("a", [1, 2, 3, 4], "", ""), ("b", [5, 5, 5, 5], "", "")])
    it.ds.sortedby = ["b", "a"]
    it.dispatch("recode a b (2015 = 2002)")
    assert out.getvalue() == "(a: 0 changes made)\n(b: 0 changes made)\n"
    assert it.ds.sortedby == ["b", "a"]
    it.dispatch("recode a ( 1 3 = 9) (4 2 = 7)")
    assert out.getvalue().endswith("(a: 4 changes made)\n")
    assert it.ds.var("a").data.tolist() == [9, 7, 9, 7]
    assert it.ds.sortedby == ["b"]


def test_first_matching_rule_wins():
    it, _ = mk([("v", [1, 2, 3], "", "")])
    it.dispatch("recode v (1=2) (2=1) (1 2 3=0)")
    assert it.ds.var("v").data.tolist() == [2, 1, 0]


def test_ranges_min_max_and_missing_keywords():
    v = [1, 2, 3, 4, 5, S, M.EXT["a"]]
    it, _ = mk([("v", v, "", "")])
    it.dispatch("recode v (min/2=0) (4/max=9) (missing=-1), gen(a)")
    assert it.ds.var("a").data.tolist() == [0, 0, 3, 9, 9, -1, -1]
    it.dispatch("recode v (. = 0) (.a = .b) (nonmissing = 1), gen(b)")
    assert it.ds.var("b").data.tolist() == [1, 1, 1, 1, 1, 0, M.EXT["b"]]
    it.dispatch("recode v (3=30) (else=.), gen(c)")
    assert it.ds.var("c").data.tolist() == [S, S, 30, S, S, S, S]
    it.dispatch("recode v (min=10) (max=50) (*=0), gen(d)")
    assert it.ds.var("d").data.tolist() == [10, 0, 0, 0, 50, 0, 0]
    it.dispatch("recode v (1 / 3 = 7), gen(e)")
    assert it.ds.var("e").data.tolist() == [7, 7, 7, 4, 5, S, M.EXT["a"]]


def test_if_in_place_and_generate_with_copyrest():
    it, out = mk([("v", [1, 2, 1, 2], "", ""), ("k", [0, 0, 1, 1], "", "")])
    it.dispatch("recode v (1=5) if k==1, gen(w) copyrest")
    assert it.ds.var("w").data.tolist() == [1, 2, 5, 2]
    assert out.getvalue() == "(1 differences between v and w)\n"
    it.dispatch("recode v (2=0) in 1/2")
    assert it.ds.var("v").data.tolist() == [1, 0, 1, 2]
    assert out.getvalue().endswith("(v: 1 change made)\n")


def test_storage_widens_only_for_new_variables():
    it, _ = mk([("b", [1, 2], "", "")], typ="byte")
    it.dispatch("recode b (1=1900), gen(y)")
    assert it.ds.var("y").type == "int"
    it.dispatch("recode b (2=3), gen(z)")
    assert it.ds.var("z").type == "byte"
    with pytest.raises(Unsupported):
        it.dispatch("recode b (1=1900)")
    assert it.ds.var("b").data.tolist() == [1, 2]


@pytest.mark.parametrize("cmd", [
    'recode v (1=1 "yes") (2=0 "no"), gen(x)',        # value labels made by rules
    "recode v (1=0) if v>0, gen(x)",                  # out-of-sample rows without copyrest
    "recode v (1=0), prefix(n_)",
    "recode v (1=0), gen(x) test",
    "recode vv (1=0)",                                 # abbreviation
    "recode v* (1=0)",
    "recode v 1=0",                                    # rule without parentheses
    "recode v (1=a)",
    "recode v (1/.=0)",
])
def test_unseen_forms_refuse(cmd):
    it, out = mk([("vvv", [1, 2], "", ""), ("v", [1, 2], "", "")])
    before = [x.name for x in it.ds.vars]
    with pytest.raises(Unsupported):
        it.dispatch(cmd)
    assert out.getvalue() == ""
    assert [x.name for x in it.ds.vars] == before


def test_decimal_rule_needs_double_storage_and_strings_refuse():
    it, _ = mk([("f", [0.5, 1], "", "")], typ="float")
    with pytest.raises(Unsupported):
        it.dispatch("recode f (0.5=1)")
    it, _ = mk([("d", [0.5, 1], "", "")])
    it.dispatch("recode d (0.5=1)")
    assert it.ds.var("d").data.tolist() == [1, 1]
    it.ds.add(Variable("s", "str1", np.array(["a", "b"], dtype=object)))
    with pytest.raises(Unsupported):
        it.dispatch("recode s (2=7)")


def test_errors():
    it, _ = mk([("v", [1, 2], "", ""), ("w", [1, 2], "", "")])
    with pytest.raises(StataError):
        it.dispatch("recode v (1=0), gen(w)")      # existing variable
    with pytest.raises(StataError):
        it.dispatch("recode v w (1=0), gen(x)")    # one name for two variables
    with pytest.raises(StataError):
        it.dispatch("recode v (else=0) (1=2)")     # else not last
