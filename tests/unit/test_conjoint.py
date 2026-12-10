"""conjoint est(amce) / est(mm) on an invented design (docs/estimators/conjoint.md).

The design has a 3x3 attribute pair (A, B) with one structural-zero cell, one more attribute C and a subgroup
variable S. The engine is checked three ways: against numbers a statsmodels fit produced in a container (FIXTURE,
full precision, from `check_conjoint_statsmodels.py` in the hand-back; the data is `design()` below), against a numpy
reference written here from explicit contrast vectors, and against the printed layout. Everything the open log does
not show is a pin on a refusal.
"""

import io
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import missing as M  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

S = M.SYSMISS
CMD = "conjoint y A B C, est(amce) id(id) constraint(A#B)"
MM = "conjoint y A B C, est(mm) id(id)"


def lcg(seed):
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        yield (state >> 33) / 2**31


def design(variant="zero"):
    """36 respondents x 6 profiles. A, B have 3 levels, C has 2, S has 2. (A=3, B=3) never occurs.

    variant "one": A=3 occurs only with B=2 (a level seen with one level of the other attribute).
    variant "none": A=3 occurs only with B=3 and A=1 never with B=3, so A=3 vs A=1 has no shared cell.
    """
    u = lcg(0x3039)
    ids, y, a, b, c, s = [], [], [], [], [], []
    for respondent in range(1, 37):
        shift = 0.12 * (next(u) - 0.5)
        for _ in range(6):
            av, bv, cv = 1 + int(next(u) * 3), 1 + int(next(u) * 3), 1 + int(next(u) * 2)
            if variant == "zero" and (av, bv) == (3, 3):
                bv = 1 + int(next(u) * 2)
            if variant == "one" and av == 3:
                bv = 2
            if variant == "none":
                if av == 3:
                    bv = 3
                elif av == 1 and bv == 3:
                    bv = 2
            p = 0.5 + 0.08 * (av == 2) - 0.10 * (av == 3) + 0.05 * (bv == 2) - 0.07 * (bv == 3) + 0.06 * (cv == 2) + shift
            ids.append(respondent)
            y.append(1.0 if next(u) < p else 0.0)
            a.append(float(av))
            b.append(float(bv))
            c.append(float(cv))
            s.append(2.0 if respondent % 3 == 0 else 1.0)
    return {"id": ids, "y": y, "A": a, "B": b, "C": c, "S": s}


def mk(variant="zero", linesize=90, **extra):
    cols = design(variant)
    cols.update(extra)
    labels = {"A": ("Attribute A", ("a one", "a two", "a three")),
              "B": ("Attribute B", ("b one", "b two", "b three")),
              "C": ("Attribute C", ("10 units", "25 units"))}
    variables, value_labels = [], {}
    for name, values in cols.items():
        v = Variable(name, "double", np.asarray(values, dtype=np.float64))
        if name in labels:
            v.label = labels[name][0]
            v.vlabel = name.lower() + "lab"
            value_labels[v.vlabel] = {k + 1: t for k, t in enumerate(labels[name][1])}
        if name == "S":
            v.label = "Subgroup"
            v.vlabel = "slab"
            value_labels["slab"] = {1: "low-income", 2: "high income"}
        variables.append(v)
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(variables, value_labels=value_labels)
    it.dispatch(f"set linesize {linesize}")
    return it, out


def results(it, name="results"):
    it.dispatch(f"matrix got = e({name})")
    return it.matrices["got"]


# ---- independent references -------------------------------------------------------------------------------------

def cluster_fit(x, y, ids):
    """OLS, CR1 cluster covariance by an explicit loop over respondents (written apart from the engine)."""
    n, k = x.shape
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ b
    bread = np.linalg.inv(x.T @ x)
    meat = np.zeros((k, k))
    clusters = sorted(set(ids))
    for g in clusters:
        rows = [i for i, v in enumerate(ids) if v == g]
        score = x[rows].T @ resid[rows]
        meat += np.outer(score, score)
    G = len(clusters)
    return b, bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - k)), G


def six(est, se, G, h0):
    t = (est - h0) / se
    q = stats.t.ppf(0.975, G - 1)
    return [est, se, t, 2 * stats.t.sf(abs(t), G - 1), est - q * se, est + q * se]


def ref_amce(cols, rows=None, base_c=1):
    """The A#B-constrained AMCEs for this design, with the contrast vectors written out cell by cell."""
    sel = np.arange(len(cols["y"])) if rows is None else np.flatnonzero(rows)
    y = np.array(cols["y"])[sel]
    A, B, C = (np.array(cols[k])[sel].astype(int) for k in "ABC")
    ids = np.array(cols["id"])[sel].tolist()
    cells = sorted(set(zip(A.tolist(), B.tolist())))
    assert (3, 3) not in cells and len(cells) == 8
    c_levels = [lv for lv in (1, 2) if lv != base_c]
    x = [np.ones(len(y))] + [(C == lv).astype(float) for lv in c_levels]
    x += [((A == u) & (B == v)).astype(float) for (u, v) in cells[1:]]
    x = np.column_stack(x)
    b, v, G = cluster_fit(x, y, ids)
    offset = 1 + len(c_levels)

    def cell(u, w):
        out = np.zeros(x.shape[1])
        if (u, w) != cells[0]:
            out[offset + cells.index((u, w)) - 1] = 1
        return out

    third = [(cell(2, w) - cell(1, w)) for w in (1, 2, 3)]
    a2 = sum(third) / 3
    a3 = ((cell(3, 1) - cell(1, 1)) + (cell(3, 2) - cell(1, 2))) / 2
    b2 = sum(cell(u, 2) - cell(u, 1) for u in (1, 2, 3)) / 3
    b3 = sum(cell(u, 3) - cell(u, 1) for u in (1, 2)) / 2
    other = np.zeros(x.shape[1])
    other[1] = 1.0
    vectors = {"A2": a2, "A3": a3, "B2": b2, "B3": b3, "C": other}
    return {k: six(float(w @ b), float(np.sqrt(w @ v @ w)), G, 0.0) for k, w in vectors.items()}, G


def ref_mm(cols, rows=None):
    sel = np.arange(len(cols["y"])) if rows is None else np.flatnonzero(rows)
    y = np.array(cols["y"])[sel]
    ids = np.array(cols["id"])[sel].tolist()
    out = {}
    for name, k in (("A", 3), ("B", 3), ("C", 2)):
        code = np.array(cols[name])[sel].astype(int)
        x = np.column_stack([(code == lv).astype(float) for lv in range(1, k + 1)])
        b, v, G = cluster_fit(x, y, ids)
        for lv in range(k):
            out[f"{name}{lv + 1}"] = six(float(b[lv]), float(np.sqrt(v[lv, lv])), G, 0.5)
    return out, G


def close(got, want, tol=1e-9):
    assert np.allclose(np.array(got, dtype=float), np.array(want, dtype=float), rtol=0, atol=tol), (got, want)


# Full-precision numbers from the statsmodels run (OLS, cov_type="cluster", use_t, t_test of the contrast vector)
# on design("zero"). Columns: est, se, t, p, lci, uci. See check_conjoint_statsmodels.py in the hand-back.
FIXTURE_AMCE = {
    "a_two": [0.11539082385568136, 0.09027317291915854, 1.278240479693964, 0.20957684076348795, -0.06787346019581655, 0.2986551079071793],
    "a_three": [-0.02199578861018489, 0.09199830536971491, -0.23908906280164724, 0.8124310512178805, -0.20876227772683922, 0.16477070050646944],
    "b_two": [-0.15488725987061105, 0.07681265433971576, -2.016428949136406, 0.05147986176146777, -0.31082523843562115, 0.0010507186943990166],
    "b_three": [-0.09844369557422582, 0.10553404727550016, -0.9328145571564717, 0.35730649034059553, -0.3126892016485652, 0.11580181050011355],
    "_25_units": [0.12553644982723378, 0.0695785239807766, 1.8042413469696112, 0.07980520508475959, -0.01571546334209742, 0.26678836299656494],
}
FIXTURE_MM = {
    "a_one": [0.5138888888888888, 0.06541850012578353, 0.21230827460403334, 0.8330981690015631, 0.38108227312928966, 0.646695504648488],
    "a_two": [0.630769230769231, 0.06237915589336904, 2.096361018298612, 0.04334724920493099, 0.5041328118325383, 0.7574056497059236],
    "a_three": [0.5063291139240507, 0.05209962658794536, 0.12148098438607766, 0.904004865964334, 0.40056124892898043, 0.6120969789191208],
    "b_one": [0.6179775280898879, 0.04765379631246812, 2.4757215000522494, 0.018281822308034976, 0.5212351783847194, 0.7147198777950564],
    "b_two": [0.4777777777777775, 0.059518479418448005, -0.3733667667479859, 0.7111274765534205, 0.3569488408329814, 0.5986067147225737],
    "b_three": [0.5405405405405407, 0.08184502346819866, 0.4953329942692598, 0.6234608201444622, 0.3743863095099152, 0.7066947715711662],
    "_10_units": [0.48113207547169806, 0.047909064120060164, -0.39382786691509775, 0.6960972939832268, 0.38387150456650987, 0.5783926463768863],
    "_25_units": [0.6090909090909091, 0.04667908813765818, 2.337040277419225, 0.025285623411657254, 0.5143273221791527, 0.7038544960026656],
}


# ---- (a) amce with a structural zero ----------------------------------------------------------------------------

def test_amce_contrasts_and_cr1_standard_errors_match_the_references():
    it, out = mk()
    it.dispatch(CMD)
    ref, G = ref_amce(design())
    m = results(it)
    assert m.a.shape == (8, 6)
    rows = {name: m.a[k] for k, name in enumerate(m.rn)}
    # rows are named from the value labels; the baseline rows hold 0 and missing
    assert m.rn == ["a_one", "a_two", "a_three", "b_one", "b_two", "b_three", "_10_units", "_25_units"]
    for base in ("a_one", "b_one", "_10_units"):
        assert rows[base][0] == 0.0 and (rows[base][1:] >= S).all()
    for engine, name in (("a_two", "A2"), ("a_three", "A3"), ("b_two", "B2"), ("b_three", "B3"), ("_25_units", "C")):
        close(rows[engine], ref[name])
    assert f"Number of respondents = {G}" in out.getvalue() and "Number of observations = 216" in out.getvalue()


def test_amce_matches_the_statsmodels_numbers():
    assert FIXTURE_AMCE, "fixture not filled"
    it, _ = mk()
    it.dispatch(CMD)
    m = results(it)
    checked = 0
    for name, row in zip(m.rn, m.a):
        if name in FIXTURE_AMCE:
            close(row, FIXTURE_AMCE[name], 1e-9)
            checked += 1
    assert checked == 5


def test_a_level_seen_with_one_level_of_the_other_attribute_uses_that_one_cell():
    it, _ = mk("one")
    it.dispatch(CMD)
    cols = design("one")
    A, B = np.array(cols["A"]), np.array(cols["B"])
    assert set(B[A == 3]) == {2.0}
    m = results(it)
    est = dict(zip(m.rn, m.a[:, 0]))
    # one cell: the AMCE of a_three is the difference of the two cell means in the shared B level (here B = 2)
    y = np.array(cols["y"])
    # A and B enter only through the A x B cells and C, so compare with the explicit cell fit
    x = [np.ones(len(y)), (np.array(cols["C"]) == 2).astype(float)]
    cells = sorted(set(zip(A.astype(int).tolist(), B.astype(int).tolist())))
    x += [((A == u) & (B == v)).astype(float) for (u, v) in cells[1:]]
    beta = np.linalg.lstsq(np.column_stack(x), y, rcond=None)[0]

    def fitted(u, w):
        return 0.0 if (u, w) == cells[0] else float(beta[2 + cells.index((u, w)) - 1])

    assert est["a_three"] == pytest.approx(fitted(3, 2) - fitted(1, 2), abs=1e-10)


def test_a_level_with_no_feasible_cell_refuses_and_prints_nothing():
    it, out = mk("none")
    with pytest.raises(Unsupported, match="no feasible cell"):
        it.dispatch(CMD)
    assert out.getvalue() == "" and it.e == {}


# ---- (b) mm -----------------------------------------------------------------------------------------------------

def test_mm_matches_one_no_constant_fit_per_attribute():
    it, out = mk()
    it.dispatch(MM)
    ref, G = ref_mm(design())
    m = results(it)
    assert m.a.shape == (8, 6) and not (m.a >= S).any()
    for engine, name in zip(m.rn, ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2"]):
        close(m.a[m.rn.index(engine)], ref[name])
    assert "H0 = 0.5" in out.getvalue().splitlines()
    assert m.re == ["A"] * 3 + ["B"] * 3 + ["C"] * 2


def test_mm_matches_the_statsmodels_numbers():
    assert FIXTURE_MM, "fixture not filled"
    it, _ = mk()
    it.dispatch(MM)
    m = results(it)
    assert m.rn == list(FIXTURE_MM)
    for name, row in zip(m.rn, m.a):
        close(row, FIXTURE_MM[name], 1e-9)


def tie_run(ones, n):
    """mm on a design whose first level has `ones` successes in `n` rows (every row its own respondent)."""
    rows = n + 400
    y = [1.0] * ones + [0.0] * (n - ones) + [float(j % 2) for j in range(400)]
    level = [1.0] * n + [2.0] * 400
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable("id", "double", np.arange(rows, dtype=np.float64) + 1),
                     Variable("y", "double", np.array(y)),
                     Variable("A", "double", np.array(level), label="Attribute A", vlabel="Al"),
                     Variable("B", "double", np.array([1.0 + (j % 2) for j in range(rows)]), label="Attribute B", vlabel="Bl")],
                    value_labels={"Al": {1: "one", 2: "two"}, "Bl": {1: "bee", 2: "bea"}})
    it.dispatch("set linesize 90")
    it.dispatch("conjoint y A B, est(mm) id(id)")
    return it, out


def test_a_tie_prints_rounded_up_not_to_even():
    # 1311/2400 = 0.54625 (the open log's cell: its double is just above the tie and the log shows 0.5463);
    # 1/32 = 0.03125 is an exact binary tie, where round-half-even would print 0.0312. Half-up is the rule of the
    # commands that have an exact-tie witness (tabulate percents); no conjoint log has one.
    for ones, n, text in ((1311, 2400, "0.5463"), (1, 32, "0.0313")):
        it, out = tie_run(ones, n)
        m = results(it)
        assert m.a[0, 0] == ones / n
        lines = [ln for ln in out.getvalue().splitlines() if ln.strip().startswith("one |")]
        assert lines[0].split("|")[1].split()[0] == text


# ---- (c) subgroup and base ---------------------------------------------------------------------------------------

def test_subgroup_blocks_follow_value_order_are_named_from_labels_and_fit_the_subsample():
    it, out = mk()
    it.dispatch(CMD + " subgroup(S)")
    cols = design()
    S_ = np.array(cols["S"])
    for code, label in ((1, "low_income"), (2, "high_income")):
        ref, G = ref_amce(cols, S_ == code)
        m = results(it, f"results_{label}")
        est = dict(zip(m.rn, m.a))
        for engine, name in (("a_two", "A2"), ("a_three", "A3"), ("b_two", "B2"), ("b_three", "B3"), ("_25_units", "C")):
            close(est[engine], ref[name])
        assert f"Number of respondents = {G}" in out.getvalue()
    lines = out.getvalue().splitlines()
    assert [ln for ln in lines if ln.startswith("S = ")] == ["S = low_income", "S = high_income"]
    assert lines.count("-" * 90) == 2 and lines[0] == "-" * 90
    with pytest.raises(Unsupported):  # a subgroup call stores only the per-subgroup matrices, not the plain one
        it.dispatch("matrix x = e(results)")


def test_mm_with_subgroup_reads_an_empty_graph_code_and_amce_does_not():
    it, out = mk()
    it.dispatch(MM + " subgroup(S)")
    before = out.getvalue()
    it.exec_line('display _asis "`e(graph_code)\'"')
    assert out.getvalue() == before + "\n" and it.e["graph_code"] == ""
    it.dispatch(CMD)
    with pytest.raises(Unsupported):
        it.exec_line('display _asis "`e(graph_code)\'"')
    it.dispatch(MM)
    with pytest.raises(Unsupported):
        it.exec_line('display _asis "`e(graph_code)\'"')


def test_base_moves_the_baseline_row_of_an_unconstrained_attribute():
    it, out = mk()
    it.dispatch(CMD + " base(1 1 2)")
    m = results(it)
    est = dict(zip(m.rn, m.a))
    assert est["_25_units"][0] == 0.0 and (est["_25_units"][1:] >= S).all()
    ref, _ = ref_amce(design(), base_c=2)
    close(est["_10_units"], ref["C"])
    other, _ = ref_amce(design())
    assert est["_10_units"][0] == pytest.approx(-other["C"][0], abs=1e-12)
    rows = [ln for ln in out.getvalue().splitlines() if "25 units |" in ln]
    assert rows == ["                 25 units |   0.0000         .         .         .         .         . "]


# ---- (d) refusals -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    "conjoint y A B C, est(amce) id(id) constraint(A#B B#C)",         # a second constraint pair
    "conjoint y A B C, est(amce) id(id) constraint(A#B) constraint(B#C)",
    "conjoint y A B C, est(other) id(id) constraint(A#B)",
    "conjoint y A B C, est(amce) id(id) constraint(A#B) frobnicate(3)",
    "conjoint y A B C, est(amce) id(id) constraint(A#B) level(90)",
    "conjoint y A B C, est(amce) id(id) constraint(B#A)",              # not in attribute order: not witnessed
    "conjoint y A B C, est(amce) id(id)",                              # amce without a constraint: no log
    "conjoint y A B C, est(mm) id(id) constraint(A#B)",                # mm with a constraint: no log
    "conjoint y A B C, est(mm) id(id) base(1 1 1)",                    # mm with a base: no log
    "conjoint y A B C, est(amce) id(id) constraint(A#B) base(2 1 1)",  # base on a constrained attribute
    "conjoint y A B C, est(amce) id(id) constraint(A#B) base(1 1)",    # wrong count
    "conjoint y A B C [aweight=C], est(amce) id(id) constraint(A#B)",
    "conjoint y A B C in 1/100, est(amce) id(id) constraint(A#B)",
    "conjoint y A B C, est(amce) constraint(A#B)",                     # no id()
    "conjoint y A B C, id(id) constraint(A#B)",                        # no est()
    "conjoint y A B C, est(amce) id(id) constraint(A#B) subgroup(A)",  # subgroup inside the model
])
def test_unwitnessed_forms_refuse_and_print_nothing(line):
    it, out = mk()
    with pytest.raises((Unsupported, StataError)):
        it.dispatch(line)
    assert out.getvalue() == "" and it.e == {}


def test_a_linesize_other_than_the_witnessed_one_refuses():
    it, out = mk(linesize=80)
    with pytest.raises(Unsupported, match="linesize"):
        it.dispatch(CMD)
    assert out.getvalue() == ""


def test_missing_values_in_the_estimation_sample_refuse():
    cols = design()
    y = list(cols["y"])
    y[3] = S
    it, out = mk(y=y)
    with pytest.raises(Unsupported, match="missing"):
        it.dispatch(CMD)
    it, out = mk()
    it.dispatch("conjoint y A B C if _n > 6, est(amce) id(id) constraint(A#B)")  # an if-condition is allowed
    assert "Number of observations = 210" in out.getvalue()


def test_missing_subgroup_values_belong_to_no_block():
    cols = design()
    s = list(cols["S"])
    s[0] = S
    it, out = mk(S=s)
    it.dispatch(CMD + " subgroup(S)")
    counts = [int(ln.split("=")[1]) for ln in out.getvalue().splitlines() if ln.startswith("Number of observations")]
    assert sum(counts) == 215


def test_a_non_binary_outcome_a_missing_label_and_a_missing_level_refuse():
    it, _ = mk(y=[float(i % 3) for i in range(216)])
    with pytest.raises(Unsupported, match="0/1"):
        it.dispatch(CMD)
    it, _ = mk()
    it.ds.value_labels["blab"] = {1: "b one", 2: "b two"}
    with pytest.raises(Unsupported, match="value label"):
        it.dispatch(CMD)
    it, _ = mk()
    it.ds.var("A").label = ""
    with pytest.raises(Unsupported, match="variable label"):
        it.dispatch(CMD)


def test_a_subgroup_block_that_lacks_a_level_refuses():
    cols = design()
    s = [2.0 if (a == 3.0 and sv == 1.0) else sv for a, sv in zip(cols["A"], cols["S"])]
    it, _ = mk(S=s)
    with pytest.raises(Unsupported, match="lacks a level"):
        it.dispatch(CMD + " subgroup(S)")


# ---- (e) the e() matrices ---------------------------------------------------------------------------------------

def test_matrix_copy_is_silent_keeps_names_equations_and_missing_cells():
    it, out = mk()
    it.dispatch(CMD)
    printed = out.getvalue()
    it.dispatch("matrix x = e(results)")
    assert out.getvalue() == printed          # the copy prints nothing
    x = it.matrices["x"]
    assert x.a.shape == (8, 6) and x.rn[:3] == ["a_one", "a_two", "a_three"] and x.re[3:6] == ["B"] * 3
    assert x.a[0, 0] == 0.0 and (x.a[0, 1:] >= S).all()
    x.a[1, 0] = 99.0                          # a copy: the stored result does not change
    again = results(it)
    assert again.a[1, 0] != 99.0
    it.dispatch("matrix y = x")
    assert it.matrices["y"].re == x.re
    assert it.matrices["x"].a[0, 5] >= S
    with pytest.raises(Unsupported):
        it.dispatch("matrix z = x'")
    with pytest.raises(Unsupported):
        it.dispatch("matrix z = x, x")
    with pytest.raises(Unsupported):
        it.dispatch("matrix rownames x = a b c d e f g h")


@pytest.mark.parametrize("read", ["display e(N)", "display e(cmd)", "scalar s = e(N_clust)",
                                  "matrix m = e(b)", "matrix m = e(V)", "display `e(results)'", "display e(sample)",
                                  "matrix m = e(results_other)", "display _b[_cons]"])
def test_every_other_e_read_refuses(read):
    it, _ = mk()
    it.dispatch(CMD)
    with pytest.raises((Unsupported, StataError)):
        it.dispatch(read)


def test_eststo_after_conjoint_refuses():
    it, _ = mk()
    it.dispatch(CMD)
    with pytest.raises((Unsupported, StataError)):
        it.dispatch("eststo m1")
        it.dispatch("esttab m1")


def test_quietly_stores_without_printing():
    it, out = mk()
    it.dispatch("quietly " + CMD)
    assert out.getvalue() == ""
    assert results(it).a.shape == (8, 6)


# ---- (f) the printed layout ---------------------------------------------------------------------------------------

def test_printed_layout_amce_with_constraint():
    it, out = mk()
    it.dispatch(CMD)
    lines = out.getvalue().split("\n")
    assert lines[0] == "" and lines[1] == "Estimated average marginal component effects (AMCEs) "
    assert lines[2] == "Number of observations = 216" and lines[3].startswith("Number of respondents = ")
    assert lines[4] == "" and lines[5] == "-" * 86
    assert lines[6] == "        Variable / Levels |     Est.        SE         t     P>|t|       LCI       UCI "
    assert lines[7] == "-" * 26 + "+" + "-" * 59
    assert lines[8] == "Attribute A" + " " * 15 + "|" + " " * 59
    assert lines[9] == "                    a one |   0.0000         .         .         .         .         . "
    assert lines[-3] == "-" * 86 and lines[-2] == "Note: constraints between A#B" and lines[-1] == ""
    assert {len(ln) for ln in lines[5:-2]} <= {86, 87}
    assert "H0" not in out.getvalue()


def test_printed_layout_mm_has_h0_and_no_note_or_baseline():
    it, out = mk()
    it.dispatch(MM)
    text = out.getvalue()
    lines = text.split("\n")
    assert lines[1] == "Estimated marginal means (MMs) " and lines[4] == "H0 = 0.5" and lines[5] == ""
    assert "Note:" not in text and " .  " not in text
    assert all(len(ln) in (0, 86, 87) or ln.startswith(("Estimated", "Number", "H0")) for ln in lines)


def test_display_asis_prints_the_quoted_string_and_refuses_an_expression():
    it, out = mk()
    it.dispatch('display _asis "  kept as typed"')
    assert out.getvalue() == "  kept as typed\n"
    with pytest.raises(Unsupported):
        it.dispatch("display _asis 1+1")


# ---- follow-up commands (lead review): every read the log does not show refuses; none prints or crashes ----------
FOLLOW_UPS = [["display e(N)"], ["matrix b = e(b)"], ["display _b[_cons]"], ["display _se[_cons]"], ["predict p"],
              ["lincom 2.A"], ["test 2.A"], ["estimates store m1", "esttab m1, se"], ["eststo m1", "coefplot m1, keep(*)"]]


@pytest.mark.parametrize("seq", FOLLOW_UPS, ids=[" | ".join(s) for s in FOLLOW_UPS])
def test_follow_up_reads_refuse_after_conjoint(seq):
    it, out = mk()
    it.dispatch("conjoint y A B C, est(amce) id(id) constraint(A#B)")
    printed = len(out.getvalue())
    with pytest.raises(Unsupported):
        for line in seq:
            it.dispatch(line)
    assert out.getvalue()[printed:] == ""
