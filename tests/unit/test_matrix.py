"""matrix core: build, fill by element, copy from r()/e(), names, joins, drop, element reads.

The independent check is exact: matrix building moves doubles without arithmetic, so every expected value below is
written out by hand (never computed with the code under test), and the e(b)/e(V) copies are compared bit for bit
against the arrays the estimator stored."""
import io
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.commands.matrix import Matrix  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def mk(n=30):
    rng = np.random.default_rng(11)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 1.0 + 2.0 * x - z + rng.normal(size=n)
    d = (rng.random(n) < 1 / (1 + np.exp(-(0.5 * x - 0.4 * z)))).astype(float)
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable("x", "double", x), Variable("z", "double", z),
                     Variable("y", "double", y), Variable("d", "double", d)])
    return it, out


def run(it, tmp_path, text):
    p = tmp_path / "t.do"
    p.write_text(text)
    it.run_file(str(p), echo=False)


def mat(it, name):
    return it.matrices[name].a


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


# --- build ------------------------------------------------------------------------------------------------------------

def test_j_fills_every_cell(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = J(2, 3, 7.5)\nmat B = J(1,1,-1)\nmatrix C = J(2,2,.)\n")
    assert mat(it, "A").tolist() == [[7.5] * 3, [7.5] * 3]
    assert mat(it, "B").tolist() == [[-1.0]]
    assert (mat(it, "C") == M.SYSMISS).all() and mat(it, "C").shape == (2, 2)
    assert mat(it, "A").dtype == np.float64


def test_j_arguments_are_expressions_with_scalars_and_macros(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "scalar rr = 2\nlocal c 3\nmatrix A = J(rr + 1, `c' - 1, rr * 1.5)\n")
    assert mat(it, "A").tolist() == [[3.0, 3.0]] * 3


def test_literal_rows_and_columns(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = (1, 2 \\ 3, 4)\nmat B = (5, 6, 7)\nmatrix C = (8 \\ 9)\nmatrix D = (1.5)\n")
    assert mat(it, "A").tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert mat(it, "B").tolist() == [[5.0, 6.0, 7.0]]
    assert mat(it, "C").tolist() == [[8.0], [9.0]]
    assert mat(it, "D").tolist() == [[1.5]]


def test_literal_elements_are_scalar_expressions_and_missing(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "scalar s = 4\nmatrix A = (s, s/2 \\ -s, .)\nmatrix B = (.a, 1)\n")
    assert mat(it, "A")[0].tolist() == [4.0, 2.0]
    assert mat(it, "A")[1, 0] == -4.0 and mat(it, "A")[1, 1] == M.SYSMISS
    assert mat(it, "B")[0, 0] == M.EXT["a"]


def test_transpose_copy_and_define_abbreviations(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix define A = (1, 2, 3 \\ 4, 5, 6)\nmatri B = A'\nmat C = A\nmatrix A[1,1] = 99\n")
    assert mat(it, "B").tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert mat(it, "C").tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]   # the copy does not follow A
    assert mat(it, "A")[0, 0] == 99.0
    assert not np.shares_memory(mat(it, "A"), mat(it, "C"))


def test_joins_with_matrices_and_scalars(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = (1, 2 \\ 3, 4)\nmatrix B = (5 \\ 6)\nmatrix C = A, B\nmatrix D = A \\ (7, 8)\n"
                      "matrix E = (A, B \\ 9, 10, 11)\nmatrix F = (A', B)\nmatrix G = (C, (0 \\ 0)) \\ (1, 1, 1, 1)\n")
    assert mat(it, "C").tolist() == [[1.0, 2.0, 5.0], [3.0, 4.0, 6.0]]
    assert mat(it, "D").tolist() == [[1.0, 2.0], [3.0, 4.0], [7.0, 8.0]]
    assert mat(it, "E").tolist() == [[1.0, 2.0, 5.0], [3.0, 4.0, 6.0], [9.0, 10.0, 11.0]]
    assert mat(it, "F").tolist() == [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
    assert mat(it, "G").tolist() == [[1.0, 2.0, 5.0, 0.0], [3.0, 4.0, 6.0, 0.0], [1.0, 1.0, 1.0, 1.0]]


def test_join_dimension_mismatch_is_conformability_error(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = (1, 2 \\ 3, 4)\nmatrix B = (5, 6, 7)\n")
    for line in ("matrix C = A, B", "matrix C = A \\ (1, 2, 3)"):
        with pytest.raises(StataError) as e:
            it.exec_line(line)
        assert e.value.rc == 503
    assert "C" not in it.matrices


def test_svmat_appends_independent_double_columns_in_order(tmp_path):
    it, out = mk(3)
    original = tuple(it.ds.vars)
    it.ds.sortedby = ["x"]
    run(it, tmp_path, "matrix A = (1.0000000000000002, -.25 \\ .a, .5)\n"
        "matrix colnames A = right left\nsvmat double A, name(copy)\n"
        "matrix A[1,1] = 99\nreplace copy2 = 7 in 2\n")
    assert tuple(it.ds.vars[:4]) == original
    assert it.ds.sortedby == ["x"] and it.ds.row_epoch == 0
    assert it.ds.changed
    assert "missing values generated" not in out.getvalue()
    first, second = it.ds.vars[4:]
    assert (first.name, second.name, first.type, second.type) == ("copy1", "copy2", "double", "double")
    assert first.data.tolist() == [1.0000000000000002, M.EXT["a"], M.SYSMISS]
    assert second.data.tolist() == [-.25, 7, M.SYSMISS]
    assert mat(it, "A")[1, 1] == .5


@pytest.mark.parametrize("statement", [
    "svmat A, name(new)", "svmat float A, name(new)", "svmat double A, names(new)",
    "svmat double A, name(col)", "svmat double A, name(eqcol)", "svmat double A, name(matcol)",
    "svmat double A, name(\"new\")", "svmat double A", "svmat double A if x, name(new)",
    "svmat double A, name(new) other", "svmat double A, name(" + "a" * 31 + ")",
    "svmat double TooTall, name(new)",
])
def test_svmat_refusal_keeps_dataset_unchanged(statement):
    it, _ = mk(2)
    it.exec_line("matrix A = J(2, 10, 1)")
    it.exec_line("matrix TooTall = J(3, 1, 1)")
    original = tuple(it.ds.vars)
    with pytest.raises(Unsupported):
        it.exec_line(statement)
    assert tuple(it.ds.vars) == original and it.ds.N == 2 and not it.ds.changed


@pytest.mark.parametrize("unbuilt", [False, True])
def test_svmat_checks_later_collision_before_adding_first_column(unbuilt):
    it, _ = mk(2)
    it.exec_line("matrix A = (1, 2 \\ 3, 4)")
    if unbuilt:
        it.ds.unbuilt["new2"] = "another command"
    else:
        it.exec_line("generate double new2 = 9")
    original = tuple(it.ds.vars)
    it.ds.changed = False
    with pytest.raises(Unsupported if unbuilt else StataError) as error:
        it.exec_line("svmat double A, name(new)")
    if not unbuilt:
        assert error.value.rc == 110 and it.ds.var("new2").data.tolist() == [9, 9]
    assert tuple(it.ds.vars) == original and not it.ds.changed


def test_svmat_refuses_unsettled_observation_order():
    it, _ = mk(2)
    it.exec_line("matrix A = (1 \\ 2)")
    it.ds.order_unsettled = "sort ties"
    with pytest.raises(Unsupported, match="sort ties"):
        it.exec_line("svmat double A, name(new)")
    assert not it.ds.has("new1") and not it.ds.changed


@pytest.mark.parametrize("shape", [(0, 1), (1, 0)])
def test_svmat_refuses_an_empty_matrix(shape):
    it, _ = mk(2)
    it.matrices["A"] = Matrix(np.empty(shape))
    with pytest.raises(Unsupported, match="matrix shape"):
        it.exec_line("svmat double A, name(new)")
    assert not it.ds.has("new1") and not it.ds.changed


# --- fill by element ---------------------------------------------------------------------------------------------------

def test_element_fill_expressions_scalars_macros(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix R = J(3, 2, .)\nscalar base = 10\nlocal k 2\nlocal v 4\n"
                      "matrix R[1, 1] = 0 // a comment after the value\n"
                      "matrix R[`k', 1] = base * 3\nmat R[3, `k'] = `v' / 8 + base\n"
                      "matrix R[1, 2] = R[2, 1] - 1\n")
    a = mat(it, "R")
    assert a[0, 0] == 0.0 and a[1, 0] == 30.0 and a[2, 1] == 10.5 and a[0, 1] == 29.0
    assert a[1, 1] == M.SYSMISS and a[2, 0] == M.SYSMISS and a[0, 0] == 0.0


def test_element_fill_loop_as_in_the_open_logs(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix results = J(3, 3, .)\nforvalues i = 1/3 {\n  local val = `i' * 0.5\n"
                      "  matrix results[`i', 1] = `val'\n}\n")
    assert mat(it, "results")[:, 0].tolist() == [0.5, 1.0, 1.5]
    assert (mat(it, "results")[:, 1:] == M.SYSMISS).all()


def test_element_fill_value_from_dataset_scalar_and_missing(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = J(1, 2, 0)\nquietly summarize x\nmatrix A[1, 1] = r(mean)\nmatrix A[1, 2] = .\n")
    assert mat(it, "A")[0, 0] == float(np.mean(it.ds.find("x").data))
    assert mat(it, "A")[0, 1] == M.SYSMISS


@pytest.mark.parametrize("line", ["matrix A[3, 1] = 1", "matrix A[1, 3] = 1", "matrix A[0, 1] = 1",
                                  "matrix A[., 1] = 1", "matrix A[-1, 1] = 1"])
def test_element_fill_out_of_range_is_subscript_error(tmp_path, line):
    it, _ = mk()
    run(it, tmp_path, "matrix A = J(2, 2, 0)\n")
    with pytest.raises(StataError) as e:
        it.exec_line(line)
    assert e.value.rc == 3301
    assert mat(it, "A").tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_element_fill_of_missing_matrix_and_string_value(tmp_path):
    it, _ = mk()
    with pytest.raises(StataError) as e:
        it.exec_line("matrix Nope[1, 1] = 1")
    assert e.value.rc == 111
    run(it, tmp_path, "matrix A = J(1, 1, 0)\n")
    with pytest.raises(StataError) as e:
        it.exec_line('matrix A[1, 1] = "a"')
    assert e.value.rc == 109


# --- copy from r() and e() ---------------------------------------------------------------------------------------------

def test_eb_and_ev_copies_equal_stored_results_bit_for_bit(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "quietly regress y x z\nmatrix b = e(b)\nmatrix V = e(V)\nmatrix bt = e(b)'\n")
    b, V = it.e["_b"], it.e["V"]
    assert mat(it, "b").shape == (1, 3) and mat(it, "V").shape == (3, 3) and mat(it, "bt").shape == (3, 1)
    assert (bits(mat(it, "b")[0]) == bits(b)).all()
    assert (bits(mat(it, "V")) == bits(V)).all()
    assert (bits(mat(it, "bt")[:, 0]) == bits(b)).all()
    assert it.matrices["b"].cn == ["x", "z", "_cons"]
    assert it.matrices["V"].rn == it.matrices["V"].cn == ["x", "z", "_cons"]
    # element reads of the copy are the stored bits too
    run(it, tmp_path, "scalar b2 = b[1, 2]\nscalar v13 = V[1, 3]\n")
    assert bits(np.array([it.scalars["b2"]]))[0] == bits(b[1:2])[0]
    assert bits(np.array([it.scalars["v13"]]))[0] == bits(V[0:1, 2])[0]


def test_copy_survives_a_later_estimation_and_is_independent(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "quietly regress y x\nmatrix b1 = e(b)\nquietly regress y x z\nmatrix b2 = e(b)\n")
    assert mat(it, "b1").shape == (1, 2) and mat(it, "b2").shape == (1, 3)
    run(it, tmp_path, "matrix b2[1, 1] = 777.5\n")
    assert it.e["_b"][0] != 777.5


def test_eb_and_ev_after_logit(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "quietly logit d x z\nmatrix b = e(b)\nmatrix V = e(V)\n")
    assert (bits(mat(it, "b")[0]) == bits(it.e["_b"])).all()
    assert (bits(mat(it, "V")) == bits(it.e["V"])).all()
    assert mat(it, "b").shape == (1, 3)


def test_estpost_matrices_and_seeded_r_matrix(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "quietly estpost tabstat x z, statistics(N mean sd min max) columns(stat)\n"
                      "matrix m = e(mean)\nmatrix n = e(count)\n")
    x = it.ds.find("x").data
    assert mat(it, "m").shape == (1, 2) and mat(it, "m")[0, 0] == it.e["mean"][0, 0]
    assert mat(it, "n").tolist() == [[30.0, 30.0]]
    assert it.matrices["m"].cn == ["x", "z"]
    it.r["StatTotal"] = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    run(it, tmp_path, "matrix aux = r(StatTotal)\nmatrix results = aux'\nmatrix colnames results = a b\n")
    assert mat(it, "results").tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    it.r["StatTotal"][0, 0] = -1.0
    assert mat(it, "aux")[0, 0] == 1.0
    assert x.size == 30


def test_copy_without_a_matrix_there(tmp_path):
    it, _ = mk()
    with pytest.raises(StataError) as e:
        it.exec_line("matrix b = e(b)")
    assert e.value.rc == 301
    with pytest.raises(StataError) as e:
        it.exec_line("matrix s = r(StatTotal)")
    assert e.value.rc == 111
    it.exec_line("quietly regress y x")
    with pytest.raises(StataError) as e:
        it.exec_line("matrix s = e(nothing)")
    assert e.value.rc == 111
    with pytest.raises(StataError) as e:
        it.exec_line("matrix s = Nope")
    assert e.value.rc in (111,) or isinstance(e.value, Unsupported)
    with pytest.raises(Unsupported):
        it.exec_line("matrix s = e(sample)")


# --- row and column names ----------------------------------------------------------------------------------------------

def test_names_set_carried_and_swapped_by_transpose(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "global names alpha beta gamma\nmatrix A = (1, 2, 3 \\ 4, 5, 6)\n"
                      "matrix rownames A = first second\nmatrix colnames A = $names\nmatrix B = A'\n"
                      "matrix C = A, A\nmatrix D = A \\ A\nmatrix E = A, (7 \\ 8)\nmatrix F = A'\n")
    assert it.matrices["A"].rn == ["first", "second"] and it.matrices["A"].cn == ["alpha", "beta", "gamma"]
    assert it.matrices["B"].rn == ["alpha", "beta", "gamma"] and it.matrices["B"].cn == ["first", "second"]
    assert it.matrices["C"].cn == ["alpha", "beta", "gamma"] * 2 and it.matrices["C"].rn == ["first", "second"]
    assert it.matrices["D"].rn == ["first", "second"] * 2 and it.matrices["D"].cn == ["alpha", "beta", "gamma"]
    assert it.matrices["E"].cn == ["alpha", "beta", "gamma", "c1"]   # an unnamed piece adds its own c1, c2, ...
    assert it.matrices["E"].rn == ["first", "second"]
    assert it.matrices["F"].names(0) == ["alpha", "beta", "gamma"]
    it.exec_line("matrix U = (1, 2 \\ 3, 4)")
    assert it.matrices["U"].names(0) == ["r1", "r2"] and it.matrices["U"].names(1) == ["c1", "c2"]


@pytest.mark.parametrize("line", ["matrix rownames A = only", "matrix colnames A = a b c",
                                  "matrix rownames A = a:b c", "matrix colnames A = a b-c",
                                  "matrix rownames A = a 1b"])
def test_names_other_than_simple_names_of_the_right_count_are_unsupported(tmp_path, line):
    it, _ = mk()
    run(it, tmp_path, "matrix A = (1, 2 \\ 3, 4)\n")
    with pytest.raises(Unsupported):
        it.exec_line(line)
    assert it.matrices["A"].rn is None and it.matrices["A"].cn is None


def test_names_of_missing_matrix(tmp_path):
    it, _ = mk()
    with pytest.raises(StataError) as e:
        it.exec_line("matrix rownames Nope = a")
    assert e.value.rc == 111


# --- drop and clear ----------------------------------------------------------------------------------------------------

def test_drop_one_several_all_and_capture(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = J(1,1,0)\nmatrix B = J(1,1,0)\nmatrix C = J(1,1,0)\nmatrix D = J(1,1,0)\n"
                      "matrix drop A\ncapture matrix drop B Nope\ncap matrix drop B\nmatrix drop C\n")
    assert sorted(it.matrices) == ["D"]
    run(it, tmp_path, "capture matrix drop A\nscalar rcode = _rc\nmatrix drop _all\n")
    assert it.scalars["rcode"] == 111 and it.matrices == {}


def test_capture_drop_with_nothing_to_drop_does_not_stop(tmp_path):
    it, out = mk()
    run(it, tmp_path, "cap matrix drop first second\nscalar code = _rc\ndisplay \"went on\"\n")
    assert it.scalars["code"] == 111 and "went on" in out.getvalue()


def test_drop_with_a_missing_name_drops_nothing(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = J(1,1,0)\n")
    with pytest.raises(StataError) as e:
        it.exec_line("matrix drop A Nope")
    assert e.value.rc == 111 and "A" in it.matrices


def test_clear_all_empties_the_table_and_plain_clear_does_not(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = J(1,1,3)\nclear\n")
    assert mat(it, "A").tolist() == [[3.0]]
    run(it, tmp_path, "clear all\n")
    assert it.matrices == {}


def test_matrices_and_scalars_are_separate_tables(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "scalar A = 5\nmatrix A = J(1, 1, 9)\nscalar s = A\ndisplay A\nscalar t = A[1,1]\n")
    assert it.scalars["A"] == 5.0 and it.scalars["s"] == 5.0 and it.scalars["t"] == 9.0
    assert mat(it, "A").tolist() == [[9.0]]


# --- element reads in expressions -------------------------------------------------------------------------------------

def test_element_reads_in_display_scalar_generate_and_conditions(tmp_path):
    it, out = mk()
    run(it, tmp_path, "matrix A = (1.5, 2 \\ 3, 4.25)\nscalar a21 = A[2, 1]\nlocal i 2\nlocal j 2\n"
                      "display A[`i', `j'] + el(A, 1, 1)\ndisplay rowsof(A) colsof(A) rowsof(A) * colsof(A)\n"
                      "generate double g = A[1, 2] * x\nreplace g = el(A, 2, 2) if x > 0\n"
                      "local back = A[2, 1] + 1\ndisplay \"`=A[2,2]'|`back'|`=colsof(A)'\"\n"
                      "if A[1,2] == 2 {\n  display \"yes\"\n}\n")
    assert it.scalars["a21"] == 3.0
    assert "5.75" in out.getvalue().split()
    assert "224" in out.getvalue().split()   # rowsof, colsof, their product: display joins them without spaces
    x = it.ds.find("x").data
    g = it.ds.find("g").data
    assert np.array_equal(g, np.where(x > 0, 4.25, 2.0 * x))
    assert "4.25|4|2" in out.getvalue() and "yes" in out.getvalue()


def test_el_rowsof_colsof_accept_r_and_e_matrices(tmp_path):
    it, out = mk()
    run(it, tmp_path, "quietly regress y x z\nscalar k = colsof(e(b))\nscalar kv = rowsof(e(V))\n"
                      "scalar b3 = el(e(b), 1, 3)\nscalar vv = el(e(V), 2, 2)\n")
    assert it.scalars["k"] == 3.0 and it.scalars["kv"] == 3.0
    assert it.scalars["b3"] == it.e["_b"][2] and it.scalars["vv"] == it.e["V"][1, 1]


def test_missing_values_follow_the_engine_rules(tmp_path):
    it, out = mk()
    run(it, tmp_path, "matrix A = J(2, 2, .)\nmatrix A[1, 2] = .a\nmatrix A[2, 1] = 7\nmatrix B = A\n"
                      "scalar m11 = A[1, 1]\nscalar m12 = A[1, 2]\nscalar flag = missing(A[1, 1]) + missing(A[2, 1])\n"
                      "generate double h = A[2, 1] + A[1, 1]\ngenerate double k = A[2, 1] * 2\n")
    assert it.scalars["m11"] == M.SYSMISS and it.scalars["m12"] == M.EXT["a"] and it.scalars["flag"] == 1.0
    assert mat(it, "B")[0, 1] == M.EXT["a"]
    assert (it.ds.find("h").data == M.SYSMISS).all() and (it.ds.find("k").data == 14.0).all()


@pytest.mark.parametrize("expr", ["A[3, 1]", "A[1, 3]", "A[0, 1]", "A[., 1]", "el(A, 3, 1)", "el(A, 1, 0)"])
def test_element_read_out_of_range_is_subscript_error(tmp_path, expr):
    it, _ = mk()
    run(it, tmp_path, "matrix A = J(2, 2, 1)\n")
    with pytest.raises(StataError) as e:
        it.exec_line(f"scalar s = {expr}")
    assert e.value.rc == 3301


def test_element_read_of_missing_matrix_and_non_integer_index(tmp_path):
    it, _ = mk()
    for expr in ("Nope[1, 1]", "el(Nope, 1, 1)", "rowsof(Nope)", "colsof(Nope)"):
        with pytest.raises(StataError) as e:
            it.exec_line(f"scalar s = {expr}")
        assert e.value.rc == 111
    run(it, tmp_path, "matrix A = J(2, 2, 1)\n")
    with pytest.raises(Unsupported):
        it.exec_line("scalar s = A[1.5, 1]")
    with pytest.raises(Unsupported):
        it.exec_line("scalar s = A[1]")
    with pytest.raises(Unsupported):
        it.exec_line("generate q = A[_n, 1]")


def test_a_variable_subscript_still_means_the_variable(tmp_path):
    it, out = mk()
    run(it, tmp_path, "matrix x = J(2, 2, 100)\nscalar s = x[2]\ngenerate double w = x[1, 1] + z[1]\n")
    assert it.scalars["s"] == it.ds.find("x").data[1]
    assert it.ds.find("w").data[0] == 100.0 + it.ds.find("z").data[0]


# --- refusals --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    "matrix list A", "mat list A", "matrix dir", "matrix input A = (1, 2)", "matrix accum A = x z",
    "matrix glsaccum A = x z", "matrix svd U w V = A", "matrix symeigen X v = A", "matrix roweq A = e",
    "matrix coleq A = e", "matrix A = A * B", "matrix A = A + B", "matrix A = B - A", "matrix C = inv(A)",
    "matrix C = syminv(A)", "matrix C = invsym(A)", "matrix C = A * 2", "matrix C = 2 * A", "matrix C = A'*A",
    "matrix C = (A * B, A)", "matrix C = (A + B \\ A)", "matrix C = det(A)", "matrix C = diag(A)",
    "matrix C = I(2)", "matrix C = A / 2", "matrix C = 5", "matrix C = x", "matrix C = J(0, 1, 0)",
    "matrix C = J(1.5, 1, 0)", "matrix C = J(2, 1)", "matrix C = J(., 1, 0)", "matrix score z = A",
    "mkmat x z, matrix(C)", "svmat A", "mata: 1", "matlist A", "matrix C[1, 2, 3] = 1", "matrix C[1] = 1",
])
def test_everything_else_refuses(tmp_path, line):
    it, _ = mk()
    run(it, tmp_path, "matrix A = (1, 2 \\ 3, 4)\nmatrix B = (5, 6 \\ 7, 8)\nmatrix C = (1, 1)\n")
    before = {k: v.a.copy() for k, v in it.matrices.items()}
    with pytest.raises(Unsupported):
        it.exec_line(line)
    assert sorted(it.matrices) == sorted(before)
    for k, a in before.items():
        assert np.array_equal(it.matrices[k].a, a)


def test_a_name_that_starts_with_drop_is_a_name(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix drop_x = J(1, 1, 4)\nmatrix dropped = drop_x\n")
    assert mat(it, "drop_x").tolist() == [[4.0]] and mat(it, "dropped").tolist() == [[4.0]]
    with pytest.raises(StataError) as e:
        it.exec_line("matrix drop")
    assert e.value.rc == 198


def test_invalid_name_and_bare_command(tmp_path):
    it, _ = mk()
    with pytest.raises(StataError):
        it.exec_line("matrix")
    with pytest.raises(StataError):
        it.exec_line("matrix " + "a" * 33 + " = J(1,1,0)")
    assert it.matrices == {}


def test_a_matrix_failing_to_build_leaves_an_existing_one_alone(tmp_path):
    it, _ = mk()
    run(it, tmp_path, "matrix A = (1, 2)\n")
    with pytest.raises(StataError):
        it.exec_line("matrix A = (A \\ (1, 2, 3))")
    assert mat(it, "A").tolist() == [[1.0, 2.0]]


def test_the_command_prints_nothing(tmp_path):
    it, out = mk()
    run(it, tmp_path, "matrix A = J(2, 2, 1)\nmatrix A[1, 1] = 2\nmatrix rownames A = a b\nmatrix B = A'\n"
                      "matrix drop B\n")
    assert out.getvalue() == ""
