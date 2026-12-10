"""`xi: reg` / `xi: regress` / `xi: areg` (witness 4YXPHO, rules in docs/estimators/xi.md).

The prefix must print xi's one-line map for each `i.` term and then exactly what the estimator prints on the indicator
columns written out by hand. The map lines and the indicator values are computed here from the fixture, not read from the
engine. A wrong reference must not pass; every form the witness does not show refuses. All data below are invented.
(tests/unit/test_xi_prefix.py keeps the 8K9BBR `xi: logit` form, unchanged.)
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
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

N = 240
PLACES = np.array(["Ab", "Cd", "Ef", "Gh"], dtype=object)
YEARS = ["Ab_.", "Ab_2001", "Cd_2001", "Cd_2002", "Ef_2002"]


def fixture(tmp_path, extra=None, strings=None, chars=None):
    rng = np.random.default_rng(11)
    i = np.arange(N)
    wave = np.array([2.0, 3.0, 5.0, 9.0, 12.0])[i % 5]
    wave[[0, 17]] = np.nan                                   # missing rows
    cols = {
        "y": rng.normal(size=N), "x": rng.normal(size=N), "t": (i % 3 == 0).astype(float),
        "g": (i % 12 + 1).astype(float),
        "wave": wave,                                        # gapped numeric levels 2, 3, 5, 9, 12
        "periodnumber1": (i % 4 + 1).astype(float),          # 13 characters, levels 1 to 4
        "periodnumber12": (2001 + i % 4).astype(float),      # 14 characters, 4-digit levels
    }
    cols["y"] = cols["y"] + 0.4 * cols["x"] + 0.3 * (cols["wave"] == 5) - 0.5 * (cols["periodnumber1"] == 3)
    vs = [Variable(k, "double", np.asarray(v, dtype=float)) for k, v in cols.items()]
    place = PLACES[i % 4].copy()
    place[[3, 40]] = ""                                       # empty text: no indicator value
    vs.append(Variable("place", "str2", place))               # 5 characters
    vs.append(Variable("placeyearlabel", "str7", np.array([YEARS[k % 5] for k in i], dtype=object)))   # 14 characters
    vs.append(Variable("placeyearx", "str7", np.array([YEARS[k % 5] for k in i], dtype=object)))       # 10 characters
    for k, v in (extra or {}).items():
        vs.append(Variable(k, "double", np.asarray(v, dtype=float)))
    for k, v in (strings or {}).items():
        vs.append(Variable(k, "str8", np.asarray(v, dtype=object)))
    write_dta(Dataset(vs, chars=chars), str(tmp_path / "d.dta"))


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.set_width(116)     # the width of the witness log (--linesize 117): the long indicator names need it
    it.run_file(str(p))
    return it, out.getvalue()


def after_echo(out, word):
    lines = out.splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith(". ") and word in x)
    body = lines[start + 1:]
    while body and body[0].startswith("> "):
        body = body[1:]
    return body


def map_line(shown, span, note):
    return f"{'i.' + shown:<18}{span:<20}{note}"


def written(it, name):
    data = np.asarray(it.ds.var(name).data, dtype=float)
    return np.where(data >= 1e300, np.nan, data)             # the engine stores a missing value as a huge number


# ---------------------------------------------------------------------------------------------------------------
# numeric terms
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("est", ["reg", "regress"])
@pytest.mark.parametrize("opts", ["", ", robust"])
def test_a_gapped_numeric_term_with_missing_rows_prints_its_map_then_the_explicit_fit(tmp_path, est, opts):
    fixture(tmp_path)
    it, got = run(f"use d, clear\nxi: {est} y x i.wave t{opts}\n", tmp_path)
    gens = "".join(f"gen byte _Iwave_{k} = (wave=={k}) if wave<.\n" for k in (3, 5, 9, 12))
    _, ref = run("use d, clear\n" + gens + f"{est} y x _Iwave_3 _Iwave_5 _Iwave_9 _Iwave_12 t{opts}\n", tmp_path)
    body = after_echo(got, "xi: ")
    assert body[0] == map_line("wave", "_Iwave_2-12", "(naturally coded; _Iwave_2 omitted)")
    assert body[1:] == after_echo(ref, f"{est} y")
    wave = written(it, "wave")
    for k in (3, 5, 9, 12):
        want = np.where(np.isnan(wave), np.nan, (wave == k).astype(float))
        got_col = written(it, f"_Iwave_{k}")
        assert np.array_equal(np.isnan(got_col), np.isnan(want)) and np.array_equal(got_col[~np.isnan(want)], want[~np.isnan(want)])
        assert it.ds.var(f"_Iwave_{k}").type == "byte"
    assert not it.ds.has("_Iwave_2")
    assert int(np.isnan(written(it, "_Iwave_3")).sum()) == 2


def test_a_wrong_reference_does_not_match(tmp_path):
    # control: the comparison must be able to fail; leaving level 12 out instead of 2 moves the constant and the dummy rows
    fixture(tmp_path)
    _, got = run("use d, clear\nxi: reg y x i.wave\n", tmp_path)
    gens = "".join(f"gen byte _Iwave_{k} = (wave=={k}) if wave<.\n" for k in (2, 3, 5, 9))
    _, wrong = run("use d, clear\n" + gens + "reg y x _Iwave_2 _Iwave_3 _Iwave_5 _Iwave_9\n", tmp_path)
    a, b = after_echo(got, "xi: ")[1:], after_echo(wrong, "reg y")
    assert a != b
    assert [r for r in a if r.strip().startswith("_cons |")] != [r for r in b if r.strip().startswith("_cons |")]
    same = [r for r in a if r.strip().startswith("x |")]
    assert same and all(r in b for r in same)             # a regressor outside the factor does not depend on the reference


@pytest.mark.parametrize("name, shown, span", [
    ("periodnumber1", "periodnumber1", "_Iperiodnum_1-4"),        # 13 characters: printed whole; the stub keeps 9
    ("periodnumber12", "periodnumbe~2", "_Iperiodnum_2001-2004"),  # the long name: shortened to its first characters, ~, its last
])
def test_long_names_keep_nine_characters_in_the_stub_and_shorten_in_the_map(tmp_path, name, shown, span):
    fixture(tmp_path)
    it, got = run(f"use d, clear\nxi: reg y x i.{name}\n", tmp_path)
    stub = "_Iperiodnum_"
    lo = span.split("_")[-1].split("-")[0]
    body = after_echo(got, "xi: ")
    assert body[0] == f"{'i.' + shown:<18}{span:<20}(naturally coded; {stub}{lo} omitted)"
    levels = sorted(set(written(it, name)))
    assert [v.name for v in it.ds.vars if v.name.startswith("_I")] == [f"{stub}{int(k)}" for k in levels[1:]]


def test_an_unambiguous_abbreviation_resolves_and_the_map_names_the_variable(tmp_path):
    fixture(tmp_path, extra={"yearcodes7": np.tile([1.0, 2.0, 3.0], N // 3)})
    it, got = run("use d, clear\nxi: reg y x i.yearco\n", tmp_path)
    assert after_echo(got, "xi: ")[0] == map_line("yearcodes7", "_Iyearcodes_1-3", "(naturally coded; _Iyearcodes_1 omitted)")
    assert it.ds.has("_Iyearcodes_2") and it.ds.has("_Iyearcodes_3")


def test_two_terms_print_in_the_order_typed_and_take_the_terms_place(tmp_path):
    fixture(tmp_path)
    stems = {"wave": "_Iwave_", "periodnumber1": "_Iperiodnum_"}
    for first, second in (("wave", "periodnumber1"), ("periodnumber1", "wave")):
        it, got = run(f"use d, clear\nxi: reg y i.{first} x i.{second}\n", tmp_path)
        body = after_echo(got, "xi: ")
        assert body[0].startswith(f"i.{first}") and body[1].startswith(f"i.{second}")
        names = [r.split("|")[0].strip() for r in body[2:] if "|" in r]
        at = lambda stem: [k for k, n in enumerate(names) if n.startswith(stem)]
        assert at(stems[first]) and max(at(stems[first])) < names.index("x") < min(at(stems[second]))


def test_the_if_condition_selects_the_sample_but_the_indicators_use_every_row(tmp_path):
    # level 12 of `wave` has rows only outside the sample: its indicator exists, is all zero in the sample, areg omits it
    wave = np.array([2.0, 3.0, 5.0, 9.0, 12.0])[np.arange(N) % 5]
    fixture(tmp_path, extra={"t2": (wave != 12.0).astype(float)})
    it, got = run("use d, clear\nxi: areg y x i.wave if t2==1, absorb(g) robust\n", tmp_path)
    column = written(it, "_Iwave_12")
    assert np.nansum(column) == 48 and np.nansum(column[written(it, "t2") == 1]) == 0
    body = after_echo(got, "xi: ")
    assert body[0] == map_line("wave", "_Iwave_2-12", "(naturally coded; _Iwave_2 omitted)")
    assert "note: _Iwave_12 omitted because of collinearity" in body


# ---------------------------------------------------------------------------------------------------------------
# string terms
# ---------------------------------------------------------------------------------------------------------------
def test_a_five_character_string_term_numbers_its_sorted_texts_and_names_the_omitted_one(tmp_path):
    fixture(tmp_path)
    it, got = run("use d, clear\nxi: reg y x i.place\n", tmp_path)
    assert after_echo(got, "xi: ")[0] == map_line("place", "_Iplace_1-4", "(_Iplace_1 for place==Ab omitted)")
    place = np.asarray(it.ds.var("place").data, dtype=object)
    for k, text in ((2, "Cd"), (3, "Ef"), (4, "Gh")):
        col = written(it, f"_Iplace_{k}")
        empty = place == ""
        assert np.array_equal(np.isnan(col), empty)                     # an empty text has no indicator value
        assert np.array_equal(col[~empty], (place[~empty] == text).astype(float))
    assert not it.ds.has("_Iplace_1")
    gens = "".join(f'gen byte _Iplace_{k} = (place=="{t}") if place!=""\n' for k, t in ((2, "Cd"), (3, "Ef"), (4, "Gh")))
    _, ref = run("use d, clear\n" + gens + "reg y x _Iplace_2 _Iplace_3 _Iplace_4\n", tmp_path)
    assert after_echo(got, "xi: ")[1:] == after_echo(ref, "reg y")


def test_a_fourteen_character_string_term_shortens_its_name_twice(tmp_path):
    fixture(tmp_path)
    it, got = run("use d, clear\nxi: reg y x i.placeyearlabel\n", tmp_path)
    # sorted texts: Ab_. < Ab_2001 < Cd_2001 < Cd_2002 < Ef_2002 ('.' sorts before '2')
    assert after_echo(got, "xi: ")[0] == map_line(
        "placeyearla~l", "_Iplaceyear_1-5", "(_Iplaceyear_1 for pla~l==Ab_. omitted)")
    col = written(it, "_Iplaceyear_2")
    assert np.array_equal(col, np.array([YEARS[k % 5] == "Ab_2001" for k in range(N)], dtype=float))


# ---------------------------------------------------------------------------------------------------------------
# no term, repeats, quiet
# ---------------------------------------------------------------------------------------------------------------
def test_no_i_term_runs_the_command_as_written_and_prints_nothing_of_its_own(tmp_path):
    fixture(tmp_path)
    _, got = run("use d, clear\nxi: areg y x t, absorb(g) robust\n", tmp_path)
    _, ref = run("use d, clear\nareg y x t, absorb(g) robust\n", tmp_path)
    assert after_echo(got, "xi: ") == after_echo(ref, "areg y")


def test_the_same_xi_call_twice_in_one_session_works_and_the_second_replaces_the_first(tmp_path):
    fixture(tmp_path)
    cmd = "xi: reg y x i.wave i.periodnumber1\n"
    it, got = run("use d, clear\n" + cmd + cmd, tmp_path)
    maps = [x for x in got.splitlines() if x.startswith("i.")]
    assert len(maps) == 4 and maps[:2] == maps[2:]
    names = [v.name for v in it.ds.vars]
    assert len(set(names)) == len(names) and len([n for n in names if n.startswith("_I")]) == 4 + 3


def test_a_later_call_with_other_terms_removes_the_earlier_calls_indicators(tmp_path):
    # the tables of the log cannot tell removal from keeping (docs/estimators/xi.md, "Not witnessed"): the engine removes
    fixture(tmp_path)
    it, _ = run("use d, clear\nxi: reg y x i.wave\nxi: reg y x i.periodnumber1\n", tmp_path)
    assert not any(v.name.startswith("_Iwave_") for v in it.ds.vars)
    assert it.ds.has("_Iperiodnum_2")


def test_a_new_use_starts_from_no_indicators(tmp_path):
    fixture(tmp_path)
    it, _ = run("use d, clear\nxi: reg y x i.wave\nuse d, clear\nxi: reg y x i.wave\n", tmp_path)
    assert it.ds.has("_Iwave_3")


def test_quietly_xi_prints_nothing(tmp_path):
    fixture(tmp_path)
    _, out = run("use d, clear\nquietly xi: reg y x i.wave\n", tmp_path)
    assert [x for x in after_echo(out, "xi: ") if x.rstrip() != "."] == []


def test_the_xi_label_is_not_guessed(tmp_path):
    fixture(tmp_path)
    it, _ = run("use d, clear\nxi: reg y x i.wave\n", tmp_path)
    with pytest.raises(Unsupported, match="variable label xi writes"):
        it.ds.var("_Iwave_3").label


# ---------------------------------------------------------------------------------------------------------------
# refusals: every one by name
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cmd, why", [
    ("xi: probit y x i.wave", "estimator probit"),
    ("xi: logistic y x i.wave", "estimator logistic"),
    ("xi reg y x i.wave", "standalone xi"),
    ("xi: reg y x i.wave i.periodnumber1 i.g", "3 i. terms"),
    ("xi: reg y x i.wave*i.periodnumber1", "term i.wave\\*i.periodnumber1"),
    ("xi: reg y x i.wave*x", "term i.wave\\*x"),
    ("xi: reg y x I.wave", "term I.wave"),
    ("xi: reg y x ib2.wave", "term ib2.wave"),
    ("xi: reg y x wave#t", "varlist token wave#t"),
    ("xi: reg y x _Iold", "varlist token _Iold"),
    ("xi: reg y x*", "varlist token x\\*"),
    ("xi: reg i.wave x", "a varlist without an outcome"),
    ("xi: reg y x i.wave in 1/100", "in \\(witnessed"),
    ("xi: reg y x i.wave [pw=t]", "weights"),
    ("xi: reg y x i.wave i.wave", "same indicator stub"),
    ("xi: reg y x i.periodnumber1 i.periodnumber12", "same indicator stub"),
])
def test_unwitnessed_statements_refuse(tmp_path, cmd, why):
    fixture(tmp_path)
    with pytest.raises(Unsupported, match=f"not implemented: xi: .*{why}"):
        run("use d, clear\n" + cmd + "\n", tmp_path)


@pytest.mark.parametrize("values, why", [
    (np.tile([0.0, 1.0, 2.0], N // 3), "levels"),                  # 0 is not a witnessed level
    (np.tile([-1.0, 1.0, 2.0], N // 3), "levels"),
    (np.tile([0.5, 1.5, 2.5], N // 3), "levels"),
    (np.tile([1.0, 10000.0], N // 2), "levels"),
    (np.ones(N), "levels"),                                        # one level
])
def test_unwitnessed_numeric_levels_refuse(tmp_path, values, why):
    fixture(tmp_path, extra={"lv": values})
    with pytest.raises(Unsupported, match=why):
        run("use d, clear\nxi: reg y x i.lv\n", tmp_path)


def test_names_longer_than_fourteen_characters_refuse(tmp_path):
    fixture(tmp_path, extra={"periodnumber123": np.tile([1.0, 2.0, 3.0], N // 3)})
    with pytest.raises(Unsupported, match="longer than 14"):
        run("use d, clear\nxi: reg y x i.periodnumber123\n", tmp_path)


def test_a_string_name_of_any_other_length_refuses(tmp_path):
    fixture(tmp_path)
    with pytest.raises(Unsupported, match="string variable name of 10 characters"):
        run("use d, clear\nxi: reg y x i.placeyearx\n", tmp_path)


@pytest.mark.parametrize("texts, why", [
    (np.tile(["Ab cd", "Ef"], N // 2), "first string level"),            # a space
    (np.tile(["Abcdefgh", "Zz"], N // 2), "first string level"),         # 8 characters
    (np.tile(["Ab", 'C"d'], N // 2), "double quote"),
    (np.tile(["Ab", "Cdé"], N // 2), "non-ASCII"),
    (np.array(["Ab"] * N, dtype=object), "1 string levels"),
])
def test_unwitnessed_string_levels_refuse(tmp_path, texts, why):
    fixture(tmp_path, strings={"label": texts})
    with pytest.raises(Unsupported, match=why):
        run("use d, clear\nxi: reg y x i.label\n", tmp_path)


def test_an_omit_characteristic_refuses(tmp_path):
    fixture(tmp_path, chars={"wave": {"omit": "3"}})
    with pytest.raises(Unsupported, match="omit characteristic"):
        run("use d, clear\nxi: reg y x i.wave\n", tmp_path)


def test_indicator_variables_that_no_xi_call_wrote_refuse(tmp_path):
    fixture(tmp_path, extra={"_Iold": np.zeros(N)})
    with pytest.raises(Unsupported, match="existing _I"):
        run("use d, clear\nxi: reg y x i.wave\n", tmp_path)


def test_a_map_line_wider_than_the_session_line_refuses(tmp_path):
    fixture(tmp_path)
    with pytest.raises(Unsupported, match="map line wider"):
        run("use d, clear\nset linesize 40\nxi: reg y x i.wave\n", tmp_path)
