"""A new variable never holds a value its own storage type cannot: generate and encode refuse instead.

Invented data only. The limits are the published storage-type limits, written here and not read from the engine.
"""
import io
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: F401
from ose.errors import Unsupported
from ose.interp import Interp

LIMITS = {"byte": (-127, 100), "int": (-32767, 32740), "long": (-2147483647, 2147483620)}


def session(tmp_path, *lines):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    for line in ("set obs 3",) + lines:
        it.dispatch(line)
    return it


def reopened(it, name):
    before = list(it.ds.find(name).data)
    it.dispatch("save kept.dta, replace")
    it.dispatch("use kept.dta, clear")
    return before, list(it.ds.find(name).data)


@pytest.mark.parametrize("typ", LIMITS)
def test_generate_keeps_the_limits_and_refuses_one_past_them(tmp_path, typ):
    low, high = LIMITS[typ]
    it = session(tmp_path, f"generate {typ} v = {high} in 1", f"replace v = {low} in 2")
    before, after = reopened(it, "v")
    assert before == after and before[:2] == [high, low]
    for value in (low - 1, high + 1):
        it = session(tmp_path)
        with pytest.raises(Unsupported, match=f"v: a value that {typ} cannot hold"):
            it.dispatch(f"generate {typ} v = {value} in 2")
        assert not it.ds.has("v")


def test_generate_checks_the_stored_value_and_only_selected_rows(tmp_path):
    it = session(tmp_path, "generate byte cut = 100.9", "generate byte some = _n * 60 if _n == 1", "generate byte code = .c")
    assert list(it.ds.find("cut").data) == [100] * 3
    for name in ("cut", "some", "code"):
        before, after = reopened(it, name)
        assert before == after


@pytest.mark.parametrize("typ, text, fits", [("str2", "Oh", True), ("str2", "Ohio", False), ("str2", "é", True),
                                             ("str2", "né", False), ("str", "Ohio", True), ("strL", "Ohio", True)])
def test_generate_measures_text_in_bytes(tmp_path, typ, text, fits):
    it = session(tmp_path)
    if fits:
        it.dispatch(f'generate {typ} v = "{text}"')
        before, after = reopened(it, "v")
        assert before == after == [text] * 3
    else:
        with pytest.raises(Unsupported, match="cannot hold"):
            it.dispatch(f'generate {typ} v = "{text}"')


def encode_with(tmp_path, labels, option):
    it = session(tmp_path, 'generate s = "red"', 'replace s = "blue" in 2')
    it.ds.value_labels["kept"] = dict(labels)
    it.dispatch(f"encode s, {option}")
    return it


@pytest.mark.parametrize("option", ["generate(v) label(kept)", "generate(kept)"])
@pytest.mark.parametrize("labels", [{1: "yes", 2147483622: "refused"}, {2147483620: "last"}, {1: "blue", 2147483622: "red"}])
def test_encode_refuses_a_code_that_would_be_missing(tmp_path, option, labels):
    with pytest.raises(Unsupported, match="a value that long cannot hold"):
        encode_with(tmp_path, labels, option)


def test_encode_still_uses_a_set_that_names_a_missing_code_when_no_new_code_is_needed(tmp_path):
    it = encode_with(tmp_path, {1: "red", 2: "blue", 2147483622: "refused"}, "generate(v) label(kept)")
    before, after = reopened(it, "v")
    assert before == after == [1, 2, 1]


def test_encode_may_use_the_largest_long(tmp_path):
    it = encode_with(tmp_path, {2147483618: "last"}, "generate(v) label(kept)")
    before, after = reopened(it, "v")
    assert before == after == [2147483620, 2147483619, 2147483620]


ZERO = "A\0B"
# The two bytes of "é", kept apart as bytes that are not UTF-8 on their own.
LEAD, TAIL = b"\xc3".decode("utf-8", "surrogateescape"), b"\xa9".decode("utf-8", "surrogateescape")


@pytest.mark.parametrize("typ", ["str3", "str2045", "str", ""])
@pytest.mark.parametrize("text", [ZERO, "AB\0"])
def test_fixed_width_text_with_a_zero_byte_refuses_and_strl_keeps_it(tmp_path, typ, text):
    it = session(tmp_path, f'generate strL source = "{text}"')
    before, after = reopened(it, "source")
    assert before == after == [text] * 3
    with pytest.raises(Unsupported, match="s: a value that str.* cannot hold .*strL keeps it"):
        it.dispatch(f"generate {typ} s = source")
    assert not it.ds.has("s")


def test_replace_refuses_a_zero_byte_and_changes_nothing(tmp_path):
    it = session(tmp_path, f'generate strL source = "{ZERO}"', 'generate str5 s = "x"')
    with pytest.raises(Unsupported, match="s: a value that str5 cannot hold"):
        it.dispatch("replace s = source")
    assert list(it.ds.find("s").data) == ["x"] * 3
    it.dispatch("replace s = source if _n > 3")
    it.dispatch("generate strL wide = s")
    it.dispatch("replace wide = source")
    before, after = reopened(it, "wide")
    assert before == after == [ZERO] * 3


@pytest.mark.parametrize("width, runs", [(0, False), (1, True), (2045, True), (2046, False)])
def test_fixed_width_types_run_from_1_to_2045(tmp_path, width, runs):
    it = session(tmp_path)
    line = f'generate str{width} s = "{"a" * min(max(width, 1), 2045)}"'
    if runs:
        it.dispatch(line)
        before, after = reopened(it, "s")
        assert before == after and it.ds.find("s").type == f"str{width}"
    else:
        with pytest.raises(Unsupported, match=f"storage type str{width} "):
            it.dispatch(line)
        assert not it.ds.has("s")


def test_text_past_2045_bytes_needs_strl(tmp_path):
    text = "a" * 2046
    it = session(tmp_path, f'generate free = "{text}"')
    assert it.ds.find("free").type == "strL"
    before, after = reopened(it, "free")
    assert before == after
    with pytest.raises(Unsupported, match="cannot hold"):
        it.dispatch("generate str s = free")


# "red" selects the number itself; "other" makes encode number "red" one past it.
@pytest.mark.parametrize("key, text", [
    ("1e308", "red"), ("3000000000", "red"), ("2147483621", "red"), ("-2147483648", "red"), ("-1e308", "red"),
    ("1e308", "other"), ("3000000000", "other"), ("2147483620", "other"), ("-1e308", "other")])
def test_encode_checks_a_label_number_before_it_can_read_as_missing(tmp_path, key, text):
    it = session(tmp_path, 'generate s = "red"', f'label define kept {key} "{text}"')
    with pytest.raises(Unsupported, match="v: a value that long cannot hold"):
        it.dispatch("encode s, generate(v) label(kept)")
    assert not it.ds.has("v")


def test_encode_keeps_blank_and_unselected_rows_missing(tmp_path):
    it = session(tmp_path, 'generate s = "red" if _n < 3', 'replace s = "blue" in 1', "encode s if _n > 1, generate(v)")
    before, after = reopened(it, "v")
    assert before == after and before[1] == 1 and min(before[0], before[2]) >= 2.0 ** 1023


def test_encode_refuses_text_a_value_label_would_cut(tmp_path):
    it = session(tmp_path, f'generate strL s = "{ZERO}"')
    with pytest.raises(Unsupported, match="zero byte"):
        it.dispatch("encode s, generate(v)")
    assert not it.ds.has("v")


def test_label_define_refuses_a_fraction(tmp_path):
    it = session(tmp_path, 'label define kept 2.0 "two"')
    assert it.ds.value_labels["kept"] == {2: "two"}
    with pytest.raises(Unsupported, match="not a whole number"):
        it.dispatch('label define other 1.5 "x"')


def put(it, typ, value):
    it.dispatch("generate double x = 1" if not typ.startswith("str") else 'generate x = "a"')
    it.ds.find("x").type = typ
    it.ds.find("x").data[1] = value


@pytest.mark.parametrize("spoil, message", [
    (lambda it: put(it, "byte", 101), "saving x: a value that byte cannot hold"),
    (lambda it: put(it, "long", 1.5), "saving x: a value that long cannot hold"),
    (lambda it: put(it, "float", 0.1), "saving x: a value that float cannot hold"),
    (lambda it: put(it, "int", float("nan")), "saving x: a value that is not a number"),
    (lambda it: put(it, "str2", "Ohio"), "saving x: a value that str2 cannot hold"),
    (lambda it: put(it, "str3", ZERO), "saving x: a value that str3 cannot hold"),
    (lambda it: put(it, "str2046", "a"), "saving x: a value that str2046 cannot hold"),
    (lambda it: it.ds.value_labels.update(kept={3000000000: "a"}), "number outside the long range"),
    (lambda it: it.ds.value_labels.update(kept={1: ZERO}), "value-label text with a zero byte"),
    (lambda it: it.dispatch(f'label variable first "{ZERO}"'), "would cut short"),
    (lambda it: it.ds.chars.update({"_dta": {"note1": ZERO}}), "note or characteristic with a zero byte"),
    (lambda it: put(it, "float", float("nan")), "saving x: a value that is not a number"),
    (lambda it: put(it, "double", float("nan")), "saving x: a value that is not a number"),
    (lambda it: put(it, "long", 1e308), "saving x: a value that long cannot hold"),
    (lambda it: put(it, "float", 9e307), "saving x: a value that float cannot hold"),
    (lambda it: put(it, "str2", LEAD + TAIL), "saving x: a value that str2 cannot hold$"),
    (lambda it: put(it, "strL", LEAD + TAIL), "saving x: a value that strL cannot hold$"),
    (lambda it: it.ds.value_labels.update(kept={1: LEAD + TAIL}), "value-label text that would read back"),
    (lambda it: it.ds.chars.update({"_dta": {"note1": LEAD + TAIL}}), "characteristic that would read back"),
    (lambda it: setattr(it.ds.find("first"), "label", LEAD + TAIL), "label or format that would read back"),
    (lambda it: setattr(it.ds, "label", LEAD + TAIL), "dataset label that the file would change"),
    (lambda it: [it.dispatch(c) for c in ("clear", "set obs 3")], "saving observations without a variable"),
    (lambda it: setattr(it.ds, "label", "é" * 161), "dataset label that the file would change"),
])
def test_save_refuses_whatever_the_file_would_change_and_keeps_the_old_file(tmp_path, spoil, message):
    it = session(tmp_path, "generate byte first = 1", "save kept.dta, replace")
    old = (tmp_path / "kept.dta").read_bytes()
    spoil(it)
    with pytest.raises(Unsupported, match=message):
        it.dispatch("save kept.dta, replace")
    assert (tmp_path / "kept.dta").read_bytes() == old


def older_file(path, cells, width):
    """A release-114 file with one text variable, city, in Latin-1."""
    def pad(b, n):
        return b + bytes(n - len(b))
    head = struct.pack("<BBBBHI", 114, 2, 1, 0, 1, len(cells)) + bytes(81 + 18) + bytes([width]) + pad(b"city", 33)
    head += bytes(4) + pad(b"%%%ds" % width, 49) + bytes(33 + 81) + bytes(5)
    path.write_bytes(head + b"".join(pad(c.encode("latin-1"), width) for c in cells))


def test_accented_text_that_fills_an_older_files_column_is_not_cut_on_save(tmp_path):
    older_file(tmp_path / "old.dta", ["Orléé", "Lyon"], 5)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("use old.dta, clear")
    with pytest.raises(Unsupported, match="saving city: a value that str5 cannot hold .*replace city = city"):
        it.dispatch("save new.dta")
    assert not (tmp_path / "new.dta").exists()
    it.dispatch("replace city = city")
    before, after = reopened(it, "city")
    assert before == after == ["Orléé", "Lyon"] and it.ds.find("city").type == "str7"


def test_plain_text_that_fills_an_older_files_column_still_saves(tmp_path):
    older_file(tmp_path / "old.dta", ["Paris", "Lyon"], 5)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("use old.dta, clear")
    before, after = reopened(it, "city")
    assert before == after == ["Paris", "Lyon"]


def fragments(tmp_path):
    """Two rows of text pieces, as `use` gives them from a file with bytes that are not UTF-8, beside a whole é."""
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    for line in ("set obs 2", 'generate str1 a = "x"', 'generate str1 b = "x"', 'generate str2 whole = "é"'):
        it.dispatch(line)
    it.ds.find("a").data[:] = [LEAD, LEAD]
    it.ds.find("b").data[:] = [TAIL, TAIL]
    for name, kept in (("a", LEAD), ("b", TAIL), ("whole", "é")):
        before, after = reopened(it, name)
        assert before == after == [kept] * 2
    return it


@pytest.mark.parametrize("typ", ["str2", "str9", "str", "", "strL"])
def test_joined_pieces_that_spell_a_character_refuse(tmp_path, typ):
    it = fragments(tmp_path)
    with pytest.raises(Unsupported, match=r"c: a value that str\w+ cannot hold \(no open log shows what is stored\)"):
        it.dispatch(f"generate {typ} c = a + b")
    assert not it.ds.has("c")
    it.dispatch(f"generate {typ} c = whole")
    with pytest.raises(Unsupported, match="c: a value that"):
        it.dispatch("replace c = a + b in 1")
    before, after = reopened(it, "c")
    assert before == after == ["é"] * 2


@pytest.mark.parametrize("typ", ["str2", "strL"])
def test_joined_pieces_that_spell_nothing_are_kept(tmp_path, typ):
    it = fragments(tmp_path)
    it.dispatch(f"generate {typ} c = b + a")
    it.dispatch("replace c = whole in 2")
    before, after = reopened(it, "c")
    assert before == after == [TAIL + LEAD, "é"]


@pytest.mark.parametrize("typ", ["byte", "int", "long", "float"])
@pytest.mark.parametrize("value", ["1e308", "9e307"])
def test_a_number_past_every_type_is_not_taken_for_a_missing_code(tmp_path, typ, value):
    it = session(tmp_path)
    with pytest.raises(Unsupported, match=f"v: a value that {typ} cannot hold"):
        it.dispatch(f"generate {typ} v = {value} in 2")
    assert not it.ds.has("v")
    it.dispatch(f"generate {typ} v = 5")
    with pytest.raises(Unsupported, match=f"v: a value that {typ} cannot hold"):
        it.dispatch(f"replace v = {value} in 2")
    assert list(it.ds.find("v").data) == [5] * 3


@pytest.mark.parametrize("lines", [("generate double v = 1e308", "compress"),
                                   ("postfile h float v using p.dta, replace", "post h (1e308)", "postclose h")])
def test_other_commands_cannot_save_such_a_number(tmp_path, lines):
    it = session(tmp_path)
    with pytest.raises(Unsupported, match="saving v: a value that (byte|float) cannot hold"):
        for line in lines + ("save kept.dta, replace",):
            it.dispatch(line)
    assert not (tmp_path / "kept.dta").exists()


@pytest.mark.parametrize("typ", ["byte", "int", "long", "float", "double"])
def test_every_missing_code_and_ordinary_number_comes_back(tmp_path, typ):
    codes = [2.0 ** 1023 + k * 2.0 ** 1011 for k in range(27)]
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    for line in ("set obs 29", f"generate {typ} v = 42", "replace v = -7 in 2", "replace v = . in 3"):
        it.dispatch(line)
    for k in range(26):
        it.dispatch(f"replace v = .{chr(97 + k)} in {k + 4}")
    before, after = reopened(it, "v")
    assert before == after == [42, -7] + codes


def test_a_double_keeps_a_number_past_the_limit_as_it_was(tmp_path):
    it = session(tmp_path, "generate double v = 1e308")
    before, after = reopened(it, "v")
    assert before == after == [1e308] * 3


def run_file(tmp_path, text):
    """A whole do-file through the command line: its exit status and what it printed."""
    (tmp_path / "a.do").write_text(text, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "ose", "run", str(tmp_path / "a.do"), "--cwd", str(tmp_path)],
                       env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "engine")},
                       capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout


def test_a_do_file_that_ends_after_saving_rows_without_a_variable_stops_and_keeps_the_old_file(tmp_path):
    session(tmp_path, "generate byte x = 7", "save kept.dta")
    old = (tmp_path / "kept.dta").read_bytes()
    code, out = run_file(tmp_path, "set obs 5\nsave kept.dta, replace\n")
    assert code == 2 and "saving observations without a variable" in out
    assert (tmp_path / "kept.dta").read_bytes() == old


def test_saving_rows_without_a_variable_creates_no_file(tmp_path):
    code, out = run_file(tmp_path, "set obs 5\nsave new.dta\n")
    assert code == 2 and "saving observations without a variable" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.do"]


def test_one_variable_is_enough_to_replace_a_file(tmp_path):
    session(tmp_path, "generate byte x = 7", "save kept.dta")
    code, _ = run_file(tmp_path, "set obs 5\ngenerate byte y = _n\nsave kept.dta, replace\n")
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("use kept.dta, clear")
    assert code == 0 and list(it.ds.find("y").data) == [1, 2, 3, 4, 5]


def test_a_dataset_with_neither_rows_nor_variables_still_saves(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("save empty.dta")
    it.dispatch("use empty.dta, clear")
    assert it.ds.N == 0 and it.ds.vars == []


def no_variable_file(path, release, rows):
    """A file with `rows` observations and no variable, as another program could write it."""
    if release < 117:
        path.write_bytes(struct.pack("<BBBBHI", release, 2, 1, 0, 0, rows) + bytes(81 + 18) + bytes(2) + bytes(5))
        return
    Interp(cwd=str(path.parent), out=io.StringIO()).dispatch(f"save {path.name}")
    empty = path.read_bytes()
    mark = b"<N>" + bytes(8)
    assert empty.count(mark) == 1
    path.write_bytes(empty.replace(mark, b"<N>" + struct.pack("<Q", rows)))


@pytest.mark.parametrize("release", [*range(113, 116), 118])
def test_use_refuses_rows_without_a_variable_in_every_format(tmp_path, release):
    no_variable_file(tmp_path / "rows.dta", release, 5)
    it = session(tmp_path)
    with pytest.raises(Unsupported, match="reading a file that holds observations without a variable"):
        it.dispatch("use rows.dta, clear")
    no_variable_file(tmp_path / "none.dta", release, 0)
    it.dispatch("use none.dta, clear")
    assert it.ds.N == 0


@pytest.mark.parametrize("label", [ZERO, "\0", "AB\0", "é" * 160, TAIL + LEAD])
def test_a_dataset_label_the_file_keeps_comes_back_and_saves_again(tmp_path, label):
    it = session(tmp_path, "generate byte x = 1")
    it.ds.label = label
    for name in ("one", "two"):
        it.dispatch(f"save {name}.dta")
        it.dispatch(f"use {name}.dta, clear")
        assert it.ds.label == label
