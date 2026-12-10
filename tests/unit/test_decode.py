"""decode v, generate(new): value-label text as a new string variable.

Invented data only. The expected text comes from `reference()`, a plain-Python
lookup written apart from the engine; the stored type is read back from the
saved .dta by `dta_types()`, a reader that shares no code with the engine.
"""
import io
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: F401
from ose.errors import StataError, Unsupported
from ose.interp import Interp


def frame(tmp_path, values, labels=None, lname="kinds"):
    """x holds `values` (None = system missing); `labels` is attached as `lname`."""
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch(f"set obs {len(values)}")
    it.dispatch("gen double x = .")
    for i, v in enumerate(values, 1):
        if v is not None:
            it.dispatch(f"replace x = {v} in {i}")
    it.dispatch('label variable x "the source"')
    if labels is not None:
        pairs = " ".join(f'{k} "{t}"' for k, t in labels.items())
        it.dispatch(f"label define {lname} {pairs}")
        it.dispatch(f"label values x {lname}")
    return it


def reference(values, labels):
    """Plain-Python decode: label text per row, "" for a missing row; width in bytes."""
    text = ["" if v is None else labels[v] for v in values]
    return text, max([len(t.encode("utf-8")) for t in text] + [1])


def dta_types(path):
    """Variable names and type codes from a format-118/119 .dta, read byte by byte."""
    b = Path(path).read_bytes()
    order = "<" if b"<byteorder>LSF" in b else ">"
    k_at = b.index(b"<K>") + 3
    k = struct.unpack(order + ("I" if b"<release>119" in b else "H"), b[k_at:k_at + (4 if b"<release>119" in b else 2)])[0]
    t_at = b.index(b"<variable_types>") + len(b"<variable_types>")
    codes = struct.unpack(order + "H" * k, b[t_at:t_at + 2 * k])
    n_at = b.index(b"<varnames>") + len(b"<varnames>")
    names = [b[n_at + 129 * i:n_at + 129 * (i + 1)].split(b"\0")[0].decode() for i in range(k)]
    return dict(zip(names, codes))


def saved_width(it, tmp_path, name):
    it.dispatch(f'save "{tmp_path / "out.dta"}", replace')
    code = dta_types(tmp_path / "out.dta")[name]
    assert 1 <= code <= 2045, code  # str# codes are the width itself
    return code


def test_round_trip_encode_decode(tmp_path):
    words = ["delta", "alpha", "", "charlie", "alpha", "Côte"]
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch(f"set obs {len(words)}")
    it.dispatch('gen str9 s = ""')
    for i, w in enumerate(words, 1):
        it.dispatch(f'replace s = "{w}" in {i}')
    it.dispatch("encode s, gen(n)")
    it.out = io.StringIO()
    it.dispatch("decode n, gen(back)")
    assert it.out.getvalue() == ""  # decode prints nothing
    assert it.ds.var("back").data.tolist() == words  # the "" row was missing in n and comes back ""
    assert saved_width(it, tmp_path, "back") == len("charlie")  # "Côte" is 5 bytes, "charlie" 7


def test_label_lengths_set_width_from_used_labels(tmp_path):
    labels = {1: "a", 2: "medium", 3: "a label longer than any used"}
    values = [1, 2, 2, 1]
    it = frame(tmp_path, values, labels)
    it.dispatch("decode x, generate(t)")
    text, width = reference(values, labels)
    assert it.ds.var("t").data.tolist() == text
    assert saved_width(it, tmp_path, "t") == width == 6
    assert it.ds.var("t").label == "the source"


def test_missing_row_decodes_to_empty(tmp_path):
    labels = {1: "one", 2: "two"}
    values = [2, None, 1, None]
    it = frame(tmp_path, values, labels)
    it.dispatch("decode x, gen(t)")
    text, width = reference(values, labels)
    assert it.ds.var("t").data.tolist() == text == ["two", "", "one", ""]
    assert saved_width(it, tmp_path, "t") == width == 3


def test_all_missing_gives_str1(tmp_path):
    it = frame(tmp_path, [None, None], {1: "one"})
    it.dispatch("decode x, gen(t)")
    assert it.ds.var("t").data.tolist() == ["", ""]
    assert saved_width(it, tmp_path, "t") == 1


def test_missing_row_with_missing_code_labels_refused(tmp_path):
    it = frame(tmp_path, [1, None], {1: "one"})
    it.ds.value_labels["kinds"][2147483622] = "not asked"  # a .dta label on .a
    with pytest.raises(Unsupported, match="missing codes"):
        it.dispatch("decode x, gen(t)")
    assert not it.ds.has("t")


def test_label_set_with_gap_refused(tmp_path):
    it = frame(tmp_path, [1, 2, 3], {1: "one", 3: "three"})
    with pytest.raises(Unsupported, match="value 2 has no label"):
        it.dispatch("decode x, gen(t)")
    assert not it.ds.has("t")


def test_fractional_value_refused(tmp_path):
    it = frame(tmp_path, [1, 1.5], {1: "one"})
    with pytest.raises(Unsupported, match="no label"):
        it.dispatch("decode x, gen(t)")


def test_string_input_refused(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("set obs 2")
    it.dispatch('gen s = "a"')
    with pytest.raises(Unsupported, match="string variable s"):
        it.dispatch("decode s, gen(t)")


def test_unlabelled_numeric_refused(tmp_path):
    it = frame(tmp_path, [1, 2])
    with pytest.raises(Unsupported, match="no value label"):
        it.dispatch("decode x, gen(t)")


def test_attached_but_undefined_label_refused(tmp_path):
    it = frame(tmp_path, [1, 2])
    it.dispatch("label values x nosuch")
    with pytest.raises(Unsupported, match="not defined"):
        it.dispatch("decode x, gen(t)")


@pytest.mark.parametrize("cmd, what", [
    ("decode x, gen(t) maxlength(3)", "option maxlength"),
    ("decode x, gen(t) maxl(3)", "option maxl"),
    ("decode x if x == 1, gen(t)", "if or in"),
    ("decode x in 1, gen(t)", "if or in"),
    ("decode x", "without generate"),
    ("decode x, gen", "option gen"),
    ("decode x y, gen(t)", "one variable"),
])
def test_forms_refused(tmp_path, cmd, what):
    it = frame(tmp_path, [1, 2], {1: "one", 2: "two"})
    it.dispatch("gen y = 1")
    with pytest.raises(Unsupported, match=what):
        it.dispatch(cmd)
    assert not it.ds.has("t")


def test_existing_target_refused(tmp_path):
    it = frame(tmp_path, [1, 2], {1: "one", 2: "two"})
    it.dispatch('gen t = "keep"')
    with pytest.raises(Unsupported, match="already exists"):
        it.dispatch("decode x, gen(t)")
    assert it.ds.var("t").data.tolist() == ["keep", "keep"]


def test_invalid_target_name_is_error_like_encode(tmp_path):
    it = frame(tmp_path, [1], {1: "one"})
    with pytest.raises(StataError, match="invalid name"):
        it.dispatch("decode x, gen(1t)")


def test_varabbrev(tmp_path):
    it = frame(tmp_path, [1, 2], {1: "one", 2: "two"})
    it.dispatch("rename x xsource")
    it.dispatch("decode xs, g(t)")
    assert it.ds.var("t").data.tolist() == ["one", "two"]
    it.dispatch("set varabbrev off")
    with pytest.raises(StataError, match="not found"):
        it.dispatch("decode xs, gen(u)")
