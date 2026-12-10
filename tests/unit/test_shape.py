"""Data-shaping checks with hand-computed results and an opt-in published-block replay."""
import io
import math
import os
import random
import sys
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.interp import Interp  # noqa: E402

import numpy as np  # noqa: E402


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def col(it, name):
    return [None if v >= M.SYSMISS else float(v) for v in it.ds.find(name).data]


def save(tmp_path, name, cols):
    """Write a .dta from {name: (type, [values, None for missing])}."""
    vs = [Variable(n, t, np.array([M.SYSMISS if v is None else float(v) for v in vals], dtype=np.float64))
          for n, (t, vals) in cols.items()]
    write_dta(Dataset(vs), str(tmp_path / name))


@pytest.fixture(autouse=True)
def base_data(tmp_path):
    save(tmp_path, "base.dta", {"g": ("byte", [2, 1, 1, 2, 2]), "x": ("float", [1, 4, 2, None, 7]),
                                "y": ("float", [10, None, 30, 40, 50])})


SETUP = "use base, clear\n"


def test_collapse_default_mean_by_group(tmp_path):
    it, _ = run(SETUP + "collapse x y, by(g)\n", tmp_path)
    assert it.ds.names() == ["g", "x", "y"]
    assert col(it, "g") == [1, 2]                       # sorted by the by-variable
    assert col(it, "x") == [3, 4]                       # (4+2)/2, (1+7)/2: missing ignored
    assert col(it, "y") == [30, pytest.approx(100 / 3, rel=1e-6)]
    assert it.ds.find("x").label == "(mean) x"
    assert it.ds.find("x").type == "float"
    assert it.ds.sortedby == ["g"]


def test_collapse_stats_and_targets(tmp_path):
    it, _ = run(SETUP + "collapse (sum) sx=x (count) n=x (min) lo=x (max) hi=x (firstnm) fy=y "
                        "(last) ly=y (sd) sdx=x (median) mx=x, by(g)\n", tmp_path)
    assert col(it, "sx") == [6, 8]
    assert col(it, "n") == [2, 2]
    assert it.ds.find("n").type == "long" and it.ds.find("sx").type == "double"
    assert col(it, "lo") == [2, 1] and col(it, "hi") == [4, 7]
    assert col(it, "fy") == [30, 10]          # g==1 rows in data order: y = ., 30
    assert col(it, "ly") == [30, 50]
    assert col(it, "sdx")[0] == pytest.approx(math.sqrt(2), rel=1e-6)
    assert col(it, "mx") == [3, 4]


def test_collapse_no_by_if_and_wildcards(tmp_path):
    it, _ = run(SETUP + "collapse (count) x y if g == 2\n", tmp_path)
    assert it.ds.N == 1 and col(it, "x") == [2] and col(it, "y") == [3]


def test_collapse_cw_and_empty_group_values(tmp_path):
    it, _ = run(SETUP + "collapse (mean) x (sum) y, by(g) cw\n", tmp_path)
    # cw drops rows with x or y missing: g1 keeps (2,30); g2 keeps (1,10), (7,50)
    assert col(it, "x") == [2, 4] and col(it, "y") == [30, 60]
    it, _ = run(SETUP + "replace x = . if g == 1\ncollapse (mean) m=x (sum) s=x (count) c=x, by(g)\n",
                tmp_path)
    assert col(it, "m") == [None, 4] and col(it, "s") == [0, 8] and col(it, "c") == [0, 2]


def test_collapse_refuses_what_it_does_not_do(tmp_path):
    with pytest.raises(Unsupported):
        run(SETUP + "collapse x [fw=g], by(g)\n", tmp_path)
    with pytest.raises(StataError):
        run(SETUP + "collapse (bogus) x, by(g)\n", tmp_path)
    with pytest.raises(StataError):
        run(SETUP + "collapse x g, by(g)\n", tmp_path)


def _reference(rows, stat):
    """Group means/sums/counts written with dicts and loops only."""
    groups = {}
    for g, x in rows:
        groups.setdefault(g, []).append(x)
    out = []
    for g in sorted(groups):
        xs = [x for x in groups[g] if x is not None]
        if stat == "count":
            out.append(float(len(xs)))
        elif stat == "sum":
            out.append(float(sum(xs)))
        else:
            out.append(sum(xs) / len(xs) if xs else None)
    return out


@pytest.mark.parametrize("stat", ["mean", "sum", "count"])
def test_collapse_matches_plain_reference(tmp_path, stat):
    rnd = random.Random(7)
    rows = [(rnd.randint(1, 9), None if rnd.random() < 0.1 else rnd.randint(-500, 500) / 4) for _ in range(400)]
    save(tmp_path, "r.dta", {"g": ("byte", [g for g, _ in rows]), "x": ("double", [x for _, x in rows])})
    it, _ = run(f"use r, clear\ncollapse ({stat}) x, by(g)\n", tmp_path)
    got = col(it, "x")
    want = _reference(rows, stat)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert (a is None and b is None) or a == pytest.approx(b, rel=1e-12)


def test_reshape_numeric_stubs_with_sparse_columns_and_repeat(tmp_path):
    save(tmp_path, "panel.dta", {
        "region": ("byte", [2, 1, 1]), "firm": ("byte", [1, 2, 1]),
        "x10": ("float", [21.5, 12.5, 11.5]), "x2": ("long", [210, 120, 110]),
        "y2": ("float", [2, 1, None]), "fixed": ("byte", [8, 9, 7]),
    })
    it, out = run("use panel, clear\nreshape long x y, i(region firm) j(wave)\n", tmp_path)
    assert it.ds.sortedby == ["region", "firm", "wave"]
    assert col(it, "region") == [1, 1, 1, 1, 2, 2]
    assert col(it, "firm") == [1, 1, 2, 2, 1, 1]
    assert col(it, "wave") == [2, 10] * 3
    assert col(it, "x") == [110, 11.5, 120, 12.5, 210, 21.5]
    assert col(it, "y") == [None, None, 1, None, 2, None]
    assert col(it, "fixed") == [7, 7, 9, 9, 8, 8]
    assert "(j = 2 10)" in out

    it.dispatch("reshape wide")
    assert it.ds.sortedby == ["region", "firm"]
    assert col(it, "x2") == [110, 120, 210]
    assert col(it, "x10") == [11.5, 12.5, 21.5]
    assert col(it, "y10") == [None, None, None]
    it.dispatch("reshape long")
    assert col(it, "x") == [110, 11.5, 120, 12.5, 210, 21.5]


def test_reshape_wide_string_keys_and_saved_spec(tmp_path):
    it = Interp(cwd=str(tmp_path))
    it.ds = Dataset([
        Variable("id", "str1", np.array(["b", "a", "a"], dtype=object)),
        Variable("when", "str2", np.array(["02", "02", "01"], dtype=object)),
        Variable("x", "str3", np.array(["Bee", "Aye", "Ace"], dtype=object), label="name"),
        Variable("fixed", "byte", np.array([2., 1., 1.])),
    ])
    it.dispatch("reshape wide x, i(id) j(when) string")
    assert it.ds.find("id").data.tolist() == ["a", "b"]
    assert it.ds.find("x01").data.tolist() == ["Ace", ""]
    assert it.ds.find("x02").data.tolist() == ["Aye", "Bee"]
    assert it.ds.find("x01").label == "name"
    it.dispatch("save wide")
    it.dispatch("clear")
    it.dispatch("use wide")
    it.dispatch("reshape long")
    assert it.ds.find("when").data.tolist() == ["01", "02", "01", "02"]
    assert it.ds.find("x").data.tolist() == ["Ace", "Aye", "", "Bee"]


@pytest.mark.parametrize(("data", "command", "message"), [
    ({"g": [1, 1], "x1": [2, 3]}, "reshape long x, i(g) j(k)", "uniquely identify"),
    ({"g": [1, 1], "k": [1, 1], "x": [2, 3]}, "reshape wide x, i(g) j(k)", "not unique"),
    ({"g": [1, 1], "k": [1, 2], "x": [2, 3], "fixed": [1, 2]},
     "reshape wide x, i(g) j(k)", "varies within"),
])
def test_reshape_rejects_nonunique_keys_or_varying_constants(tmp_path, data, command, message):
    save(tmp_path, "panel.dta", {k: ("byte", v) for k, v in data.items()})
    it, _ = run("use panel, clear\n", tmp_path)
    before = it.ds
    with pytest.raises(StataError, match=message) as caught:
        it.dispatch(command)
    assert caught.value.rc == 9
    assert it.ds is before


def test_reshape_refuses_out_of_scope_options(tmp_path):
    it, _ = run(SETUP, tmp_path)
    with pytest.raises(Unsupported, match="reshape options"):
        it.dispatch("reshape long x, i(g) j(k) arbitrary")
    with pytest.raises(StataError, match="first call"):
        it.dispatch("reshape long")


def _workbook_rows(path, sheet):
    """Read the two pinned worksheets for this replay. Row two is the header."""
    with ZipFile(path) as workbook:
        shared = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        strings = ["".join(si.itertext()) for si in shared]
        xml = ElementTree.fromstring(workbook.read(f"xl/worksheets/sheet{sheet}.xml"))
    rows = []
    for row in xml.findall(".//{*}row")[1:]:
        cells = []
        for cell in row:
            value = cell.findtext("{*}v")
            if value is not None:
                cells.append(strings[int(value)] if cell.get("t") == "s" else float(value))
        rows.append(cells)
    return rows


@pytest.mark.skipif(not os.environ.get("OSE_CHECK_PUBLISHED_RESHAPE"), reason="fetches open archive inputs")
def test_reshape_matches_published_hnpxo1_blocks(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "harness"))
    import cases
    import logmatch

    if "OSE_CACHE" not in os.environ:
        monkeypatch.setattr(cases, "CACHE", str(tmp_path / "source"))
    manifest = cases.load(root / "tests/cases/open/blocks/dv-HNPXO1-04_grp_d-reshape.json")
    dofile = Path(cases.fetch(manifest["dofile"])).read_text()
    workbook = cases.fetch(manifest["workbook"])
    expected = [b for b in logmatch.parse_log(cases.expected_text(manifest))
                if b.key.startswith("reshape ")]
    commands = [line for line in dofile.splitlines() if line.split(maxsplit=1)[:1] == ["reshape"]]
    assert len(commands) == len(expected) == 2
    for sheet, (cmd, block) in enumerate(zip(commands, expected), start=1):
        header, *rows = _workbook_rows(workbook, sheet)
        cols = []
        for name, values in zip(header, zip(*rows), strict=True):
            if isinstance(values[0], str):
                cols.append(Variable(name, f"str{max(map(len, values))}", np.array(values, dtype=object)))
            else:
                cols.append(Variable(name, "double", np.array(values)))
        write_dta(Dataset(cols), str(tmp_path / "worksheet.dta"))
        it, transcript = run(f"use worksheet, clear\n{cmd}\n", tmp_path)
        actual, = [b for b in logmatch.parse_log(transcript) if b.key.startswith("reshape ")]
        assert actual.key == block.key
        assert actual.out == block.out
        source_rows = sorted((row[0], row[1], int(name[1:]), value)
                             for row in rows for name, value in zip(header[2:], row[2:], strict=True))
        result_rows = list(zip(*(it.ds.find(n).data for n in ("region", "idcode", "year", "y")), strict=True))
        assert result_rows == source_rows


def _two_pass_sd(xs):
    """Reference written apart from the engine: left-to-right sums in plain Python floats."""
    total = 0.0
    for x in xs:
        total += x
    mean = total / len(xs)
    ss = 0.0
    for x in xs:
        ss += (x - mean) ** 2
    return math.sqrt(ss / (len(xs) - 1))


def test_collapse_sd_semean_constant_nonconstant_single_missing(tmp_path):
    """Plain two-pass sd in data order; groups of n < 2 are missing."""
    ds = Dataset([Variable("g", "double", np.array([1, 1, 1, 2, 2, 3, 4, 4, 5, 5, 5], float)),
                  Variable("x", "double", np.array([3.3, 3.3, 3.3, 10, 13, 42, 1, M.SYSMISS,
                                                    M.SYSMISS, M.SYSMISS, M.SYSMISS], float))])
    write_dta(ds, str(tmp_path / "c.dta"))
    it, _ = run("use c.dta, clear\ncollapse (sd) sd=x (semean) se=x (count) n=x, by(g)\n", tmp_path)
    assert col(it, "n") == [3, 2, 1, 1, 0]
    # Three equal doubles 3.3: 3.3+3.3+3.3 rounds, so the mean is 1 ulp off and the sd is dust, not 0.
    assert col(it, "sd")[0] == _two_pass_sd([3.3] * 3) and 0 < col(it, "sd")[0] < 1e-15
    assert col(it, "se")[0] == _two_pass_sd([3.3] * 3) / math.sqrt(3)
    assert col(it, "sd")[1] == math.sqrt(4.5)
    assert col(it, "se")[1] == math.sqrt(4.5) / math.sqrt(2)
    assert [col(it, c)[i] for c in ("sd", "se") for i in (2, 3, 4)] == [None] * 6   # n < 2


def test_collapse_sd_constant_groups_follow_the_witnessed_summation_order(tmp_path):
    """UYWSDC open log l.1932-1935: after collapse (sd) ..., by(countryname), the 12 equal doubles 0.757
    give 2.32e-16, while equal integers and float-stored values give exactly 0. A pairwise sum, Welford
    updating or an equal-values shortcut gives 0 for 0.757; the one-pass formula gives ~1e-8 for floats."""
    lnx = float(np.float32(1.945910096168518))           # ln(7) stored as float
    g = [1] * 12 + [2] * 39 + [3] * 6 + [4] * 3
    x = [0.757] * 12 + [lnx] * 39 + [7.0] * 6 + [0.1, 0.2, 0.7]
    ds = Dataset([Variable("g", "double", np.array(g, float)), Variable("x", "double", np.array(x, float))])
    write_dta(ds, str(tmp_path / "k.dta"))
    it, out = run("use k.dta, clear\ncollapse (sd) sd=x, by(g)\nsummarize sd if sd > 0, detail\n", tmp_path)
    sd = col(it, "sd")
    assert sd[0] == _two_pass_sd([0.757] * 12) == 2.319180260577507e-16
    assert sd[1] == 0.0 and sd[2] == 0.0
    assert sd[3] == _two_pass_sd([0.1, 0.2, 0.7])
    cell = f"{sd[0]:.2e}"
    assert f" 1%     {cell}       {cell}" in out.splitlines()     # the witnessed row form, from the fixture


def test_reshape_long_names_push_the_arrow_right(tmp_path):
    """The arrow sits at column 43 unless the wide names already reach it (5T2U2K log lines 579-589; the
    census text logs agree on all 1,125 such rows), and a row longer than the line wraps with '> '."""
    long_stub = "a_very_long_stub_name_here_"          # 27 characters, so each wide name is 28
    gens = "".join(f"gen double {s}{k} = {k}\n" for s in ("v_", "toprung_xy_", "jobsituation_now_", long_stub)
                   for k in (1, 2, 3, 4))
    it, out = run(f"clear\nset obs 2\ngen id = _n\n{gens}reshape long v_ toprung_xy_ jobsituation_now_ "
                  f"{long_stub}, i(id) j(wave)\n", tmp_path)
    lines = out.splitlines()
    assert " " * 24 + "v_1 v_2 ... v_4   ->   v_" in lines
    assert "toprung_xy_1 toprung_xy_2 ... toprung_xy_4->   toprung_xy_" in lines
    assert "jobsituation_now_1 jobsituation_now_2 ... jobsituation_now_4->jobsituation_now_" in lines
    names = " ".join(f"{long_stub}{k}" for k in (1, 2)) + f" ... {long_stub}4->{long_stub}"
    i = lines.index(names[:79])
    assert lines[i + 1] == "> " + names[79:]


def test_collapse_label_uses_the_source_name_not_its_label(tmp_path):
    # UYWSDC open log l.1838: the source carried a variable label, the collapsed column reads "(sd) <name>".
    it, _ = run(SETUP + 'label variable x "Signal strength"\ncollapse (sd) x (mean) m=x, by(g)\n', tmp_path)
    assert it.ds.find("x").label == "(sd) x"
    assert it.ds.find("m").label == "(mean) x"
