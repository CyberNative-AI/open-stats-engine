"""`ose run --author-paths resolve` (decisions §23) for a path from the root of the author's current drive.

An author's `log using "\\logs\\main.log"` names a file on the drive the do-file ran from. Under the mode it is resolved
as `C:\\logs\\main.log` is: same local file, same refusal, same return code. Only the stderr line (the path as given)
and the one-file key (a separate anchor `\\`) differ."""
import itertools
import random
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.__main__ import main  # noqa: E402
from ose.commands.core import author_path_parts  # noqa: E402
from ose.dta import read_dta  # noqa: E402
from ose.interp import Interp  # noqa: E402


def write_dataset(directory, value, name="x.dta"):
    directory.mkdir(parents=True, exist_ok=True)
    it = Interp(cwd=str(directory))
    it.exec_line("set obs 1")
    it.exec_line(f"gen signal = {value}")
    it.exec_line(f"save {name}")


def run(root, lines, *, mode=True):
    dofile = root.parent / (root.name + "-replicate.do")
    dofile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = ["run", str(dofile), "--cwd", str(root), "--linesize", "255"]
    if mode:
        args += ["--author-paths", "resolve"]
    return main(args)


def tree(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def make_tree(root):
    """One tree for every case: unique names, a name found twice, folders, and a nested folder."""
    write_dataset(root / "data", 11)
    write_dataset(root / "a" / "b", 22)
    write_dataset(root / "inputs" / "survey", 31, "wave.dta")
    for folder in ("results", "logs", "proj/code", "code"):
        (root / folder).mkdir(parents=True)
    return root


@pytest.fixture
def package(tmp_path, capsys):
    root = make_tree(tmp_path / "package")
    capsys.readouterr()
    return root


def test_the_anchor_is_one_backslash_where_a_drive_path_has_its_letter():
    assert author_path_parts(r"\logs\m.log", rooted=True) == ("\\", "logs", "m.log")
    assert author_path_parts(r"\/logs//m.log", rooted=True) == ("\\", "logs", "m.log")
    assert author_path_parts("\\", rooted=True) == ("\\",)
    assert author_path_parts(r"C:\logs\m.log", rooted=True) == ("c:", "logs", "m.log")
    # not rooted: off, two backslashes (UNC), drive-relative, relative, POSIX
    assert author_path_parts(r"\logs\m.log") == ()
    assert author_path_parts(r"\\server\share\m.log", rooted=True)[0] == "//server/share"
    assert author_path_parts(r"C:logs\m.log", rooted=True) == ()
    assert author_path_parts(r"logs\m.log", rooted=True) == ()
    assert author_path_parts("/logs/m.log", rooted=True) == ("/", "logs", "m.log")


# -- named cases --------------------------------------------------------------------------------------------------

def test_log_with_no_logs_folder_lands_in_the_start_directory(tmp_path, capsys):
    root = tmp_path / "package"
    write_dataset(root / "data", 11)
    capsys.readouterr()
    lines = [r'log using "\logs\m.log", text replace', "display 7", "log close"]
    assert run(root, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path \logs\m.log -> m.log"]
    assert f"       log:  {root / 'm.log'}\n" in transcript
    assert "display 7\n7\n" in (root / "m.log").read_text(encoding="utf-8")


def test_log_with_a_unique_logs_folder_lands_in_it(package, capsys):
    lines = [r'log using "\logs\m.log", text replace', "display 7", "log close"]
    assert run(package, lines) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path \logs\m.log -> logs/m.log"]
    assert (package / "logs" / "m.log").exists() and not (package / "m.log").exists()


def test_use_with_one_match_reads_it(package, capsys):
    lines = [r'use "\data\x.dta"', "display signal"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(". display signal\n11\n\n. \n")
    assert stderr.splitlines() == [r"ose: author path \data\x.dta -> data/x.dta"]


def test_use_with_two_matches_refuses_and_lists_them(package, capsys):
    assert run(package, [r'use "\x.dta"']) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(r"** ose: error: file \x.dta not found" "\n")
    assert stderr.splitlines() == ["ose: path map candidate 'a/b/x.dta'", "ose: path map candidate 'data/x.dta'"]


def test_use_with_no_match_still_stops_as_a_foreign_path(package, capsys):
    assert run(package, [r'use "\nothing\here.dta"']) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(r"** ose: error: ose: cannot resolve foreign path \nothing\here.dta" "\n")
    assert stderr == ""


def test_cd_enters_the_one_matching_directory(package, capsys):
    lines = [r'cd "\proj\code"', 'use "../../data/x"', "pwd"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path \proj\code -> proj/code"]
    assert transcript.startswith(f". {lines[0]}\n{package / 'proj' / 'code'}\n")


def test_cd_of_the_drive_root_falls_back_to_the_start_directory(package, capsys):
    assert run(package, ["cd \\", "pwd"]) == 0
    transcript, stderr = capsys.readouterr()
    assert stderr.splitlines() == ["ose: author path \\ -> ."]
    assert transcript.endswith(f". pwd\n{package}\n\n. \n")


def test_save_into_a_matching_folder_lands_there_and_into_a_missing_one_refuses(package, capsys):
    lines = [r'use "\data\x.dta"', r'save "\results\copy.dta"']
    assert run(package, lines) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path \data\x.dta -> data/x.dta",
                                   r"ose: author path \results\copy.dta -> results/copy.dta"]
    assert list(read_dta(str(package / "results" / "copy.dta")).find("signal").data) == [11]
    before = tree(package)
    assert run(package, [r'use "\data\x.dta"', r'save "\nowhere\copy.dta"']) == 1
    _, stderr = capsys.readouterr()
    assert stderr.splitlines()[-1] == "ose: author directory /nowhere has no match here; not created"
    assert tree(package) == before


def test_graph_export_follows_the_same_rule(package, capsys):
    head = ["set obs 5", "gen x = _n", "twoway scatter x x"]
    assert run(package, head + [r'graph export "\results\g.svg", replace']) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path \results\g.svg -> results/g.svg"]
    assert (package / "results" / "g.svg").exists()
    before = tree(package)
    assert run(package, head + [r'graph export "\nowhere\g.svg", replace']) == 1
    capsys.readouterr()
    assert tree(package) == before


def test_dotdot_never_climbs_above_the_root(package, capsys):
    assert run(package, [r'use "\..\..\data\x.dta"', "display signal"]) == 0
    transcript, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path \..\..\data\x.dta -> data/x.dta"]
    assert transcript.endswith(". display signal\n11\n\n. \n")


# -- paths that stay as they are -----------------------------------------------------------------------------------

@pytest.mark.parametrize("line, tail", [
    (r'use "\\server\share\data\x.dta"', r"\\server\share\data\x.dta"),
    (r'log using "\\server\share\logs\m.log", text replace', r"\\server\share\logs\m.log"),
])
def test_unc_is_resolved_as_before(package, capsys, line, tail):
    assert run(package, [line]) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines()[0].startswith(f"ose: author path {tail} -> ")


@pytest.mark.parametrize("line, name", [
    (r'log using "C:logs\m.log", text replace', r"C:logs\m.log"),
    (r'use "C:data\x.dta"', r"C:data\x.dta"),
])
def test_a_drive_relative_path_is_still_a_foreign_path(package, capsys, line, name):
    before = tree(package)
    assert run(package, [line]) == 1
    transcript, _ = capsys.readouterr()
    assert transcript.endswith(f"** ose: error: ose: cannot resolve foreign path {name}\n")
    assert tree(package) == before


@pytest.mark.parametrize("line, tail", [
    (r'log using "\logs\m.log", text replace', r"** ose: error: ose: cannot resolve foreign path \logs\m.log" "\n"),
    (r'use "\data\x.dta"', r"** ose: error: ose: cannot resolve foreign path \data\x.dta" "\n"),
    (r'cd "\proj\code"', r"** ose: error: ose: cannot resolve foreign path \proj\code" "\n"),
    (r'use "\data\..\x.dta"', r"** ose: error: ose: cannot resolve foreign path \data\..\x.dta" "\n"),
])
def test_off_keeps_the_old_foreign_path_stop(package, capsys, line, tail):
    before = tree(package)
    assert run(package, [line], mode=False) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(tail)
    assert stderr == ""
    assert tree(package) == before


def test_flag_off_path_map_still_refuses_a_root_prefix(tmp_path, capsys):
    """`--path-map` is not part of the mode: a `\\`-rooted AUTHOR prefix is still not a valid map."""
    dofile = tmp_path / "x.do"
    dofile.write_text("display 1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["run", str(dofile), "--cwd", str(tmp_path), "--path-map", r"\proj=" + str(tmp_path)])
    capsys.readouterr()


# -- the one-file guard keeps `\` and a drive apart -----------------------------------------------------------------

def test_a_root_path_and_a_drive_path_reaching_one_file_are_two_author_paths(package, capsys):
    assert run(package, [r'use "\data\x.dta"', r'use "C:\data\x.dta", clear']) == 1
    transcript, stderr = capsys.readouterr()
    assert stderr.splitlines()[-1] == (r"ose: author path C:\data\x.dta -> data/x.dta is the local file already "
                                       r"reached from \data\x.dta; refused")
    assert transcript.endswith(r"** ose: error: file C:\data\x.dta not found" "\n")


def test_the_same_root_path_may_reach_its_file_again(package, capsys):
    assert run(package, [r'use "\data\x.dta"', r'use "\proj\..\data\x.dta", clear', "display signal"]) == 0
    transcript, _ = capsys.readouterr()
    assert transcript.endswith(". display signal\n11\n\n. \n")


# -- the property: a `\` path behaves as the same path with `c:` in front -------------------------------------------

NAMES = ["data", "a", "b", "code", "logs", "results", "proj", "inputs", "survey", "nothing"]
CASES = ["same", "upper", "title"]


def generated_paths(kind, count=70, seed=30398):
    """Paths with 0-3 folders, with and without `..` and `.`, forward and back slashes, mixed case.
    `kind` picks the last name: a data file (found once, found twice, or not at all), a log, or a folder."""
    rng = random.Random(f"{seed}{kind}")
    lasts = {"use": ["x.dta", "wave.dta", "nope.dta"], "save": ["copy.dta"], "log": ["m.log"], "cd": [None]}[kind]
    seen = []
    shapes = list(itertools.product(range(4), (False, True), ("back", "fwd", "mixed"), CASES))
    while len(seen) < count:
        depth, dots, slash, case = rng.choice(shapes)
        last = rng.choice(lasts)
        parts = [rng.choice(NAMES) for _ in range(depth)]
        if dots and parts:
            parts.insert(rng.randrange(len(parts) + 1), rng.choice(["..", "..", "."]))
        elif dots:
            parts = [".."]
        if last is None:
            if not parts:
                parts = [rng.choice(NAMES)]
        else:
            parts.append(last)
        parts = [p if case == "same" or p in ("..", ".") else p.upper() if case == "upper" else p.title()
                 for p in parts]
        if slash == "back":
            seps = ["\\"] * len(parts)
        elif slash == "fwd":
            seps = ["/"] * len(parts)
        else:
            seps = [rng.choice("\\/") for _ in parts]
        # the root separator: one `\`, now and then followed by `/`
        head = rng.choice(["\\", "\\", "\\/"])
        path = head + "".join(p + s for p, s in zip(parts, seps))[:-1]
        if path not in seen:
            seen.append(path)
    return seen + (["\\", "\\/"] if kind == "cd" else [])


def lines_for(kind, path):
    if kind == "use":
        return [f'use "{path}"', "display signal"]
    if kind == "save":
        return ["set obs 1", "gen signal = 5", f'save "{path}"']
    if kind == "log":
        return [f'log using "{path}", text replace', "display 7", "log close"]
    return [f'cd "{path}"', "pwd"]


def observe(root, lines, given, capsys):
    """The result as the person sees it, with the given path and the tree's own path blanked out."""
    rc = run(root, lines)
    transcript, stderr = capsys.readouterr()
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}
    for name in files:  # clocks differ between the two runs; so do the tree's name and the path as given
        data = re.sub(rb"\x11\d\d \w{3} \d{4} \d\d:\d\d", b"<T>", files[name])
        data = re.sub(rb"(opened|closed) on: .*", rb"\1 on: <T>", data)
        files[name] = data.replace(given.encode(), b"<P>").replace(str(root).encode(), b"<R>")
    def clean(text):
        text = re.sub(r"(opened|closed) on: .*", r"\1 on: <T>", text)
        text = re.sub(r"author directory .*? has", "author directory <D> has", text)
        return text.replace(given, "<P>").replace(str(root), "<R>")
    return rc, clean(transcript), clean(stderr), files


@pytest.mark.parametrize("kind", ["use", "save", "log", "cd"])
def test_a_root_path_behaves_as_the_same_path_with_a_drive(tmp_path, capsys, kind):
    outcomes = set()
    for index, path in enumerate(generated_paths(kind)):
        roots = []
        for label, given in (("root", path), ("drive", "C:" + path)):
            root = make_tree(tmp_path / f"{kind}{index}{label}" / "package")
            capsys.readouterr()
            roots.append(observe(root, lines_for(kind, given), given, capsys))
        (r_rc, r_tr, r_err, r_files), (d_rc, d_tr, d_err, d_files) = roots
        assert (r_rc, r_tr, r_files) == (d_rc, d_tr, d_files), path
        # the stderr lines show the path, and a refused write its folder, as given; they agree once those are blanked
        assert r_err == d_err, path
        outcomes.add((r_rc, "->" in r_err))
        shutil.rmtree(tmp_path / f"{kind}{index}root")
        shutil.rmtree(tmp_path / f"{kind}{index}drive")
    # the sample reaches both an accepted and a refused path, for every command
    assert {rc for rc, _ in outcomes} >= {0, 1} or kind == "cd"
    assert (0, True) in outcomes
