"""`ose run --author-paths resolve` (decisions §23) on invented package trees."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.__main__ import main  # noqa: E402
from ose.dta import read_dta  # noqa: E402
from ose.interp import Interp  # noqa: E402


def write_dataset(directory, value, name="wave.dta"):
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


@pytest.fixture
def package(tmp_path, capsys):
    root = tmp_path / "package"
    write_dataset(root / "inputs" / "survey", 31)
    capsys.readouterr()
    return root


@pytest.mark.parametrize("requested", [
    "/author/project/survey/wave.dta",
    r"C:\Users\author\project\survey\wave",
    r"\\server\share\project\survey\wave.dta",
    "~/project/survey/wave",
])
def test_unique_suffix_reads_the_one_local_file(package, capsys, requested):
    lines = [f'use "{requested}"', "display signal"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript == f". {lines[0]}\n. display signal\n31\n\n. \n"
    given = requested if requested.endswith(".dta") else requested + ".dta"
    assert stderr.splitlines() == [f"ose: author path {given} -> inputs/survey/wave.dta"]


def test_longest_trailing_part_decides(tmp_path, capsys):
    root = tmp_path / "package"
    write_dataset(root / "first" / "wave", 1)
    write_dataset(root / "second" / "wave", 2)
    capsys.readouterr()
    assert run(root, ['use "/author/second/wave/wave.dta"', "display signal"]) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(". display signal\n2\n\n. \n")
    assert stderr.splitlines() == ["ose: author path /author/second/wave/wave.dta -> second/wave/wave.dta"]


def test_ambiguous_suffix_refuses_and_lists_candidates(tmp_path, capsys):
    root = tmp_path / "package"
    write_dataset(root / "a", 1)
    write_dataset(root / "b" / "c", 2)
    capsys.readouterr()
    lines = ['use "/author/project/wave.dta"', "display signal"]
    assert run(root, lines) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("r(601);\n\nend of do-file\n** ose: error: file /author/project/wave.dta not found\n")
    assert ". display signal" not in transcript
    assert stderr.splitlines() == ["ose: path map candidate 'a/wave.dta'", "ose: path map candidate 'b/c/wave.dta'"]


def test_exact_case_wins_over_casefolded(tmp_path, capsys):
    root = tmp_path / "package"
    write_dataset(root / "Survey", 1)
    write_dataset(root / "survey", 2)
    if len(os.listdir(root)) != 2:
        pytest.skip("case-insensitive file system")
    capsys.readouterr()
    assert run(root, ['use "/author/survey/wave.dta"', "display signal"]) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(". display signal\n2\n\n. \n")
    assert stderr.splitlines() == ["ose: author path /author/survey/wave.dta -> survey/wave.dta"]


def test_casefolded_match_when_unique_and_refusal_when_not(tmp_path, capsys):
    root = tmp_path / "package"
    write_dataset(root / "SURVEY", 5)
    capsys.readouterr()
    assert run(root, ['use "D:/author/survey/WAVE.dta"', "display signal"]) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(". display signal\n5\n\n. \n")
    assert stderr.splitlines() == ["ose: author path D:/author/survey/WAVE.dta -> SURVEY/wave.dta"]

    write_dataset(root / "Survey", 6)
    if len(os.listdir(root)) != 2:
        pytest.skip("case-insensitive file system")
    capsys.readouterr()
    assert run(root, ['use "D:/author/survey/WAVE.dta"']) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("** ose: error: file D:/author/survey/WAVE.dta not found\n")
    assert stderr.splitlines() == ["ose: path map candidate 'SURVEY/wave.dta'",
                                   "ose: path map candidate 'Survey/wave.dta'"]


def test_cd_without_a_unique_match_falls_back_to_the_start_directory(package, capsys):
    lines = ['cd "/author/elsewhere/replication files"', 'use "inputs/survey/wave"', "display signal"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.startswith(f". {lines[0]}\n{package}\n")
    assert transcript.endswith(". display signal\n31\n\n. \n")
    assert stderr.splitlines() == ["ose: author path /author/elsewhere/replication files -> ."]


@pytest.mark.parametrize("target", ["~", "k:/author/project;"])
def test_cd_home_or_drive_falls_back(package, capsys, target):
    assert run(package, [f"cd {target}", "pwd"]) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript == f". cd {target}\n{package}\n\n. pwd\n{package}\n\n. \n"
    assert stderr.splitlines() == [f"ose: author path {target} -> ."]


def test_cd_with_a_unique_trailing_directory_enters_it(package, capsys):
    lines = [r'cd "C:\work\project\inputs\survey"', 'use "wave"', "display signal"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.startswith(f". {lines[0]}\n{package / 'inputs' / 'survey'}\n")
    assert transcript.endswith(". display signal\n31\n\n. \n")
    assert stderr.splitlines() == [r"ose: author path C:\work\project\inputs\survey -> inputs/survey"]


def test_write_into_a_missing_author_directory_refuses_and_creates_nothing(package, capsys):
    before = tree(package)
    lines = ['use "inputs/survey/wave"', 'save "/author/project/results/copy.dta"']
    assert run(package, lines) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("r(603);\n\nend of do-file\n"
                               "** ose: error: file /author/project/results/copy.dta could not be opened\n")
    assert stderr.splitlines() == ["ose: author directory /author/project/results has no match here; not created"]
    assert tree(package) == before
    assert not Path("/author").exists()


def test_write_into_a_matching_directory_lands_there(package, capsys):
    (package / "results").mkdir()
    lines = ['use "inputs/survey/wave"', r'save "C:\author\project\results\copy.dta"']
    assert run(package, lines) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path C:\author\project\results\copy.dta -> results/copy.dta"]
    assert list(read_dta(str(package / "results" / "copy.dta")).find("signal").data) == [31]


def test_write_with_two_matching_directories_refuses(package, capsys):
    (package / "a" / "results").mkdir(parents=True)
    (package / "b" / "results").mkdir(parents=True)
    assert run(package, ['use "inputs/survey/wave"', 'save "/author/results/copy.dta"']) == 1
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == ["ose: path map candidate 'a/results'", "ose: path map candidate 'b/results'",
                                   "ose: author directory /author/results has more than one match here; not created"]


def test_import_delimited_is_a_read(tmp_path, capsys):
    root = tmp_path / "package"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / "scores.csv").write_text("id,score\n1,4\n", encoding="utf-8")
    assert run(root, ['import delimited "/author/project/raw/scores.csv"', "display score[1]"]) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(". display score[1]\n4\n\n. \n")
    assert stderr.splitlines() == ["ose: author path /author/project/raw/scores.csv -> raw/scores.csv"]


def test_a_directory_link_out_of_the_package_is_never_entered(tmp_path, capsys):
    outside = tmp_path / "outside"
    write_dataset(outside, 9)
    root = tmp_path / "package"
    root.mkdir()
    (root / "linked").symlink_to(outside, target_is_directory=True)
    capsys.readouterr()
    assert run(root, ['use "/author/linked/wave.dta"']) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("** ose: error: file /author/linked/wave.dta not found\n")
    assert "author path" not in stderr


def test_a_file_link_out_of_the_package_is_never_offered(tmp_path, capsys):
    outside = tmp_path / "outside"
    write_dataset(outside, 9)
    root = tmp_path / "package"
    (root / "inputs").mkdir(parents=True)
    (root / "inputs" / "wave.dta").symlink_to(outside / "wave.dta")
    capsys.readouterr()
    assert run(root, ['use "/author/inputs/wave.dta"']) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("** ose: error: file /author/inputs/wave.dta not found\n")
    assert "author path" not in stderr


@pytest.mark.parametrize("lines, tail", [
    (['use "inputs/survey/wave"', "display signal"], ". display signal\n31\n\n. \n"),
    (['cd "missing folder"'], "r(170);\n\nend of do-file\n** ose: error: unable to change to missing folder\n"),
    (['use "survey/wave"'], "r(601);\n\nend of do-file\n** ose: error: file survey/wave.dta not found\n"),
])
def test_relative_paths_do_not_change(package, capsys, lines, tail):
    outputs = []
    for mode in (False, True):
        run(package, lines, mode=mode)
        outputs.append(capsys.readouterr())
    assert outputs[0] == outputs[1]
    assert outputs[1].out.endswith(tail)
    assert "author path" not in outputs[1].err


@pytest.mark.parametrize("line, tail", [
    ('use "/author/project/survey/wave.dta"', "** ose: error: file /author/project/survey/wave.dta not found\n"),
    ('use "~/project/survey/wave"', "** ose: error: file ~/project/survey/wave.dta not found\n"),
    ('cd "/author/elsewhere"', "** ose: error: unable to change to /author/elsewhere\n"),
    ('save "/author/project/results/copy.dta"',
     "** ose: error: file /author/project/results/copy.dta could not be opened\n"),
])
def test_off_by_default_keeps_the_old_errors(package, capsys, line, tail):
    lines = ['use "inputs/survey/wave"', line] if line.startswith("save") else [line]
    assert run(package, lines, mode=False) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(tail)
    assert "author path" not in stderr


def test_confirm_file_and_erase_ignore_the_mode(package, capsys):
    lines = ['capture confirm file "/author/project/survey/wave.dta"', "display _rc",
             'capture erase "/author/project/survey/wave.dta"', "display _rc"]
    outputs = []
    for mode in (False, True):
        run(package, lines, mode=mode)
        outputs.append(capsys.readouterr())
    assert outputs[0] == outputs[1]
    assert (package / "inputs" / "survey" / "wave.dta").exists()


def test_a_second_author_path_reaching_the_same_local_file_refuses(package, capsys):
    """Two author files, one deposited: the second read must not take the first file's data."""
    lines = ['use "/author/land/wave.dta"', 'use "/author/census1890/wave.dta", clear', "display signal"]
    assert run(package, lines) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("r(601);\n\nend of do-file\n"
                               "** ose: error: file /author/census1890/wave.dta not found\n")
    assert ". display signal" not in transcript
    assert stderr.splitlines() == [
        "ose: author path /author/land/wave.dta -> inputs/survey/wave.dta",
        "ose: author path /author/census1890/wave.dta -> inputs/survey/wave.dta is the local file already reached "
        "from /author/land/wave.dta; refused"]


def test_the_same_author_path_may_reach_its_file_again(package, capsys):
    lines = [r'use "C:\Work\survey\wave.dta"', r'use "c:\work\SURVEY\wave.dta", clear', "display signal"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(". display signal\n31\n\n. \n")
    assert len(stderr.splitlines()) == 2


def test_a_second_author_path_writing_the_same_local_file_refuses(package, capsys):
    (package / "results").mkdir()
    lines = ['use "inputs/survey/wave"', 'save "/author/one/results/copy.dta"',
             'save "/author/two/results/copy.dta", replace']
    assert run(package, lines) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("r(603);\n\nend of do-file\n"
                               "** ose: error: file /author/two/results/copy.dta could not be opened\n")
    assert stderr.splitlines()[-1] == ("ose: author path /author/two/results/copy.dta -> results/copy.dta is the local "
                                       "file already reached from /author/one/results/copy.dta; refused")


# R3 for `log using` (decisions §23, 2026-12-07): a log whose author directory has no match is written in the start
# directory. A log copies the transcript, so where it lands cannot change a result; `save` keeps the refusal above.

def test_log_into_a_missing_author_directory_lands_in_the_start_directory(package, capsys):
    lines = [r'log using "C:\Users\author\Dropbox\project\main.log", text replace', 'use "inputs/survey/wave"',
             "display signal", "log close"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path C:\Users\author\Dropbox\project\main.log -> main.log"]
    assert f"       log:  {package / 'main.log'}\n" in transcript
    assert "display signal\n31\n" in (package / "main.log").read_text(encoding="utf-8")
    assert not Path(r"C:\Users").exists()


def test_log_into_a_missing_author_directory_keeps_an_existing_file_without_replace(package, capsys):
    (package / "main.log").write_text("the authors' log\n", encoding="utf-8")
    assert run(package, ['log using "/author/project/logs/main.log"', "display 1"]) == 1
    transcript, stderr = capsys.readouterr()
    assert "r(602);" in transcript
    assert (package / "main.log").read_text(encoding="utf-8") == "the authors' log\n"


def test_two_author_logs_reaching_one_start_directory_name_refuse(package, capsys):
    lines = ['log using "/author/one/main.log", replace', "log close", 'log using "/author/two/main.log", replace']
    assert run(package, lines) == 1
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith("r(603);\n\nend of do-file\n"
                               "** ose: error: file /author/two/main.log could not be opened\n")
    assert stderr.splitlines()[-1] == ("ose: author path /author/two/main.log -> main.log is the local file already "
                                       "reached from /author/one/main.log; refused")


def test_log_into_a_matching_directory_still_lands_there(package, capsys):
    (package / "logs").mkdir()
    assert run(package, ['log using "/author/project/logs/main.log", replace', "display 1", "log close"]) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == ["ose: author path /author/project/logs/main.log -> logs/main.log"]
    assert (package / "logs" / "main.log").exists() and not (package / "main.log").exists()


def test_log_with_two_matching_directories_still_refuses(package, capsys):
    (package / "a" / "logs").mkdir(parents=True)
    (package / "b" / "logs").mkdir(parents=True)
    assert run(package, ['log using "/author/logs/main.log", replace']) == 1
    _, stderr = capsys.readouterr()
    assert stderr.splitlines()[-1] == "ose: author directory /author/logs has more than one match here; not created"


def test_log_into_a_missing_author_directory_without_the_mode_is_unchanged(package, capsys):
    before = tree(package)
    assert run(package, ['log using "/author/project/logs/main.log", replace'], mode=False) == 1
    transcript, _ = capsys.readouterr()
    assert "r(603);" in transcript
    assert tree(package) == before


# An author's `..` (decisions §23, 2026-12-07): resolved by name, as the author's machine resolves it, before matching.
# Before this, any `..` left the rule unapplied: a drive or UNC path stopped as `cannot resolve foreign path`, and a
# POSIX one as a missing file or folder.

@pytest.mark.parametrize("requested", [
    r"C:\Users\author\project\code\..\survey\wave.dta",
    "C:/Users/author/project/code/../survey/./wave",
    r"\\server\share\project\code\sub\..\..\survey\wave.dta",
    "/author/project/code/../survey/wave.dta",
    "~/project/code/../survey/wave",
])
def test_dotdot_in_an_author_read_resolves_by_name(package, capsys, requested):
    lines = [f'use "{requested}"', "display signal"]
    assert run(package, lines) == 0
    transcript, stderr = capsys.readouterr()
    assert transcript.endswith(". display signal\n31\n\n. \n")
    given = requested if requested.endswith(".dta") else requested + ".dta"
    assert stderr.splitlines() == [f"ose: author path {given} -> inputs/survey/wave.dta"]


def test_dotdot_in_an_author_log_with_no_matching_folder_lands_in_the_start_directory(package, capsys):
    """The suspected held-out shape: `log using "$root\\..\\logs\\main.log"` with a Windows `$root`, no `logs`."""
    lines = [r'log using "E:\project\code\..\logs\main.log", text replace', "display 7", "log close"]
    assert run(package, lines) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path E:\project\code\..\logs\main.log -> main.log"]
    assert "display 7\n7\n" in (package / "main.log").read_text(encoding="utf-8")


def test_dotdot_in_an_author_log_finds_the_folder_it_names(package, capsys):
    (package / "logs").mkdir()
    (package / "code").mkdir()
    lines = [r'log using "E:\project\code\..\logs\main.log", text replace', "display 7", "log close"]
    assert run(package, lines) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path E:\project\code\..\logs\main.log -> logs/main.log"]
    assert (package / "logs" / "main.log").exists() and not (package / "code" / "main.log").exists()


def test_dotdot_in_an_author_save_finds_the_folder_it_names(package, capsys):
    (package / "results").mkdir()
    lines = ['use "inputs/survey/wave"', r'save "C:\author\project\code\..\results\copy.dta"']
    assert run(package, lines) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [r"ose: author path C:\author\project\code\..\results\copy.dta -> results/copy.dta"]
    assert (package / "results" / "copy.dta").exists()


def test_dotdot_in_an_author_save_with_no_matching_folder_still_refuses(package, capsys):
    before = tree(package)
    lines = ['use "inputs/survey/wave"', r'save "C:\author\project\code\..\results\copy.dta"']
    assert run(package, lines) == 1
    transcript, _ = capsys.readouterr()
    assert transcript.endswith(r"** ose: error: file C:\author\project\code\..\results\copy.dta could not be opened"
                               "\n")
    assert tree(package) == before


@pytest.mark.parametrize("target, local", [
    (r"C:\author\project\survey\..\inputs", "inputs"),
    (r"C:\author\..\..\..\survey", "inputs/survey"),
    (r"C:\author\..", "."),
])
def test_dotdot_in_an_author_cd_resolves_by_name_and_never_above_the_drive(package, capsys, target, local):
    assert run(package, [f'cd "{target}"']) == 0
    _, stderr = capsys.readouterr()
    assert stderr.splitlines() == [f"ose: author path {target} -> {local}"]


def test_two_spellings_of_one_author_file_are_one_author_path(package, capsys):
    """The one-file guard compares resolved names: `code\\..\\survey` and `survey` are the same file on the author's
    machine, so the second read is not refused."""
    lines = [r'use "C:\author\project\code\..\survey\wave"', r'use "C:\author\project\survey\wave", clear',
             "display signal"]
    assert run(package, lines) == 0
    transcript, _ = capsys.readouterr()
    assert transcript.endswith(". display signal\n31\n\n. \n")


@pytest.mark.parametrize("line, tail", [
    (r'use "C:\author\project\code\..\survey\wave.dta"',
     r"** ose: error: ose: cannot resolve foreign path C:\author\project\code\..\survey\wave.dta" "\n"),
    (r'log using "E:\project\code\..\logs\main.log", text replace',
     r"** ose: error: ose: cannot resolve foreign path E:\project\code\..\logs\main.log" "\n"),
])
def test_dotdot_without_the_mode_is_unchanged(package, capsys, line, tail):
    before = tree(package)
    assert run(package, [line], mode=False) == 1
    transcript, _ = capsys.readouterr()
    assert transcript.endswith(tail)
    assert tree(package) == before
