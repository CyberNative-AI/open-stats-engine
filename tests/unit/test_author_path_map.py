"""CLI path maps against datasets generated for the tests."""
import shlex
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.__main__ import main  # noqa: E402
from ose.errors import StataError  # noqa: E402
from ose.dta import read_dta  # noqa: E402
from ose.interp import Interp  # noqa: E402


def write_dataset(directory, value):
    directory.mkdir(parents=True)
    it = Interp(cwd=str(directory))
    it.exec_line("set obs 1")
    it.exec_line(f"gen signal = {value}")
    it.exec_line("save Slate.dta")


def run(tmp_path, lines, *bindings):
    dofile = tmp_path / "replicate.do"
    dofile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = ["run", str(dofile), "--cwd", str(tmp_path), "--linesize", "255"]
    for binding in bindings:
        args.extend(["--path-map", binding])
    return main(args)


def test_quoted_c_pwd_follows_mapped_cd(tmp_path, capsys):
    work = tmp_path / "work"
    work.mkdir()
    lines = [
        'cd "/author/project"',
        "local evaluated = c(pwd)",
        "local quoted \"`c(pwd)'\"",
        "local same = \"`quoted'\" == \"`evaluated'\"",
        "display `same'",
    ]
    assert run(tmp_path, lines, "/author/project=work") == 0
    transcript = capsys.readouterr().out
    assert f". {lines[0]}\n{work}\n" in transcript
    assert f". {lines[-1]}\n1\n" in transcript


def test_quoted_c_pwd_builds_paths_with_spaces(tmp_path, capsys):
    project = tmp_path / "replication package"
    write_dataset(project / "input data", 31)
    capsys.readouterr()
    lines = [
        "global root \"`c(pwd)'\"",
        'use "${root}/input data/Slate.dta"',
        'save "${root}/copied data.dta"',
    ]
    assert run(project, lines) == 0
    copied = read_dta(str(project / "copied data.dta"))
    assert list(copied.find("signal").data) == [31]


@pytest.mark.parametrize(("author", "requested"), [
    ("/author/project/", "/author/project/Data/Slate.dta"),
    (r"Q:\author\project", r"q:/author\project/Data\Slate.dta"),
    (r"\\shared\drive\project", "//shared/drive/project/Data/Slate.dta"),
])
def test_map_reads_and_keeps_echo(tmp_path, capsys, author, requested):
    write_dataset(tmp_path / "data", 31)
    capsys.readouterr()

    lines = [f'use "{requested}"', "display signal"]
    assert run(tmp_path, lines, f"{author}=.") == 0
    transcript, stderr = capsys.readouterr()
    assert transcript == f". {lines[0]}\n. display signal\n31\n\n. \n"
    assert stderr.splitlines() == [f"ose: path map {author!r} -> {str(tmp_path)!r}"]


def test_longest_map_is_fixed_to_initial_cwd(tmp_path, capsys):
    write_dataset(tmp_path / "package inputs", 31)
    write_dataset(tmp_path / "fallback" / "data", 82)
    capsys.readouterr()
    lines = [
        'cd "/author/project/data"',
        'use "/author/project/data/Slate.dta"',
        "display signal",
        'mkdir "/author/project/results"',
        'save "/author/project/results/Run.dta"',
        'log using "/author/project/results/Run.log", text',
        "display signal",
        "log close",
    ]
    assert run(tmp_path, lines, "/author/project/data=package inputs",
               f"/author/project={tmp_path / 'fallback'}") == 0
    transcript, stderr = capsys.readouterr()
    assert [line for line in transcript.splitlines() if line.startswith(". ") and line != ". "] == [
        f". {line}" for line in lines
    ]
    assert transcript.splitlines().count("31") == 2
    assert "ose: path map" not in transcript
    assert len(stderr.splitlines()) == 2
    output = tmp_path / "fallback" / "results"
    assert list(read_dta(str(output / "Run.dta")).find("signal").data) == [31]
    assert "\n31\n" in (output / "Run.log").read_text(encoding="utf-8")


def test_implicit_save_uses_the_already_resolved_filename(tmp_path, capsys):
    author = tmp_path / "author"
    local = author / "copy"
    write_dataset(local, 31)
    capsys.readouterr()
    lines = [f'use "{author.as_posix()}/Slate.dta"', "replace signal = 42", "save, replace"]
    assert run(tmp_path, lines, f"{author.as_posix()}={local}") == 0
    assert list(read_dta(str(local / "Slate.dta")).find("signal").data) == [42]


def test_similar_prefix_misses_even_with_same_named_local_file(tmp_path, capsys):
    write_dataset(tmp_path / "data", 31)
    capsys.readouterr()
    requested = "/invented/author-run-old/data/Slate.dta"
    mapping = "/invented/author-run=."
    assert run(tmp_path, [f'use "{requested}"'], mapping) == 1
    stdout, stderr = capsys.readouterr()
    assert f"file {requested} not found" in stdout
    assert stderr.splitlines()[-1] == "ose: to bind this directory, rerun with --path-map '/invented/author-run-old=.'"
    assert run(tmp_path, ['use "data/Slate.dta"', "display signal"], mapping) == 0
    assert "\n31\n" in capsys.readouterr().out


def test_map_refuses_suffixes_outside_destination(tmp_path, capsys):
    package = tmp_path / "package"
    package.mkdir()
    write_dataset(tmp_path / "other", 31)
    (package / "Linked").symlink_to(tmp_path / "other", target_is_directory=True)
    capsys.readouterr()

    lines = [
        'capture use "/author/project/../other/Slate.dta"',
        "display _rc",
        'capture use "/author/project/linked/Slate.dta"',
        "display _rc",
        "set obs 1",
        "gen signal = 42",
        'capture save "/author/project/Linked/Copy.dta"',
        "display _rc",
    ]
    assert run(tmp_path, lines, "/author/project=package") == 0
    assert capsys.readouterr().out.splitlines().count("603") == 3
    assert not (tmp_path / "other" / "Copy.dta").exists()


@pytest.mark.parametrize("bindings", [
    ("/author/project",),
    ("author/project=.",),
    ("/author/project=",),
    ("Q:/author/project=local", r"q:\author\project=other"),
])
def test_invalid_maps_fail_before_running(tmp_path, capsys, bindings):
    with pytest.raises(SystemExit) as error:
        run(tmp_path, ["display 99"], *bindings)
    assert error.value.code == 2
    stdout, stderr = capsys.readouterr()
    assert not stdout
    assert "--path-map" in stderr
    assert "ose: path map" not in stderr


def test_windows_prefix_ignores_case_posix_does_not(tmp_path, capsys):
    # Windows treats C:\Study and c:\STUDY as one directory; a POSIX host does not.
    write_dataset(tmp_path / "data", 31)
    capsys.readouterr()
    lines = ['use "c:/USERS/Invented/Study/data/Slate.dta"', "display signal"]
    assert run(tmp_path, lines, r"C:\Users\invented\study=.") == 0
    assert "\n31\n" in capsys.readouterr().out
    assert run(tmp_path, ['use "/Author/Project/data/Slate.dta"'], "/author/project=.") == 1
    assert "not found" in capsys.readouterr().out


def test_windows_prefixes_differing_only_in_case_conflict(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        run(tmp_path, ["display 99"], "Q:/Author/project=local", r"q:\author\PROJECT=other")
    assert error.value.code == 2
    assert "conflicting" in capsys.readouterr().err


def hinted_binding(stderr):
    prefix = "ose: to bind this directory, rerun with "
    assert stderr.startswith(prefix)
    assert len(stderr.splitlines()) == 1
    flag, binding = shlex.split(stderr.removeprefix(prefix))
    assert flag == "--path-map"
    return binding


def test_unique_hint_preserves_failure_and_loads_only_on_rerun(tmp_path, capsysbinary):
    write_dataset(tmp_path / "data", 31)
    write_dataset(tmp_path / "spare", 82)
    (tmp_path / "spare" / "Slate.dta").rename(tmp_path / "Slate.dta")
    capsysbinary.readouterr()
    dofile = tmp_path / "replicate.do"
    dofile.write_text('use "/invented/author-run/Data/Slate.dta"\ndisplay signal\n', encoding="utf-8")
    transcript = tmp_path / "transcript.log"
    args = ["run", str(dofile), "--cwd", str(tmp_path), "--transcript", str(transcript)]

    assert main(args) == 1
    stdout, stderr = capsysbinary.readouterr()
    assert stdout == b""
    assert transcript.read_bytes() == (
        b'. use "/invented/author-run/Data/Slate.dta"\n'
        b"file /invented/author-run/Data/Slate.dta not found\nr(601);\n\n"
        b"end of do-file\n"
        b"** ose: error: file /invented/author-run/Data/Slate.dta not found\n"
    )
    binding = hinted_binding(stderr.decode())
    assert binding == "/invented/author-run=."
    assert main([*args, "--path-map", binding]) == 0
    assert b"\n31\n" in transcript.read_bytes()


def test_ambiguous_longest_suffix_names_each_candidate(tmp_path, capsys):
    write_dataset(tmp_path / "DATA", 31)
    write_dataset(tmp_path / "Data", 82)
    capsys.readouterr()

    assert run(tmp_path, ['use "/invented/author-run/data/Slate.dta"']) == 1
    stdout, stderr = capsys.readouterr()
    assert "r(601);" in stdout
    assert stderr.splitlines() == [
        "ose: path map candidate 'DATA/Slate.dta'",
        "ose: path map candidate 'Data/Slate.dta'",
    ]


def test_case_collision_with_one_full_match_gives_a_runnable_binding(tmp_path, capsys):
    write_dataset(tmp_path / "Data's Files", 31)
    (tmp_path / "DATA'S FILES").mkdir()
    capsys.readouterr()
    lines = ['use "/invented/author-run/data\'s files/Slate.dta"', "display signal"]

    assert run(tmp_path, lines) == 1
    binding = hinted_binding(capsys.readouterr().err)
    assert binding == "/invented/author-run/data's files=Data's Files"
    assert run(tmp_path, lines, binding) == 0
    assert "\n31\n" in capsys.readouterr().out


@pytest.mark.parametrize(("author", "binding"), [
    (r"Q:\invented\author-run\inputs", "q:/invented/author-run=."),
    (r"\\invented\share\author-run\inputs", "//invented/share/author-run=."),
])
def test_cd_hint_uses_starting_cwd_after_cd(tmp_path, capsys, author, binding):
    (tmp_path / "elsewhere" / "inputs").mkdir(parents=True)
    write_dataset(tmp_path / "Inputs", 31)
    capsys.readouterr()
    lines = ['cd "elsewhere"', f'cd "{author}"', 'use "Slate.dta"', "display signal"]

    assert run(tmp_path, lines) == 1
    assert hinted_binding(capsys.readouterr().err) == binding
    assert run(tmp_path, lines, binding) == 0
    assert "\n31\n" in capsys.readouterr().out


def test_captured_failure_keeps_rc_and_browser_has_no_hint(tmp_path, capsys):
    write_dataset(tmp_path / "data", 31)
    capsys.readouterr()
    read = 'use "/invented/author-run/data/Slate.dta"'
    assert run(tmp_path, ["capture " + read, "display _rc"]) == 0
    stdout, stderr = capsys.readouterr()
    assert "\n601\n" in stdout
    assert hinted_binding(stderr) == "/invented/author-run=."

    it = Interp(cwd=str(tmp_path))
    with pytest.raises(StataError) as error:
        it.exec_line(read)
    assert error.value.rc == 601
    assert capsys.readouterr().err == ""


def test_writes_do_not_suggest_a_map_even_with_matching_paths(tmp_path, capsys):
    write_dataset(tmp_path / "data", 31)
    (tmp_path / "data" / "Run.log").touch()
    (tmp_path / "data" / "Run.svg").touch()
    capsys.readouterr()
    assert run(tmp_path, [
        'use "data/Slate.dta"',
        'histogram signal',
        'capture save "Q:/invented/author-run/data/Slate.dta"',
        'capture log using "Q:/invented/author-run/data/Run.log", text',
        'capture mkdir "Q:/invented/author-run/data"',
        'capture graph export "Q:/invented/author-run/data/Run.svg"',
    ]) == 0
    assert capsys.readouterr().err == ""


def test_suggestions_stay_inside_starting_directory(tmp_path, capsys):
    package = tmp_path / "package"
    package.mkdir()
    write_dataset(tmp_path / "outside", 31)
    (package / "Data").symlink_to(tmp_path / "outside", target_is_directory=True)
    capsys.readouterr()
    assert run(package, ['use "/invented/author-run/DATA/Slate.dta"']) == 1
    assert capsys.readouterr().err == ""


def test_exact_cd_map_is_declared_and_normalizes_quotes_and_spaces(tmp_path, capsys):
    destination = tmp_path / "edition"
    destination.mkdir()
    argument = "[choose the directory]"
    assert run(tmp_path, [f"cd {argument}"]) == 1
    assert "r(170);" in capsys.readouterr().out

    assert run(tmp_path, [f'cd "  {argument}  "', "pwd"], f'  "{argument}"  =edition') == 0
    stdout, stderr = capsys.readouterr()
    assert stdout.splitlines().count(str(destination)) == 2
    assert stdout.startswith(f'. cd "  {argument}  "')
    assert "ose: path map" in stderr


@pytest.mark.parametrize("requested", [
    "[choose the directory] old", "[choose the directory]/nested", "[choose another directory]",
    "[CHOOSE THE DIRECTORY]",
])
def test_exact_cd_map_does_not_match_prefixes_or_other_arguments(tmp_path, capsys, requested):
    (tmp_path / "nested").mkdir()
    assert run(tmp_path, [f'cd "{requested}"'], "[choose the directory]=.") == 1
    assert "r(170);" in capsys.readouterr().out


def test_exact_cd_map_does_not_apply_to_file_reads_or_directory_writes(tmp_path, capsys):
    write_dataset(tmp_path / "edition", 31)
    (tmp_path / "edition" / "Slate.dta").rename(tmp_path / "read here.dta")
    capsys.readouterr()
    assert run(tmp_path, ['use "read here.dta"', "display signal", 'mkdir "write here"'],
               "read here.dta=edition", "write here=edition") == 0
    assert "\n31\n" in capsys.readouterr().out
    assert (tmp_path / "write here").is_dir()


def test_exact_cd_map_conflicts_after_normalizing_the_argument(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        run(tmp_path, ["display 99"], "target location=.", '" target location "=elsewhere')
    assert error.value.code == 2
    assert "conflicting" in capsys.readouterr().err


def test_home_prefix_is_case_sensitive_and_longest_match_wins(tmp_path, capsys):
    write_dataset(tmp_path / "inputs", 31)
    write_dataset(tmp_path / "other" / "Project", 82)
    capsys.readouterr()
    assert run(tmp_path, ['u "~/Study/Project/Slate"', "display signal"],
               "~/Study=other", "~/Study/Project=inputs") == 0
    assert "\n31\n" in capsys.readouterr().out

    assert run(tmp_path, ['u "~/study/project/Slate"'], "~/Study/Project=inputs") == 1
    assert "r(601);" in capsys.readouterr().out
    assert run(tmp_path, ['u "/Study/Project/Slate"'], "~/Study/Project=inputs") == 1
    assert "r(601);" in capsys.readouterr().out


def test_unmapped_home_read_suggests_a_binding_but_does_not_read(tmp_path, capsys):
    write_dataset(tmp_path / "data", 31)
    capsys.readouterr()
    lines = ['u "~/invented/data/Slate"', "display signal"]
    assert run(tmp_path, lines) == 1
    stdout, stderr = capsys.readouterr()
    assert "file ~/invented/data/Slate.dta not found\nr(601);" in stdout
    assert hinted_binding(stderr) == "~/invented=."
    assert run(tmp_path, lines, hinted_binding(stderr)) == 0
    assert "\n31\n" in capsys.readouterr().out


def test_unmapped_home_does_not_read_host_home_or_literal_tilde(tmp_path, capsys, monkeypatch):
    write_dataset(tmp_path / "host-home" / "invented", 31)
    write_dataset(tmp_path / "~" / "invented", 82)
    monkeypatch.setenv("HOME", str(tmp_path / "host-home"))
    capsys.readouterr()
    assert run(tmp_path, ['u "~/invented/Slate"']) == 1
    assert "r(601);" in capsys.readouterr().out


def test_named_home_prefix_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        run(tmp_path, ["display 99"], "~author/project=.")
    assert error.value.code == 2
    assert capsys.readouterr().out == ""


def test_missing_mapped_read_names_both_paths_and_stops(tmp_path, capsys):
    write_dataset(tmp_path / "inputs", 31)
    write_dataset(tmp_path / "broad" / "project" / "prior", 82)
    capsys.readouterr()
    source = "~/invented/project/prior/Slate.dta"
    lines = ['u "inputs/Slate"', f'merge 1:1 signal using "{source}"', "display 99"]
    assert run(tmp_path, lines, "~/invented=broad", "~/invented/project=inputs") == 1
    stdout, stderr = capsys.readouterr()
    assert f"file {source} not found (mapped to inputs/prior/Slate.dta)\nr(601);" in stdout
    assert "display 99" not in stdout
    assert "rerun with" not in stderr
