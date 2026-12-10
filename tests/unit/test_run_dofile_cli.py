"""Entry-script lookup through the CLI."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

ENGINE = Path(__file__).resolve().parents[2] / "engine"


def _run(args, cwd):
    env = {**os.environ, "PYTHONPATH": str(ENGINE), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-m", "ose", "run", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data folder"
    d.mkdir()
    (d / "example.do").write_text("display 42\n", encoding="utf-8")
    return d


@pytest.mark.parametrize("use_transcript", [False, True])
def test_missing_dofile_names_shell_lookup_path(tmp_path, data_dir, use_transcript):
    # The do-file sits in --cwd, but a relative script path starts in the shell directory, never in --cwd.
    transcript = tmp_path / "run.log"
    args = ["example.do", "--cwd", str(data_dir)] + (["--transcript", str(transcript)] if use_transcript else [])
    result = _run(args, tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stderr == ""
    output = transcript.read_text(encoding="utf-8") if use_transcript else result.stdout
    if use_transcript:
        assert result.stdout == ""
    (stop_line,) = output.splitlines()
    assert stop_line.startswith(f'** ose: error: do-file "{tmp_path / "example.do"}" not found.')
    assert "--cwd only sets where the do-file's own commands start" in stop_line


def test_directory_as_dofile_is_a_user_error(tmp_path, data_dir):
    result = _run([str(data_dir)], tmp_path)
    assert result.returncode == 1
    assert result.stdout.startswith(f'** ose: error: do-file "{data_dir}" not found.')


@pytest.mark.parametrize("script", ["relative", "absolute"])
@pytest.mark.parametrize("shell_in_data", [False, True])
def test_existing_dofile_runs_from_either_directory(tmp_path, data_dir, script, shell_in_data):
    shell = data_dir if shell_in_data else tmp_path
    path = str(data_dir / "example.do") if script == "absolute" else os.path.relpath(data_dir / "example.do", shell)
    result = _run([path, "--cwd", str(data_dir)], shell)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "42" in result.stdout and "** ose:" not in result.stdout
