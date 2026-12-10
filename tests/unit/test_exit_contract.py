"""io-contract with the held-out scorer: exit codes and the transcript's last line."""
import os
import subprocess
import sys

import pytest

ENGINE = os.path.join(os.path.dirname(__file__), "..", "..", "engine")


def _invoke(tmp_path, do, transcript, *options):
    args = [sys.executable, "-s", "-m", "ose", "run", str(do), "--cwd", str(tmp_path),
            "--transcript", str(transcript), *options]
    return subprocess.run(args, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=os.path.abspath(ENGINE)),
                          capture_output=True, text=True)


def _run(tmp_path, src):
    do = tmp_path / "t.do"
    do.write_text(src)
    tr = tmp_path / "t.log"
    p = _invoke(tmp_path, do, tr)
    return p.returncode, tr.read_text().rstrip("\n").split("\n")[-1]


def test_clean_run(tmp_path):
    assert _run(tmp_path, "display 1\n")[0] == 0


@pytest.mark.parametrize("alias", ["relative", "symlink", "hardlink"])
def test_transcript_cannot_replace_input(tmp_path, alias):
    do = tmp_path / "source.do"
    source = b"display 73\n"
    do.write_bytes(source)
    destination = tmp_path / "alias.log"
    if alias == "relative":
        destination = do.name
    elif alias == "symlink":
        destination.symlink_to(do.name)
    else:
        os.link(do, destination)

    result = _invoke(tmp_path, do, destination)

    assert result.returncode == 2
    assert "--transcript must name a different file" in result.stderr
    assert do.read_bytes() == source


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX directory search permissions")
def test_transcript_preserves_input_when_identity_lookup_is_denied(tmp_path):
    restricted = tmp_path / "restricted"
    restricted.mkdir()
    do = restricted / "source.do"
    source = b"display 73\n"
    do.write_bytes(source)
    transcript = tmp_path / "alias.log"
    os.link(do, transcript)

    restricted.chmod(0o600)
    try:
        try:
            do.stat()
        except PermissionError:
            result = _invoke(tmp_path, do, transcript)
        else:
            pytest.skip("directory search permission does not restrict this test process")
    finally:
        restricted.chmod(0o700)

    assert do.read_bytes() == source
    assert result.returncode == 2
    assert "cannot verify the input do-file for --transcript" in result.stderr


def test_missing_input_writes_error_to_separate_transcript(tmp_path):
    transcript = tmp_path / "out.log"
    transcript.write_bytes(b"previous output\n")

    result = _invoke(tmp_path, tmp_path / "missing.do", transcript)

    assert result.returncode == 1
    text = transcript.read_text()
    assert "previous output" not in text
    assert text.rstrip("\n").split("\n")[-1].startswith('** ose: error: do-file "')


def test_transcript_replaces_existing_separate_file(tmp_path):
    do = tmp_path / "source.do"
    do.write_text("display 73\n")
    transcript = tmp_path / "out.log"
    transcript.write_text("previous output\n" * 30)

    result = _invoke(tmp_path, do, transcript)
    assert result.returncode == 0
    assert transcript.read_text() == ". display 73\n73\n\n. \n"
    assert do.read_text() == "display 73\n"


def test_invalid_linesize_preserves_previous_transcript(tmp_path):
    do = tmp_path / "source.do"
    do.write_text("display 73\n")
    transcript = tmp_path / "out.log"
    transcript.write_text("previous output\n")

    result = _invoke(tmp_path, do, transcript, "--linesize", "39")

    assert result.returncode == 2
    assert "--linesize must be between 40 and 255" in result.stderr
    assert transcript.read_text() == "previous output\n"


def test_unsupported_not_swallowed_by_capture(tmp_path):
    code, last = _run(tmp_path, "capture frobnicate x\ndisplay 2\n")
    assert code == 2 and last == "** ose: unsupported: frobnicate"


@pytest.mark.parametrize("checkpoint", ["pause", "capture pause checkpoint here"])
def test_enabled_pause_stops_batch(tmp_path, checkpoint):
    code, last = _run(tmp_path, f"pause on\n{checkpoint}\ndisplay 2\n")
    assert code == 2 and last == "** ose: unsupported: pause"
    assert "pause requires keyboard input in batch mode" in (tmp_path / "t.log").read_text()


def test_shell_refused(tmp_path):
    code, last = _run(tmp_path, "!ls\n")
    assert code == 2 and last == "** ose: unsupported: shell"


def test_runtime_error(tmp_path):
    code, last = _run(tmp_path, "display x\n")
    assert code == 1 and last.startswith("** ose: error:")


def test_unbuilt_command_under_by_is_unsupported(tmp_path):
    # Witnessed in HNPXO1 08_table8: an unbuilt command under bysort stopped with r(199) and exit 1 before this fix.
    code, last = _run(tmp_path, "set obs 2\ngen g = 1\nbysort g: frobnicate x\n")
    assert code == 2 and last.startswith("** ose: unsupported:")


def test_unbuilt_estimator_option_is_unsupported(tmp_path):
    model = ("set obs 40\ngen f = mod(_n, 4)\ngen g = mod(floor((_n - 1)/4), 5)\n"
             "gen x = mod(_n*_n, 17)\ngen y = 3*x + mod(_n*_n*_n, 11)\n"
             "reghdfe y x, absorb(f g) cluster(f)")
    assert _run(tmp_path, model + "\n")[0] == 0
    code, last = _run(tmp_path, model + " noconstant\n")
    assert code == 2 and last.startswith("** ose: unsupported:")
