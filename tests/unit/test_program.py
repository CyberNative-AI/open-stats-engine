import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def session(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)

    def run(script):
        path = tmp_path / "test.do"
        path.write_text(script)
        it.run_file(path)
        return out.getvalue().splitlines()

    return it, run


def test_programs_have_local_frames_and_share_globals(session):
    it, run = session
    lines = run("""global color atlas
local person caller
program define show_words
    args first second third
    display "| `first'|`second'|`third'|`person'|$color"
    local person callee
    global color changed
end
program relay
    args word
    show_words "`word'" extra third fourth
    display "| `word'|`person'|$color"
end
show_words "two words"
relay one
display "| `person'|$color"
""")
    assert [line for line in lines if line.startswith("|")] == [
        "| two words||||atlas",
        "| one|extra|third||changed",
        "| one||changed",
        "| caller|changed",
    ]
    assert it.frames == [{"person": "caller"}]
    begin = lines.index('. show_words "two words"')
    assert lines[begin + 1:begin + 3] == ["| two words||||atlas", ""]
    assert lines[lines.index(". relay one") + 1] == "| one|extra|third||changed"


def test_numbered_and_raw_arguments(session):
    it, run = session
    lines = run("""program inspect_words
    global allwords `"`0'"'
    display "|`1'|`2'|`3'"
end
inspect_words "two words" `"three four five"'
""")
    assert "|two words|three four five|" in lines
    assert it.globals["allwords"] == '"two words" `"three four five"\''


def test_drop_and_redefine(session):
    it, run = session
    lines = run("""program dispatch_message
    display "before"
end
dispatch_message
capture program drop dispatch_message
display _rc
program define dispatch_message
    display "after"
end
dispatch_message
program drop dispatch_message
""")
    assert [line for line in lines if line in ("before", "0", "after")] == ["before", "0", "after"]
    assert "dispatch_message" not in it.programs


def test_captured_undefined_drop_is_silent(session):
    _, run = session
    assert run("capture program drop absent\ndisplay c(linesize)") == [
        ". capture program drop absent", "", ". display c(linesize)", "79", "",
    ]


@pytest.mark.parametrize("value", ["_rc", "c(rc)"])
def test_unwitnessed_drop_rc_refuses(session, value):
    _, run = session
    with pytest.raises(Unsupported, match="return code of a captured drop"):
        run(f"capture program drop absent\ndisplay {value}")


def test_next_capture_replaces_the_unknown_rc(session):
    _, run = session
    assert "0" in run("capture program drop absent\ncapture display 1\ndisplay _rc")


@pytest.mark.parametrize("name", ["display", "di", "quietly", "quie", "foreach", "args", "syntax", "ereturn"])
def test_reserved_names_refuse(session, name):
    _, run = session
    with pytest.raises(Unsupported, match="reserved"):
        run(f"program define {name}\nend")


@pytest.mark.parametrize("script, reason", [
    ("program drop absent", "uncaptured drop"),
    ("program define title\nend\nprogram title\nend", "redefinition"),
    ("program title, rclass\nend", "program definition other"),
    ("program list", "program command other"),
    ("program title\nprogram other\nend\nend", "nested program"),
    ("program title\ndisplay 1", "without end"),
    ("#delimit ;\nprogram title;\nend;", "semicolon delimiter"),
    ("args one two", "args outside"),
    ("program title\ntitle\nend\ntitle", "recursive program"),
    ('program title\nend\ntitle "unterminated', "unsupported quoting"),
])
def test_unwitnessed_forms_refuse(session, script, reason):
    _, run = session
    with pytest.raises(Unsupported, match=reason):
        run(script)


@pytest.mark.parametrize("command", ["version 18", "ver 18", "exit", "syntax anything",
                                     "return list", "ereturn list", "tokenize word"])
def test_unimplemented_body_command_refuses_when_called(session, command):
    it, run = session
    run(f"program title\n{command}\nend")
    with pytest.raises(Unsupported):
        run("title")
    assert len(it.frames) == 1
    assert it.program_calls == []


def test_call_cleans_up_after_a_captured_runtime_error(session):
    it, run = session
    lines = run("""program print_field
    display nonexistent
end
capture print_field
display _rc
""")
    assert "111" in lines
    assert len(it.frames) == 1
    assert it.program_calls == []


def test_clear_all_removes_definitions(session):
    it, run = session
    run("program title\nend\nclear all")
    assert it.programs == {}


def test_program_definition_echoes_but_does_not_run_its_body(session):
    _, run = session
    assert run("program title\nargs word\n\n// statement\ndisplay 42\nend") == [
        ". program title", "  1. args word", "  2. ", ". // statement", ". display 42", "  3. end", "",
    ]


def test_loop_blank_then_comments_then_code(session):
    _, run = session
    lines = run("foreach item in one {\n\n// statement\n* note\ndisplay 42\n}")
    assert lines[:6] == [
        ". foreach item in one {", "  2. ", ". // statement", ". * note", ". display 42", "  3. }",
    ]
    assert lines[6:] == ["42"]


def test_block_comment_keeps_the_following_loop_line_numbered(session):
    _, run = session
    lines = run("foreach item in one {\n/* explanation */\ndisplay 42\n}")
    assert lines[1:4] == ["  2. /* explanation */", "  3. display 42", "  4. }"]


def test_delimited_loop_comment_keeps_the_following_line_numbered(session):
    _, run = session
    lines = run("#delimit ;\nforeach item in one {;\n* comment;\ndisplay 42;\n};")
    assert lines[2:5] == ["  2. * comment;", "  3. display 42;", "  4. };"]
