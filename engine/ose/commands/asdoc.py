"""Wrap logit and xtreg output in the asdoc log framing and save a plain RTF copy."""
import io
import os
import re
import tempfile
from contextlib import suppress
from pathlib import Path

from .. import missing as M
from ..errors import StataError, Unsupported
from ..interp import command
from ..rtf import escape
from ..syntax import _match, parse_options, split_top, unquote
from .core import path_of
from .data import plural

FLAGS = {"nested", "tzok", "reset", "append", "replace"}
ARGUMENTS = {"dec", "setstars", "fs", "font", "stat", "save", "title", "keep"}
COMMANDS = {"logit", "xtreg"}
# An `append` or `replace` written straight after a closing parenthesis. The open HWMZII log shows it only as
# `keep(...)append` under xtreg, where it appends and still prints the existing-file notice. Other shapes are
# not witnessed and are refused.
ADJACENT = {("xtreg", "keep", "append")}
RTF_HEADER = b"{\\rtf1\\ansi\\deff0{\\fonttbl{\\f0\\fmodern Courier New;}}\n\\f0\\fs20\n"
RTF_END = b"}\n"


def _destination(it, name):
    if not name or any(ord(char) < 32 for char in name):
        raise Unsupported("asdoc save() requires a file name")
    try:
        root = Path(it.cwd).resolve()
        path = Path(path_of(it, name, authored=False)).resolve()
        path.relative_to(root)
    except (StataError, ValueError):
        raise Unsupported("asdoc save() outside the working directory") from None
    except (OSError, RuntimeError) as exc:
        raise StataError(f"asdoc: cannot resolve {name}: {exc}", 603) from None
    return path


def _read_document(path, replace):
    try:
        if not path.exists():
            return False, RTF_HEADER
        if not path.is_file():
            raise StataError(f"asdoc: expected a regular document at {path.name}", 603)
        if replace:
            return True, RTF_HEADER
        contents = path.read_bytes()
    except OSError as exc:
        raise StataError(f"asdoc: cannot read {path.name}: {exc}", 603) from None
    if not contents.startswith(RTF_HEADER) or not contents.endswith(RTF_END):
        raise Unsupported("asdoc append to a document not written by this engine")
    return True, contents[:-len(RTF_END)]


def _save_document(path, document, output):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(document)
            stream.write(escape(output).encode("ascii"))
            stream.write(RTF_END)
        os.replace(temporary, path)
        temporary = None
    except OSError as exc:
        raise StataError(f"asdoc: cannot write {path.name}: {exc}", 603) from None
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _option_words(options):
    """Top-level option names in order, each with the name before it and whether whitespace separates them.

    The first option follows the comma, which counts as a separator."""
    s = options.strip()
    words, previous, i = [], None, 0
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        match = re.match(r"[A-Za-z_][A-Za-z0-9_.]*", s[i:])
        if not match:
            break
        name = match.group(0).lower()
        words.append((name, previous, i == 0 or s[i - 1].isspace()))
        previous, i = name, i + len(match.group(0))
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s) and s[i] == "(":
            i = _match(s, i) + 1
    return words


def _generated_note(it, model):
    """The `(N missing values generated)` line asdoc prints before an xtreg model.

    Inferred from the open HWMZII log: all 12 blocks print 10, with and without an `if` restriction, and the
    declared panel variable is the only variable in the data with 10 missing values. A panel with no missing
    values prints nothing, as `generate` does."""
    if model != "xtreg":
        return None
    declaration = it.ds.time_declaration
    if declaration is None or declaration.panel is None:
        return None
    count = int((declaration.panel.data >= M.SYSMISS).sum())
    return f"({plural(count, 'missing value', 'missing values')} generated)" if count else None


def _run_model(it, inner):
    # Capture the same lines sent to the transcript and active logs, once per model.
    output = io.StringIO()
    transcript, logs, quiet, printed = it.transcript, it.logs, it.quiet, it._last_printed
    it.transcript, it.logs, it.quiet = output, [], 0
    try:
        it.dispatch(inner)
    finally:
        it.transcript, it.logs, it.quiet = transcript, logs, quiet
        it._last_printed = printed
    return output.getvalue()


@command("asdoc")
def cmd_asdoc(it, rest):
    body, options = split_top(rest)
    model = (body.split(maxsplit=1) or [""])[0]
    if model not in COMMANDS:
        raise Unsupported("asdoc supports only logit and xtreg")
    words = _option_words(options or "")
    modes = [(name, previous, spaced) for name, previous, spaced in words if name in {"append", "replace"}]
    if len(modes) > 1:
        raise Unsupported("asdoc with more than one append or replace")
    for name, previous, spaced in modes:
        if not spaced and (model, previous, name) not in ADJACENT:
            raise Unsupported(f"asdoc {model} with {name} directly after {previous}() (notice not pinned)")
    wrapper = {}
    inner_options = []
    for name, value in parse_options(options or "").items():
        key = name.lower()
        if key in FLAGS or key in ARGUMENTS:
            if (value is True) != (key in FLAGS) or key in wrapper:
                raise Unsupported(f"asdoc option {name}")
            wrapper[key] = value
        else:
            inner_options.append(name if value is True else f"{name}({value})")
    if "append" in wrapper and "replace" in wrapper:
        raise Unsupported("asdoc with both append and replace")
    name = unquote(wrapper.get("save", "Myfile.doc"))
    path = _destination(it, name)
    replace = "replace" in wrapper
    exists, document = _read_document(path, replace)
    inner = f"{body.rstrip()}, {' '.join(inner_options)}" if inner_options else body.rstrip()
    estimates, results = it.e, it.r
    generated = _generated_note(it, model)
    output = _run_model(it, inner)
    try:
        _save_document(path, document, output)
    except StataError:
        it.e, it.r = estimates, results
        raise
    # The notice rule is inferred from echo spacing: with the file present it prints
    # unless an `append` or `replace` is separated from the option before it by whitespace. `keep(...)append`
    # still appends. Not excluded by the open logs: an xtreg-specific rule or a keep()-last rule.
    if exists and not any(spaced for _, _, spaced in modes):
        it.print(f"(File {name} already exists, option append was assumed)")
    if generated:
        it.print(generated)
    for line in output.split("\n")[:-1]:
        it.print(line)
    if "tzok" in wrapper:
        it.print("  tzok")
    it.print(f"Click to Open File:  {name}")
