"""Define and call programs that take positional arguments."""
import re

from ..errors import Unsupported
from ..interp import build_tree, command, is_program_definition, lookup, lookup_prefix
from ..syntax import unquote

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
RESERVED = frozenset({
    "_all", "define", "drop", "list", "dir", "end", "foreach", "forvalues", "forv",
    "forva", "forval", "forvalu", "forvalue", "while", "syntax", "rclass", "eclass",
    "sclass", "return", "ereturn", "sreturn", "tokenize", "gettoken", "marksample",
    "_on_colon_parse", "plugin",
})
# Quoted arguments may contain spaces, including the compound-quoted form.
# The lookahead requires each closing quote to terminate its word.
WORD = re.compile(r"""(?:`"(?:(?!`"|"').)*"'|"[^"]*"|(?:(?!`")[^\s"])+)(?=\s|$)""")


def define(it, block):
    if it.program_calls or any(is_program_definition(line.text) for line in block.body):
        raise Unsupported("nested program definitions")
    if block.head.semicolon or any(
        line.semicolon or line.text.startswith("#delimit") for line in block.body
    ):
        raise Unsupported("program definitions with a semicolon delimiter")
    if block.close is None:
        raise Unsupported("program definition without end")
    words = it.macro.expand(block.head.text).split()
    names = words[2:] if words[1:2] == ["define"] else words[1:]
    if len(names) != 1 or not NAME.fullmatch(names[0]):
        raise Unsupported("program definition other than program [define] name")
    name = names[0]
    if name in RESERVED or lookup(name) or lookup_prefix(name):
        raise Unsupported(f"program name {name} is reserved")
    if name in it.programs:
        raise Unsupported(f"redefinition of program {name} without drop")
    it.programs[name] = build_tree(block.body)


@command("program")
def cmd_program(it, rest):
    words = rest.split()
    if len(words) != 2 or words[0] != "drop" or not NAME.fullmatch(words[1]) or words[1] == "_all":
        raise Unsupported("program command other than a definition or drop of one named program")
    name = words[1]
    if name in it.programs:
        del it.programs[name]
    elif it.capture_depth:
        # Published logs show a silent drop here. They do not give the return code.
        it.capture_rc_unknown = True
    else:
        raise Unsupported(f"uncaptured drop of undefined program {name}")
    it._last_printed = True  # the do-file log separates the drop from the next echo


@command("args")
def cmd_args(it, rest):
    if not it.in_program:
        raise Unsupported("args outside a program")
    names = rest.split()
    if not names or any(not NAME.fullmatch(name) for name in names):
        raise Unsupported("args other than a list of local names")
    for index, name in enumerate(names, 1):
        it.locals[name] = it.locals.get(str(index), "")


def call(it, name, rest):
    if any(active == name for active, _ in it.program_calls):
        raise Unsupported("recursive program calls")
    frame = {"0": rest}
    pos = 0
    index = 1
    while pos < len(rest):
        match = WORD.match(rest, pos)
        if match is None:
            raise Unsupported("program arguments with unsupported quoting")
        frame[str(index)] = unquote(match[0])
        index += 1
        pos = match.end()
        while pos < len(rest) and rest[pos].isspace():
            pos += 1

    before_else, it._else_pending = it._else_pending, False
    it.program_calls.append((name, frame))
    try:
        with it.local_scope(frame):
            it.run_tree(it.programs[name], echo=False)
    finally:
        it.program_calls.pop()
        it._else_pending = before_else
