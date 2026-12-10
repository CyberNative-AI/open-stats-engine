"""Loops, conditionals and program definitions."""
import re

import numpy as np

from .. import missing as M
from ..errors import ExitDo, LoopExit, StataError, Unsupported
from ..interp import Block, command, exit_under_capture

MAXITER = 10_000_000

LEGACY_FOR_PRODUCT = re.compile(
    r"@\s+in\s+any\s+([A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)*)"
    r"\s*:\s*(gen\s+([A-Za-z0-9_@]+)\s*=\s*"
    r"([A-Za-z0-9_@]+)\s*\*\s*([A-Za-z0-9_@]+))"
)
VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")


@command("for")
def cmd_for(it, rest):
    """Expand the witnessed literal list into single variable products."""
    match = LEGACY_FOR_PRODUCT.fullmatch(rest)
    if match is None:
        raise Unsupported("legacy for outside the literal-list generate product form")
    items, body, target, left, right = match.groups()
    items = items.split()
    if target.count("@") != 1 or (left + right).count("@") != 1:
        raise Unsupported("legacy for requires one placeholder in the target and one in the product")
    if len(set(items)) != len(items) or any(
        not VARIABLE_NAME.fullmatch(name.replace("@", item))
        for item in items for name in (target, left, right)
    ):
        raise Unsupported("legacy for has a repeated item or an invalid expanded variable name")

    for item in items:
        expanded = body.replace("@", item)
        it.out()
        it.print_wrapped("->  " + expanded)
        it.exec_line(expanded, expand=False)


def _run_body(it, block):
    it.run_tree(block.body, echo=False)


def _pass(it, block):
    """One pass of a loop body; False when `continue, break` leaves the loop."""
    it.loop_depth += 1
    try:
        _run_body(it, block)
    except LoopExit as signal:
        return not signal.leave
    finally:
        it.loop_depth -= 1
    return True


def _head(it, block):
    head = it.macro.expand(block.head.text).strip()
    head = head[:-1].rstrip()  # drop '{'
    word = head.split(None, 1)[0] if head else ""
    return word, head[len(word):].strip()


def is_branch(block, *, frame=False):
    """An `if` or `else` block (or, with frame=True, a `frame name` block),
    whose echo at do-file level is line by line."""
    word = block.head.text.split(None, 1)[0] if block.head.text.strip() else ""
    return word in ("if", "else") or (frame and word == "frame")


def branch_taken(it, block):
    """Evaluate an if/else head, update the else state, and say whether its body runs."""
    word, rest = _head(it, block)
    if word == "if":
        return _if_taken(it, rest)
    if rest.startswith("if"):
        return _if_taken(it, rest[2:].strip(), is_else=True)
    if rest:
        raise StataError("invalid syntax", 198)
    taken = it._else_pending
    it._else_pending = False
    return taken


def run_block(it, block):
    word, rest = _head(it, block)
    if word == "frame":
        from .frames import run_frame
        return run_frame(it, rest, block)
    if word in ("foreach",):
        return _foreach(it, rest, block)
    if word in ("forvalues", "forval", "forv", "forva", "forvalu", "forvalue"):
        return _forvalues(it, rest, block)
    if word == "while":
        return _while(it, block)
    if word == "if":
        return _if(it, rest, block)
    if word == "else":
        if rest.startswith("if"):
            return _if(it, rest[2:].strip(), block, is_else=True)
        if it._else_pending:
            it._else_pending = False
            _run_body(it, block)
        return
    if word in ("quietly", "qui", "quietl"):
        it.quiet += 1
        try:
            _run_body(it, block)
        finally:
            it.quiet -= 1
        return
    if word in ("noisily", "noi"):
        q = it.quiet
        it.quiet = 0
        try:
            _run_body(it, block)
        finally:
            it.quiet = q
        return
    if word in ("capture", "cap", "capt"):
        it.quiet += 1
        depth, it.loop_depth = it.loop_depth, 0  # `continue` inside a capture block is not witnessed
        try:
            _run_body(it, block)
            it.rc = 0
        except Unsupported:
            raise  # as the one-line prefix: the authors' run executed it, so never continue
        except ExitDo:
            raise exit_under_capture()
        except StataError as e:
            it.rc = e.rc
        finally:
            it.quiet -= 1
            it.loop_depth = depth
        return
    raise Unsupported(f"block starting with {word}")


def _foreach(it, rest, block):
    m = re.match(r"^([A-Za-z_]\w*)\s+(in|of)\s*(.*)$", rest, re.S)
    if not m:
        raise StataError("invalid syntax", 198)
    name, kind, lst = m.groups()
    if kind == "in":
        items = _split_items(lst)
    else:
        m2 = re.match(r"^(local|global|varlist|newlist|numlist)\s+(.*)$", lst.strip(), re.S)
        if not m2:
            raise StataError("invalid syntax", 198)
        k2, arg = m2.groups()
        if k2 == "local":
            items = _split_items(it.locals.get(arg.strip(), ""))
        elif k2 == "global":
            items = _split_items(it.globals.get(arg.strip(), ""))
        elif k2 == "varlist":
            items = it.ds.expand_varlist(arg.split())
        elif k2 == "newlist":
            items = arg.split()
        else:
            items = [it.num_to_macro(x) for x in numlist(arg)]
    for v in items:
        it.locals[name] = v
        if not _pass(it, block):
            break


def _split_items(s):
    out = []
    i = 0
    s = s.strip()
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        if s.startswith('`"', i):
            j = s.find("\"'", i + 2)
            out.append(s[i + 2:j])
            i = j + 2
        elif s[i] == '"':
            j = s.find('"', i + 1)
            out.append(s[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < len(s) and not s[j].isspace():
                j += 1
            out.append(s[i:j])
            i = j
    return out


def numlist(s):
    """Expand a numlist: '1/5', '1(2)9', '10 20 30', '1 2 to 10'."""
    out = []
    toks = s.replace(",", " ").split()
    for t in toks:
        m = re.match(r"^(-?[\d.]+)\s*/\s*(-?[\d.]+)$", t)
        m2 = re.match(r"^(-?[\d.]+)\((-?[\d.]+)\)(-?[\d.]+)$", t)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            step = 1 if b >= a else -1
            x = a
            while (x <= b + 1e-12) if step > 0 else (x >= b - 1e-12):
                out.append(x)
                x += step
        elif m2:
            a, st, b = (float(m2.group(k)) for k in (1, 2, 3))
            n = int(np.floor((b - a) / st + 1e-9)) + 1
            out.extend(a + st * k for k in range(max(n, 0)))
        else:
            try:
                out.append(float(t))
            except ValueError:
                raise StataError(f"invalid numlist", 121)
    return out


def _forvalues(it, rest, block):
    m = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", rest, re.S)
    if not m:
        raise StataError("invalid syntax", 198)
    name, rng = m.groups()
    rng = rng.replace(" ", "")
    m1 = re.match(r"^(-?[\d.]+)/(-?[\d.]+)$", rng)
    m2 = re.match(r"^(-?[\d.]+)\((-?[\d.]+)\)(-?[\d.]+)$", rng)
    m3 = re.match(r"^(-?[\d.]+)(-?[\d.]+)to(-?[\d.]+)$", rng)
    if m1:
        a, b = float(m1.group(1)), float(m1.group(2))
        st = 1.0
    elif m2:
        a, st, b = (float(m2.group(k)) for k in (1, 2, 3))
    else:
        raise Unsupported(f"forvalues range {rng}")
    x = a
    k = 0
    while (x <= b + 1e-12) if st > 0 else (x >= b - 1e-12):
        it.locals[name] = it.num_to_macro(round(x, 12))
        if not _pass(it, block):
            break
        k += 1
        x = a + st * k
        if k > MAXITER:
            raise StataError("too many iterations", 198)


def _while(it, block):
    k = 0
    while True:
        cond = it.macro.expand(block.head.text).strip()[len("while"):-1].strip()
        v = it.eval_scalar_expr(cond)
        if isinstance(v, str) or v == 0:
            break
        if not _pass(it, block):
            break
        k += 1
        if k > MAXITER:
            raise StataError("too many iterations", 198)


def _if(it, cond, block, is_else=False):
    if _if_taken(it, cond, is_else):
        _run_body(it, block)


def _if_taken(it, cond, is_else=False):
    if is_else and not it._else_pending:
        return False
    v = it.eval_scalar_expr(cond)
    if isinstance(v, str):
        raise StataError("type mismatch", 109)
    it._else_pending = v == 0
    return v != 0


@command("if", raw=True)
def cmd_if(it, rest):
    """One-line `if exp command`."""
    # rest = "exp command"; the expression is the longest space-separated prefix that parses, with a
    # command left after it. A shorter rule ("first prefix whose one-token extension fails") cut
    # `x == 1 cmd` after `x`, since `x ==` does not parse.
    from .. import expr as X
    toks = rest.split(" ")
    for k in range(len(toks) - 1, 0, -1):
        cond = " ".join(toks[:k])
        cmd = " ".join(toks[k:])
        if not cmd.strip():
            continue
        try:
            X.parse(cond)
        except StataError:
            continue
        v = it.eval_scalar_expr(cond)
        if v != 0:
            it._else_pending = False
            it.dispatch(cmd)
        else:
            it._else_pending = True
        return
    raise StataError("invalid syntax", 198)


@command("else", raw=True)
def cmd_else(it, rest):
    if it._else_pending:
        it._else_pending = False
        it.dispatch(rest)


@command("continue", raw=True)
def cmd_continue(it, rest):
    leave = re.fullmatch(r"(,\s*break)?", rest.strip())
    if leave is None:
        raise Unsupported("continue with options other than break")
    if not it.loop_depth or it.capture_depth:
        # Outside a loop of this do-file, or under capture: no witnessed behaviour.
        raise Unsupported("continue outside a loop body")
    raise LoopExit(leave=bool(leave[1]))
