"""recode: map values of numeric variables by rules, in place or into new variables.

Record: docs/estimators/recode.md. Forms outside the witnessed or recorded set refuse.
"""

import re

import numpy as np

from .. import missing as M
from ..dataset import Variable, fits, is_str
from ..errors import StataError, Unsupported
from ..interp import command
from ..macro import NAME
from ..syntax import parse_standard, parse_options, split_top
from .data import row_mask, store_values

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
MISSING_CODE = re.compile(r"\.([a-z]?)")
KEYWORDS = {"min", "max", "missing", "nonmissing", "else", "*"}
GENERATE = {"generate"[:k] for k in range(1, 9)}  # `g()` witnessed: QQGCLX Main_analysis l.9, 13
LABEL_MAX = 80


def _value(tok):
    """A single number or missing code, as a float64 value; None if not one."""
    if NUMBER.fullmatch(tok):
        return float(tok)
    m = MISSING_CODE.fullmatch(tok)
    if m:
        return M.EXT[m.group(1)] if m.group(1) else M.SYSMISS
    return None


def _split_rules(main):
    """Split 'varlist (r) (r) [if ...] [in ...]' into the head text and the rule texts."""
    rules = []
    head = []
    i = 0
    depth = 0
    start = None
    quote = False
    for i, c in enumerate(main):
        if c == '"':
            quote = not quote
        if quote:
            continue
        if c == "(":
            if depth == 0:
                start = i
            depth += 1
        elif c == ")":
            depth -= 1
            if depth < 0:
                raise StataError("unmatched parenthesis", 198)
            if depth == 0:
                rules.append(main[start + 1:i])
                head.append(" ")
                continue
        if depth == 0 and c != ")":
            head.append(c)
    if depth:
        raise StataError("unmatched parenthesis", 198)
    return "".join(head), rules


def _parse_rule(text):
    if '"' in text:
        # Value labels named inside a rule: the label set they make is unwitnessed.
        raise Unsupported("recode rule with a value label")
    left, eq, right = text.partition("=")
    if not eq or "=" in right:
        raise StataError("invalid rule", 198)
    target = right.strip()
    tv = _value(target)
    if tv is None:
        raise Unsupported("recode rule target other than one number or missing code")
    items = []
    for tok in re.sub(r"\s*/\s*", "/", left.strip()).split():
        if tok in KEYWORDS:
            items.append((tok,))
            continue
        if "/" in tok:
            a, _, b = tok.partition("/")
            lo = "min" if a == "min" else _value(a)
            hi = "max" if b == "max" else _value(b)
            if lo is None or hi is None or (isinstance(lo, float) and lo >= M.SYSMISS) or \
                    (isinstance(hi, float) and hi >= M.SYSMISS):
                raise Unsupported("recode range other than numbers, min and max")
            items.append(("range", lo, hi))
            continue
        v = _value(tok)
        if v is None:
            raise Unsupported(f"recode rule element {tok}")
        items.append(("value", v))
    if not items:
        raise StataError("invalid rule", 198)
    return items, tv


def _rule_numbers(rules):
    for items, tv in rules:
        yield tv
        for it in items:
            if it[0] == "value":
                yield it[1]
            elif it[0] == "range":
                yield from (x for x in it[1:] if isinstance(x, float))


def _apply(x, rules, sub):
    """New values for column x (float64, .dta missing encoding); rows outside sub keep x."""
    out = x.copy()
    done = ~sub
    nonmiss = x < M.SYSMISS
    present = x[nonmiss & sub]
    vmin = present.min() if present.size else None
    vmax = present.max() if present.size else None
    for items, tv in rules:
        hit = np.zeros(len(x), dtype=bool)
        for item in items:
            kind = item[0]
            if kind == "value":
                hit |= x == item[1]
            elif kind == "range":
                lo = vmin if item[1] == "min" else item[1]
                hi = vmax if item[2] == "max" else item[2]
                if lo is None or hi is None:
                    continue
                hit |= nonmiss & (x >= lo) & (x <= hi)
            elif kind == "min":
                if vmin is not None:
                    hit |= x == vmin
            elif kind == "max":
                if vmax is not None:
                    hit |= x == vmax
            elif kind == "missing":
                hit |= ~nonmiss
            elif kind == "nonmissing":
                hit |= nonmiss
            else:  # else, *: every value no earlier rule took, missing or not
                hit |= True
        hit &= ~done
        out[hit] = tv
        done |= hit
    return out


def _storage(var, new):
    """Storage type for the recoded values: the source type, widened only as far as needed."""
    order = ["byte", "int", "long", "float", "double"]
    vals = new[new < M.SYSMISS]
    integral = bool(np.all(vals == np.floor(vals)))
    for t in order[order.index(var.type):]:
        if t in ("byte", "int", "long"):
            if integral and fits(vals, t):
                return t
        elif t == "float":
            if np.array_equal(store_values("float", vals), vals):
                return t
        else:
            return t
    return "double"


@command("recode")
def cmd_recode(it, rest):
    main, opts = split_top(rest, ",")
    options = parse_options(opts or "")
    gen = None
    copyrest = False
    for name, val in options.items():
        if name in GENERATE and isinstance(val, str):
            gen = val.split()
        elif name == "copyrest" and val is True:
            copyrest = True
        else:
            raise Unsupported(f"recode option {name}")
    head, rule_texts = _split_rules(main)
    if not rule_texts:
        raise Unsupported("recode without parenthesized rules")
    p = parse_standard(head, using=False)
    if p.exp is not None or p.weight:
        raise StataError("invalid syntax", 198)
    names = p.varlist.split()
    if not names:
        raise StataError("varlist required", 100)
    if any(NAME.fullmatch(n) is None for n in names):
        raise Unsupported("recode with a variable-list pattern")
    variables = [it.ds.find(n) for n in names]
    if any(v.name != n for v, n in zip(variables, names)):
        raise Unsupported("recode with an abbreviated variable name")
    if len({v.name for v in variables}) != len(variables):
        raise Unsupported("recode with a repeated variable")
    if any(is_str(v.type) for v in variables):
        raise Unsupported("recode of a string variable")
    rules = [_parse_rule(t) for t in rule_texts]
    for i, (items, _) in enumerate(rules):
        if any(item[0] in ("else", "*") for item in items) and (i != len(rules) - 1 or len(items) != 1):
            raise StataError("else and * must be the only element of the last rule", 198)
    restricted = bool(p.if_ or p.in_)
    if copyrest and gen is None:
        raise StataError("copyrest may only be specified with generate()", 198)
    if gen is not None:
        if len(gen) != len(variables):
            raise StataError("generate() must name one new variable per recoded variable", 198)
        if any(NAME.fullmatch(n) is None or len(n) > 32 for n in gen) or len(set(gen)) != len(gen):
            raise StataError("invalid generate() names", 198)
        for n in gen:
            if it.ds.has(n) and it.ds.find(n, abbrev=False).name == n:
                raise StataError(f"variable {n} already defined", 110)
        if restricted and not copyrest:
            # Rows outside the sample: their value and the difference count are unwitnessed.
            raise Unsupported("recode with if/in and generate() without copyrest")
    nonint = any(v < M.SYSMISS and v != np.floor(v) for v in _rule_numbers(rules))
    if nonint and any(v.type != "double" for v in variables):
        # A decimal rule value against float storage compares precisions; unwitnessed.
        raise Unsupported("recode rule with a non-integer value on non-double storage")
    sub = row_mask(it, p)

    results = []
    for var in variables:
        x = np.asarray(var.data, dtype=np.float64)
        new = _apply(x, rules, sub)
        typ = _storage(var, new)
        if gen is None and typ != var.type:
            raise Unsupported(f"recode result needs wider storage than {var.type}")
        new = store_values(typ, new)
        results.append((var, typ, new))

    if gen is None:
        changed = [v.name for v, _, new in results if np.any(new != v.data)]
        if changed:
            it.ds.sortedby = it.ds.sortedby[:it.ds._first_dropped(set(changed))]
            it.ds.changed = True
        for var, _, new in results:
            n = int(np.sum(new != var.data))
            var.data = new
            word = "change" if n == 1 else "changes"
            it.print(f"({var.name}: {n:,} {word} made)")
        return

    labels = []
    for var in variables:
        label = f"RECODE of {var.name}" + (f" ({var.label})" if var.label else "")
        if len(label) > LABEL_MAX:
            raise Unsupported("recode variable label longer than 80 characters")
        labels.append(label)
    for (var, typ, new), name, label in zip(results, gen, labels):
        fmt = var.format if typ == var.type else None
        it.ds.add(Variable(name, typ, new, fmt, label))
    for (var, _, new), name in zip(results, gen):
        n = int(np.sum(new != var.data))
        it.print(f"({n:,} differences between {var.name} and {name})")
