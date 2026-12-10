"""`xi:` -- two witnessed forms, and nothing else.

`xi: logit depvar i.var indepvars [, options]` is the 8K9BBR form (substitute-21, syntax.do l.18): one `i.` term on a
numeric variable with contiguous single-digit integer levels and no missing values, the lowest level omitted, no
`if`/`in`/weights. `xi` writes one indicator per non-omitted level, `_I<var>_<level> = (<var>==<level>) if <var><.`,
prints its one-line map and hands the rewritten varlist to `logit`, which keeps its own option, robust-VCE and table
rules. That path is unchanged.

`xi: reg ...` and `xi: areg ...` are the 4YXPHO forms (log 3178525; docs/estimators/xi.md has every rule with its
line numbers): no, one or two `i.` terms; a numeric term with whole-number levels from 1 to 9999, gaps and missing
values allowed, or a string term; the indicators are written from every row, an `if` only selects the estimator's
sample; the previous `xi:` call's indicators are replaced.

Every variation the witnesses do not show refuses: other estimators, interactions (`i.a*i.b`, `i.a*x`), `I.`, three
or more `i.` terms, names longer than 14 characters (and, for a string term, any length
but 5 and 14), levels outside the witnessed range, an `omit` characteristic, `_I*` variables that no `xi:` call made,
`in`/weights and the standalone form without a colon.
"""
import re

import numpy as np

from .. import missing as M
from ..dataset import UnwitnessedLabel
from ..errors import Unsupported

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ESTIMATORS = ("logit",)
_LINEAR = ("reg", "regress", "areg")  # the spellings 4YXPHO shows are reg and areg; regress is the same command
_STUB_WIDTH = 9  # the witnessed variable name length: longer names may be truncated in the stub
_ORIG_COL, _STUB_COL = 18, 38  # the map line's fields start at columns 19 and 39 in the witness


def _refuse(why):
    e = Unsupported(f"xi: {why} (witnessed: the 8K9BBR logit form, the 4YXPHO reg and areg forms)")
    e.cmd = "xi"
    raise e


def run_xi(it, rest):
    if not rest.startswith(":"):
        _refuse("standalone xi without a colon")
    body = rest[1:].strip()
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+(.*)$", body, re.S)
    if m and m.group(1) in _LINEAR:
        return _run_linear(it, m.group(1), m.group(2))
    if not m or m.group(1) not in _ESTIMATORS:
        _refuse(f"estimator {(m.group(1) if m else body.split()[0] if body.split() else '(none)')}")
    est, tail = m.group(1), m.group(2)
    varpart, comma, options = tail.partition(",")
    if "[" in varpart or re.search(r"(?:^|\s)(?:if|in)(?:\s|$)", varpart):
        _refuse("if, in or weights")
    toks = varpart.split()
    factors = [k for k, t in enumerate(toks) if "." in t]
    if len(factors) != 1 or factors[0] == 0:
        _refuse("a varlist without exactly one i. term after the outcome")
    k = factors[0]
    term = toks[k]
    if not term.startswith("i.") or not _NAME.match(term[2:]):
        _refuse(f"term {term}")
    for t in toks[:k] + toks[k + 1:]:
        if not _NAME.match(t) or t.startswith("_I"):
            _refuse(f"varlist token {t} next to the i. term")
    ds = it.ds
    name = term[2:]
    var = ds.find(name)
    if var.name != name:
        _refuse(f"abbreviated variable name {name}")
    if len(name) > _STUB_WIDTH:
        _refuse(f"variable name longer than {_STUB_WIDTH} characters")
    if var.isstr:
        _refuse("string variable")
    if "omit" in ds.chars.get(name, {}) or "omit" in ds.chars.get("_dta", {}):
        _refuse("an omit characteristic")
    if any(v.name.startswith("_I") for v in ds.vars):
        _refuse("existing _I variables")
    data = np.asarray(var.data, dtype=np.float64)
    if data.size == 0 or np.any(data >= M.SYSMISS) or np.any(np.isnan(data)):
        _refuse("missing values or no observations")
    levels = np.unique(data)
    if (levels.size < 2 or np.any(levels != np.round(levels)) or levels[0] < 0 or levels[-1] > 9
            or np.any(np.diff(levels) != 1)):
        _refuse(f"levels {levels.tolist()[:6]} (witnessed: contiguous single-digit integers)")
    lv = [int(x) for x in levels]
    stub = f"_I{name}_"
    line = f"{term:<{_ORIG_COL}}{f'{stub}{lv[0]}-{lv[-1]}':<{_STUB_COL - _ORIG_COL}}" \
           f"(naturally coded; {stub}{lv[0]} omitted)"
    if len(line) > it.linesize() - 1:
        _refuse("map line wider than the session line")
    it.print(line)
    made = []
    it.quiet += 1
    try:
        for level in lv[1:]:
            new = f"{stub}{level}"
            it.dispatch(f"generate byte {new} = ({name}=={level}) if {name}<.")
            ds.var(new).label = UnwitnessedLabel("the variable label xi writes (no published log shows it)")
            made.append(new)
    finally:
        it.quiet -= 1
    toks[k:k + 1] = made
    return it.dispatch(f"{est} {' '.join(toks)}{comma}{options}")


# ---------------------------------------------------------------------------------------------------------------
# xi: reg / areg (4YXPHO). Rules and witness lines: docs/estimators/xi.md
# ---------------------------------------------------------------------------------------------------------------
_MAP_NAME = 13     # `i.` + a name prints whole up to 15 characters; a 14-character name prints 11, "~", 1
_MAX_NAME = 14
_FOR_NAME = 5      # the variable's name inside "for <name>==<text> omitted" (string terms)
_STRING_NAMES = (5, 14)
_FIRST_TEXT = re.compile(r"^[A-Za-z0-9_.]{1,7}$")  # the omitted level's text as the witnesses print it
_MAX_LEVEL, _MAX_STRING_LEVELS = 9999, 99


def _abbrev(name, width):
    return name if len(name) <= width else name[:width - 2] + "~" + name[-1]


def _top_level_comma(text):
    depth = 0
    for i, ch in enumerate(text):
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            return i
    return -1


def _term_levels(it, term, taken):
    """(stub, map line, [(indicator name, generate line)]) for one `i.name` term, or a refusal."""
    ds = it.ds
    var = ds.find(term[2:])
    name = var.name   # an abbreviation resolves to the variable it names; the map line prints that name
    if len(name) > _MAX_NAME:
        _refuse(f"variable name longer than {_MAX_NAME} characters")
    if "omit" in ds.chars.get(name, {}) or "omit" in ds.chars.get("_dta", {}):
        _refuse("an omit characteristic")
    stub = "_I" + name[:_STUB_WIDTH] + "_"
    if stub in taken:
        _refuse(f"two i. terms with the same indicator stub {stub}")
    if var.isstr:
        if len(name) not in _STRING_NAMES:
            _refuse(f"string variable name of {len(name)} characters (witnessed: {_STRING_NAMES[0]} and {_STRING_NAMES[1]})")
        values = [v for v in var.data if v != ""]
        levels = sorted(set(values))
        if len(levels) < 2 or len(levels) > _MAX_STRING_LEVELS:
            _refuse(f"{len(levels)} string levels (witnessed: 2 to {_MAX_STRING_LEVELS})")
        if any(not v.isascii() or '"' in v for v in levels):
            _refuse("string levels with non-ASCII characters or a double quote")
        if not _FIRST_TEXT.match(levels[0]):
            _refuse("a first string level that is not 1 to 7 letters, digits, underscores or dots")
        span = f"{stub}1-{len(levels)}"
        note = f"({stub}1 for {_abbrev(name, _FOR_NAME)}=={levels[0]} omitted)"
        made = [(f"{stub}{k}", f'generate byte {stub}{k} = ({name}=="{lv}") if {name}!=""')
                for k, lv in enumerate(levels, 1)][1:]
    else:
        data = np.asarray(var.data, dtype=np.float64)
        present = data[~((data >= M.SYSMISS) | np.isnan(data))]
        levels = np.unique(present)
        if (levels.size < 2 or np.any(levels != np.round(levels)) or levels[0] < 1 or levels[-1] > _MAX_LEVEL):
            _refuse(f"levels {levels.tolist()[:6]} (witnessed: whole numbers 1 to {_MAX_LEVEL}, at least two)")
        lv = [int(x) for x in levels]
        span = f"{stub}{lv[0]}-{lv[-1]}"
        note = f"(naturally coded; {stub}{lv[0]} omitted)"
        made = [(f"{stub}{k}", f"generate byte {stub}{k} = ({name}=={k}) if {name}<.") for k in lv[1:]]
    line = f"i.{_abbrev(name, _MAP_NAME)}"
    line = f"{line:<{_ORIG_COL}}{span:<{_STUB_COL - _ORIG_COL}}{note}"
    return stub, line, made


def _run_linear(it, est, tail):
    comma = _top_level_comma(tail)
    varpart, options = (tail, "") if comma < 0 else (tail[:comma], tail[comma:])
    if "[" in varpart:
        _refuse("weights")
    m = re.search(r"(?:^|\s)if(?:\s|$)", varpart)
    head, cond = (varpart, "") if m is None else (varpart[:m.start()], " " + varpart[m.start():].strip())
    if re.search(r"(?:^|\s)in(?:\s|$)", head):
        _refuse("in")
    toks = head.split()
    if not toks or "." in toks[0]:
        _refuse("a varlist without an outcome variable first")
    ds = it.ds
    mine = set(getattr(ds, "xi_made", ()))
    terms = [k for k, t in enumerate(toks) if "." in t]
    for t in toks:
        if "." in t:
            if not t.startswith("i.") or not _NAME.match(t[2:]):
                _refuse(f"term {t}")
        elif not _NAME.match(t) or t.startswith("_I"):
            _refuse(f"varlist token {t}")
    if len(terms) > 2:
        _refuse(f"{len(terms)} i. terms (witnessed: 0, 1 or 2)")
    if not terms:
        return it.dispatch(f"{est} {tail}")
    if any(v.name.startswith("_I") and v.name not in mine for v in ds.vars):
        _refuse("existing _I variables")
    plans, taken = [], set()
    for k in terms:
        stub, line, made = _term_levels(it, toks[k], taken)
        taken.add(stub)
        plans.append((k, line, made))
    if any(len(line) > it.linesize() - 1 for _, line, _ in plans):
        _refuse("map line wider than the session line")
    gone = [v for v in sorted(mine) if ds.has(v)]
    if gone:
        ds.drop_vars(gone)
        ds.xi_made = []
    for _, line, _ in plans:
        it.print(line)
    made_names = []
    it.quiet += 1
    try:
        for _, _, made in plans:
            for new, gen in made:
                it.dispatch(gen)
                ds.var(new).label = UnwitnessedLabel("the variable label xi writes (no published log shows it)")
                made_names.append(new)
    finally:
        it.quiet -= 1
    ds.xi_made = made_names
    for k, _, made in reversed(plans):
        toks[k:k + 1] = [n for n, _ in made]
    return it.dispatch(f"{est} {' '.join(toks)}{cond}{options}")
