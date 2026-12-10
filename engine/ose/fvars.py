"""Factor-variable varlists: `i.x`, `c.x`, `ib#.x`, `a#b`, `a##b`.

Shared by every estimator. `parse` turns the varlist text into terms;
`design` turns terms into design columns for a given estimation sample.

What is supported is what published logs have pinned (see
docs/estimators/reghdfe.md, "Coefficient table layout"). Anything else raises
Unsupported rather than printing a guessed table.
"""
import itertools
import re

import numpy as np

from . import missing as M
from .errors import StataError, Unsupported

COMP_RE = re.compile(r"^(?:(i|c|ib(\d+)|ibn)\.)?([A-Za-z_][A-Za-z0-9_]*)$")
TIME_RE = re.compile(r"^([lLfFdD])([0-9]*)\.([A-Za-z_][A-Za-z0-9_]*)$")


def time_ref(text):
    match = TIME_RE.fullmatch(text)
    if match is None:
        return None
    operator, digits, name = match.groups()
    if len(digits) > 15 or (digits and int(digits) == 0):
        raise Unsupported(f"time-series operator {text}")
    return operator.upper(), int(digits or "1"), name


def time_data(ds, ref):
    from .commands.tsset import time_values

    operator, order, name = ref
    return time_values(ds, ds.find(name), operator, order)


class Comp:
    """One variable inside a term."""

    def __init__(self, var, factor, base=None, explicit=False, time=None):
        self.var = var
        self.factor = factor
        self.base = base          # None = lowest level
        self.explicit = explicit  # written with c. (shown as c.x inside an interaction)
        self.time = time

    @property
    def name(self):
        if self.time is None:
            return self.var
        operator, order = self.time
        suffix = "" if order == 1 else order
        return f"{operator}{suffix}.{self.var}"

    def key(self):
        return (self.name, self.factor)

    def data(self, ds, rows):
        if self.time is not None:
            return time_data(ds, (*self.time, self.var))[rows]
        return ds.var(self.var).data[rows]


class Term:
    """A main effect (one component) or an interaction (several)."""

    def __init__(self, comps, lone_slope=False, continuous_product=False):
        self.comps = comps
        self.lone_slope = lone_slope
        self.continuous_product = continuous_product

    @property
    def interaction(self):
        return len(self.comps) > 1

    @property
    def vars(self):
        return [c.var for c in self.comps]


def _comp(ds, text, in_interaction):
    ref = time_ref(text)
    if ref is not None and not in_interaction:
        operator, order, name = ref
        var = ds.find(name)
        if var.isstr:
            raise StataError("type mismatch", 109)
        return Comp(var.name, False, time=(operator, order))
    m = COMP_RE.match(text)
    if not m:
        raise Unsupported(f"factor-variable notation {text}")
    pre, base, name = m.group(1), m.group(2), m.group(3)
    var = ds.find(name).name
    if ds.var(var).isstr:
        raise StataError(f"{var}:  string variables may not be used as factor variables" if pre in ("i", "ibn") or (pre is None and in_interaction) else "type mismatch", 109)
    if pre == "ibn":
        raise Unsupported("ibn. (no base level) factor variables")
    if pre == "c":
        return Comp(var, False, explicit=True)
    if pre is None and not in_interaction:
        return Comp(var, False)
    return Comp(var, True, base=float(base) if base is not None else None)


def parse(ds, text, *, allow_lone_slope=False, slope_group=None, allow_continuous_product=False,
          allow_continuous_factorial=False):
    """Parse a factor-variable varlist into a list of Terms (order kept, duplicates dropped)."""
    terms = []
    seen = set()

    def add(comps, lone_slope=False, continuous_product=False):
        # A supported standalone product must not hide a factorial term for the same pair.
        k = (tuple(sorted(c.key() for c in comps)), continuous_product)
        if lone_slope and k in seen:
            raise Unsupported("lone slope interaction repeats an existing term")
        if k not in seen:
            seen.add(k)
            terms.append(Term(comps, lone_slope, continuous_product))

    for tok in text.split():
        if "(" in tok or ")" in tok:
            raise Unsupported(f"factor-variable grouping {tok}")
        if "##" in tok:
            parts = [_comp(ds, p, True) for p in tok.split("##")]
            continuous_pair = (allow_continuous_factorial and len(parts) == 2
                               and all(c.explicit for c in parts))
            for r in range(1, len(parts) + 1):
                for combo in itertools.combinations(parts, r):
                    add(list(combo), continuous_product=continuous_pair and r == 2)
        elif "#" in tok:
            parts = tok.split("#")
            if allow_continuous_product and len(parts) == 2 and all(part.startswith("c.") for part in parts):
                add([_comp(ds, part, True) for part in parts], continuous_product=True)
                continue
            if not (allow_lone_slope or slope_group) or sorted(p[:2] for p in parts) != ["c.", "i."]:
                raise Unsupported(f"interaction {tok} without ## (main effects)")
            add([_comp(ds, p, True) for p in parts], lone_slope=True)
        elif "." in tok:
            add([_comp(ds, tok, False)])
        else:
            for name in ds.expand_varlist([tok]):
                if ds.var(name).isstr:
                    raise StataError("string variables not allowed in varlist;\n" + name + " is a string variable", 109)
                add([Comp(name, False)])
    slopes = [t for t in terms if t.lone_slope]
    if slopes:
        slope = slopes[0]
        related = [t for t in terms if t is not slope and set(slope.vars).intersection(t.vars)]
        if len(slopes) > 1 or any(t.interaction or not t.comps[0].factor or t.vars != [slope_group]
                                  for t in related):
            raise Unsupported("lone slope interaction with related terms or multiple lone slopes")
    return terms


def variables(terms):
    out = []
    for t in terms:
        for v in (c.name for c in t.comps):
            if v not in out:
                out.append(v)
    return out


class Column:
    """One design column and how the coefficient table shows it."""

    def __init__(self, name, data, term, levels, *, base=False):
        self.name = name        # e.g. "1.zone", "1.zone#1.after", "span", "1.after#c.span"
        self.data = data
        self.term = term
        self.levels = levels    # level per factor component (None for continuous)
        self.base = base        # table-only column, without data
        self.omitted = False
        self.status = "omitted"  # how the table shows an omitted row: (omitted), or (empty) after rows were dropped

    def note_name(self):
        """Name used in the 'probably collinear' note (base-free form, e.g. 1bn.after)."""
        if self.term.interaction:
            raise Unsupported("collinearity note for an interaction term")
        c = self.term.comps[0]
        if c.factor:
            return f"{_lev(self.levels[0])}bn.{c.var}"
        raise Unsupported("collinearity note for a continuous variable")


def _lev(v):
    return str(int(v))


def refuse_one_level(var, lv):
    """Refuse `i.v` when the estimation sample holds a single level of `v`.

    The authors' Stata omits that level and prints `note: <level>.v omitted because of collinearity`; the engine
    would drop the factor without the note, so the table would differ with no sign of it. Raised from here so a
    command that can print the omitted-level layout can catch it, and so one check serves every estimator."""
    if lv.size < 2:
        raise Unsupported(f"factor variable {var} holding one level in the sample (Stata omits the level with a "
                          "note; that layout is not built)")


def _levels_of(ds, terms, rows):
    """{var: (sorted levels in the sample, base level)} for every factor component."""
    levels_of = {}
    # A lone-slope term (`i.v#c.x`) shows every level and has no base, so it never needs one.
    lone_slope = {}
    for t in terms:
        for c in t.comps:
            if c.factor:
                lone_slope[c.var] = lone_slope.get(c.var, True) and t.lone_slope and c.base is None
    for t in terms:
        for c in t.comps:
            if c.factor and c.name not in levels_of:
                x = c.data(ds, rows)
                if np.any(x < 0) or np.any(x != np.floor(x)):
                    raise Unsupported(f"factor variable {c.var} with negative or non-integer values")
                lv = np.unique(x)
                if c.base is None and not lone_slope.get(c.var, False):
                    refuse_one_level(c.var, lv)
                base = lv[0] if c.base is None else c.base
                if base not in lv:
                    raise Unsupported(f"base level {c.base} not in the sample for {c.var}")
                levels_of[c.name] = (lv, base)
    return levels_of


def full_names(ds, terms, rows):
    """Coefficient names for every level combination, base levels included, in varlist order.

    The estimates table writers show the base level of a factor as a row of its
    own (`0.zone`, `1.tier`) next to the estimated levels. Same naming as `design`.
    """
    levels_of = _levels_of(ds, terms, rows)
    out = []
    for t in terms:
        comps = [c for c in t.comps if c.factor] + [c for c in t.comps if not c.factor]
        choices = [list(levels_of[c.name][0]) if c.factor else [None] for c in comps]
        for combo in itertools.product(*choices):
            parts = []
            for c, lev in zip(comps, combo):
                if c.factor:
                    parts.append(f"{_lev(lev)}.{c.name}")
                else:
                    parts.append(f"c.{c.var}" if t.interaction else c.name)
            out.append("#".join(parts))
    return out


def design(ds, terms, rows, *, empty_cells=False):
    """Build sample design columns, optionally including display-only empty cells."""
    cols = []
    levels_of = _levels_of(ds, terms, rows)
    for t in terms:
        # Display order inside an interaction: factor components first, then continuous.
        comps = [c for c in t.comps if c.factor] + [c for c in t.comps if not c.factor]
        t.comps = comps
        if t.continuous_product:
            left, right = comps
            name = f"c.{left.var}#c.{right.var}"
            with np.errstate(over="ignore"):
                data = left.data(ds, rows) * right.data(ds, rows)
            if not np.all(np.abs(data) <= M.MAXDOUBLE):
                raise Unsupported(f"continuous product {name} outside the numeric range")
            cols.append(Column(name, data, t, [None, None]))
            continue
        if t.interaction and sum(1 for c in comps if not c.factor) > 1:
            raise Unsupported("interaction of two continuous variables")
        choices = []
        for c in comps:
            if c.factor:
                lv, base = levels_of[c.name]
                choices.append(lv if t.lone_slope or (empty_cells and t.interaction)
                               else [v for v in lv if v != base])
            else:
                choices.append([None])
        for combo in itertools.product(*choices):
            data = np.ones(len(rows))
            parts = []
            check_cell = empty_cells and t.interaction and not t.lone_slope
            if check_cell:
                factors = [(c, lev) for c, lev in zip(comps, combo) if c.factor]
                present = np.ones(len(rows), dtype=bool)
                for c, lev in factors:
                    present &= c.data(ds, rows) == lev
                if not present.any():
                    name = "#".join(
                        (f"{_lev(lev)}{'b' if lev == levels_of[c.name][1] else ''}.{c.name}"
                         if c.factor else f"c.{c.var}") for c, lev in zip(comps, combo))
                    col = Column(name, None, t, list(combo))
                    col.status = "empty"
                    cols.append(col)
                    continue
                if any(lev == levels_of[c.name][1] for c, lev in factors):
                    continue
            for c, lev in zip(comps, combo):
                x = c.data(ds, rows)
                if c.factor:
                    data = data * (x == lev)
                    parts.append(f"{_lev(lev)}.{c.name}")
                else:
                    data = data * x
                    parts.append(f"c.{c.var}" if t.interaction else c.name)
            if t.interaction and not check_cell and not np.any(data):
                raise Unsupported(f"empty interaction cell {'#'.join(parts)}")
            cols.append(Column("#".join(parts), data.astype(np.float64), t, list(combo)))
    return cols


def with_base_levels(ds, terms, rows, cols, *, interactions=False):
    """Insert table-only base rows, including interaction cells when requested."""
    levels_of = _levels_of(ds, terms, rows)
    by_term = {t: [] for t in terms}
    for c in cols:
        by_term[c.term].append(c)
    shown = []
    for t, members in by_term.items():
        comp = t.comps[0]
        if interactions and t.interaction and not t.lone_slope:
            fitted = {tuple(c.levels): c for c in members}
            members = []
            choices = [levels_of[c.name][0] if c.factor else [None] for c in t.comps]
            for levels in itertools.product(*choices):
                column = fitted.get(levels)
                if column is None:
                    parts = [f"{_lev(lv)}.{c.name}" if c.factor else f"c.{c.name}"
                             for c, lv in zip(t.comps, levels)]
                    column = Column("#".join(parts), None, t, list(levels), base=True)
                members.append(column)
        elif not t.interaction and comp.factor:
            levels, base = levels_of[comp.var]
            pos = int(np.searchsorted(levels, base))
            members.insert(pos, Column(f"{_lev(base)}.{comp.var}", None, t, [base], base=True))
        shown.extend(members)
    return shown


def complete_cases(ds, varnames, mask):
    """Mark out observations with a missing value in any of the variables."""
    m = mask.copy()
    for v in varnames:
        ref = time_ref(v)
        if ref is not None:
            m &= time_data(ds, ref) < M.SYSMISS
            continue
        var = ds.var(v)
        if var.isstr:
            m &= np.array([s != "" for s in var.data], dtype=bool)
        else:
            m &= var.data < M.SYSMISS
    return m
