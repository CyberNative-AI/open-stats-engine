"""The in-memory dataset: one rectangular table of typed columns."""
import fnmatch
from typing import NamedTuple

import numpy as np

from . import missing as M
from .errors import StataError, Unsupported

NUMERIC = ("byte", "int", "long", "float", "double")
DEFAULT_FMT = {"byte": "%8.0g", "int": "%8.0g", "long": "%12.0g", "float": "%9.0g", "double": "%10.0g"}
RANGE = {"byte": (-127, 100), "int": (-32767, 32740), "long": (-2147483647, 2147483620)}
# Largest float magnitude: binary32 bits 0x7effffff. 0x7f000000 (2**127) and above
# encode missing values in a .dta file.
FLOAT_MAX = 1.7014117331926443e38
MAX_STR = 2045  # widest fixed-width text type


def is_str(t):
    return t.startswith("str")


def default_format(t):
    if is_str(t):
        return "%9s" if t == "strL" else f"%{max(int(t[3:]), 1)}s"
    return DEFAULT_FMT[t]


def to_float32(a):
    """Round values to float storage precision, keeping missing codes."""
    a = np.asarray(a, dtype=np.float64)
    miss = a >= M.SYSMISS
    with np.errstate(over="ignore"):
        out = a.astype(np.float32).astype(np.float64)
    if miss.any():
        out[miss] = a[miss]
    over = (~miss) & (np.abs(out) > FLOAT_MAX)
    if over.any():
        out[over] = M.SYSMISS
    return out


def fits(a, t):
    """True if every non-missing value of a can be stored exactly as type t."""
    a = np.asarray(a, dtype=np.float64)
    v = a[a < M.SYSMISS]
    if t == "double":
        return True
    if t == "float":
        with np.errstate(over="ignore"):
            exact = v.astype(np.float32).astype(np.float64) == v
        return bool(np.all(exact & (np.abs(v) <= FLOAT_MAX)))
    lo, hi = RANGE[t]
    return bool(np.all((v == np.floor(v)) & (v >= lo) & (v <= hi)))


def text_bytes(s):
    """The bytes a file holds for s, or None if reading them gives different text.

    Bytes that are not UTF-8 are kept one by one. Joining two such pieces can spell a real character,
    which the file gives back as that character: text that no longer equals what was compared here.
    """
    try:
        return s.encode("utf-8")
    except UnicodeEncodeError:
        pass
    try:
        b = s.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        return None
    return b if b.decode("utf-8", "surrogateescape") == s else None


def storable(data, t):
    """True if a .dta column of type t gives every value back unchanged."""
    if is_str(t):
        cells = [text_bytes(s) for s in data]
        if t == "strL":
            return None not in cells
        # A fixed-width cell ends at its first zero byte, so text holding one comes back shorter.
        width = int(t[3:])
        return width <= MAX_STR and all(b is not None and len(b) <= width and b"\0" not in b for b in cells)
    a = np.asarray(data, dtype=np.float64)
    # A NaN in a float or double column is written as ".", which `save` refuses for a dataset in use;
    # an integer column would turn it into a number.
    if t in RANGE and np.isnan(a).any():
        return False
    # Only the 27 missing codes have a place in a narrower type; any other number past the limit would become ".".
    return fits(a, t) and (t == "double" or bool(np.isin(a[a >= M.SYSMISS], list(M.CODE_OF)).all()))


class UnwitnessedLabel:
    """A variable label a command sets but no published log shows: reading it refuses.

    Setting a new label replaces it, so `label variable` after the command works as usual.
    """
    __slots__ = ("reason",)

    def __init__(self, reason):
        self.reason = reason


class Variable:
    __slots__ = ("name", "type", "data", "format", "_label", "vlabel")

    def __init__(self, name, type, data, format=None, label="", vlabel=""):
        self.name = name
        self.type = type
        self.data = data
        self.format = format or default_format(type)
        self.label = label or ""
        self.vlabel = vlabel or ""

    @property
    def label(self):
        if isinstance(self._label, UnwitnessedLabel):
            from .errors import Unsupported
            raise Unsupported(self._label.reason)
        return self._label

    @label.setter
    def label(self, value):
        self._label = value

    @property
    def isstr(self):
        return is_str(self.type)

    def copy(self):
        return Variable(self.name, self.type, self.data.copy(), self.format, self._label, self.vlabel)


class TimeDeclaration(NamedTuple):
    panel: Variable | None
    time: Variable | None
    delta: int

    @property
    def keys(self):
        return tuple(var for var in (self.panel, self.time) if var is not None)


class Dataset:
    def __init__(self, vars=None, label="", value_labels=None, chars=None):
        self.vars = list(vars or [])
        self.label = label or ""
        self.value_labels = value_labels or {}
        self.chars = chars or {}
        self.sortedby = []
        self.varabbrev = True
        self.notes = {}
        self.filename = ""
        self.timestamp = ""
        self.changed = False
        self.row_epoch = 0  # counts the calls that dropped or reordered rows (an e(sample) mask goes stale)
        self._time_declaration = None
        # Reason string when row order is unspecified. Commands that read row order may refuse.
        self.order_unsettled = None
        # Variables a command creates in the original but that we do not build: name -> command.
        # Reading the variable list while any are present refuses (it would silently omit them).
        self.unbuilt = {}

    @property
    def time_declaration(self):
        declaration = self._time_declaration
        if declaration is not None and all(var in self.vars for var in declaration.keys):
            return declaration

    @time_declaration.setter
    def time_declaration(self, declaration):
        self._time_declaration = declaration

    def require_complete_varlist(self, what):
        if self.unbuilt:
            names = " ".join(sorted(self.unbuilt))
            raise Unsupported(f"{what} reads the variable list, which lacks {names} created by "
                              f"{self.unbuilt[min(self.unbuilt)]} (not built)")

    def require_row_order(self, what):
        if self.order_unsettled:
            raise Unsupported(f"{what} reads row order: {self.order_unsettled}")

    # --- shape -----------------------------------------------------------
    @property
    def N(self):
        return len(self.vars[0].data) if self.vars else getattr(self, "_N", 0)

    def set_obs(self, n):
        old = self.N
        if n < old:
            raise StataError("observation number out of range", 198)
        for v in self.vars:
            extra = n - old
            if v.isstr:
                v.data = np.concatenate([v.data, np.array([""] * extra, dtype=object)])
            else:
                v.data = np.concatenate([v.data, np.full(extra, M.SYSMISS)])
        self._N = n

    # --- lookup ----------------------------------------------------------
    def names(self):
        self.require_complete_varlist("this command")
        return [v.name for v in self.vars]

    def has(self, name):
        return any(v.name == name for v in self.vars)

    def varindex(self, name):
        for i, v in enumerate(self.vars):
            if v.name == name:
                return i
        raise StataError(f"variable {name} not found", 111)

    def find(self, name, abbrev=None):
        """Resolve a single variable name, allowing unique abbreviations."""
        for v in self.vars:
            if v.name == name:
                return v
        if abbrev is None:
            abbrev = self.varabbrev
        if name in self.unbuilt or (abbrev and any(u.startswith(name) for u in self.unbuilt)):
            raise Unsupported(f"variable {name} may be one that {self.unbuilt.get(name, 'a command')} "
                              f"creates and we do not build")
        if abbrev:
            hits = [v for v in self.vars if v.name.startswith(name)]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                raise StataError(f"{name} ambiguous abbreviation", 111)
        raise StataError(f"variable {name} not found", 111)

    def var(self, name):
        return self.find(name)

    def expand_varlist(self, tokens, allow_new=False):
        """Expand a list of name patterns (wildcards, ranges) into names."""
        out = []
        names = [v.name for v in self.vars]
        toks = list(tokens)
        i = 0
        while i < len(toks):
            t = toks[i]
            if self.unbuilt and (t == "_all" or "-" in t or any(c in t for c in "*?~")
                                 or (i + 1 < len(toks) and toks[i + 1] == "-")):
                self.require_complete_varlist(f"varlist {t}")
            if i + 2 < len(toks) and toks[i + 1] == "-":
                a = self.find(t).name
                b = self.find(toks[i + 2]).name
                ia, ib = names.index(a), names.index(b)
                if ia > ib:
                    raise StataError(f"{t}-{toks[i + 2]}: variables out of order", 111)
                out.extend(names[ia:ib + 1])
                i += 3
                continue
            if "-" in t and not t.startswith("-") and not t.endswith("-") and "*" not in t:
                a, b = t.split("-", 1)
                a, b = self.find(a).name, self.find(b).name
                ia, ib = names.index(a), names.index(b)
                if ia > ib:
                    raise StataError(f"{t}: variables out of order", 111)
                out.extend(names[ia:ib + 1])
            elif any(c in t for c in "*?~"):
                pat = t.replace("~", "?")
                hits = [n for n in names if fnmatch.fnmatchcase(n, pat)]
                if not hits:
                    raise StataError(f"variable {t} not found", 111)
                out.extend(hits)
            elif t == "_all":
                out.extend(names)
            else:
                if allow_new and not self._resolvable(t):
                    out.append(t)
                else:
                    out.append(self.find(t).name)
            i += 1
        return out

    def _resolvable(self, t):
        try:
            self.find(t)
            return True
        except StataError:
            return False

    # --- modification ----------------------------------------------------
    def add(self, var):
        if var.name in self.unbuilt:
            raise Unsupported(f"creating {var.name}, which {self.unbuilt[var.name]} creates and we do not build")
        if self.has(var.name):
            raise StataError(f"variable {var.name} already defined", 110)
        self.vars.append(var)
        self.changed = True

    def drop_vars(self, names):
        s = set(names)
        if self._time_declaration and any(var.name in s for var in self._time_declaration.keys):
            self._time_declaration = None
        self.vars = [v for v in self.vars if v.name not in s]
        self.sortedby = [n for n in self.sortedby if n not in s] if not (s & set(self.sortedby)) else self.sortedby[:self._first_dropped(s)]
        self.changed = True
        if not self.vars:
            self._N = 0

    def _first_dropped(self, s):
        for i, n in enumerate(self.sortedby):
            if n in s:
                return i
        return len(self.sortedby)

    def keep_rows(self, mask):
        mask = np.asarray(mask, dtype=bool)
        for v in self.vars:
            v.data = v.data[mask]
        self.changed = True
        self.row_epoch += 1

    def take_rows(self, idx):
        for v in self.vars:
            v.data = v.data[idx]
        self.changed = True
        self.row_epoch += 1

    def clear(self):
        self.__init__()

    def copy(self):
        d = Dataset([v.copy() for v in self.vars], self.label, {k: dict(t) for k, t in self.value_labels.items()},
                    {k: dict(t) for k, t in self.chars.items()})
        d.sortedby = list(self.sortedby)
        d.order_unsettled = self.order_unsettled
        d.unbuilt = dict(self.unbuilt)
        d.varabbrev = self.varabbrev
        d.filename = self.filename
        d.timestamp = self.timestamp
        d._N = self.N
        declaration = self.time_declaration
        if declaration is not None:
            copies = dict(zip(self.vars, d.vars))
            d.time_declaration = TimeDeclaration(
                copies.get(declaration.panel), copies.get(declaration.time), declaration.delta
            )
        return d

    def sort(self, names, *, stable=False, order_source=None):
        if self.N == 0 or not names:
            self.sortedby = list(names)
            return
        keys = []
        for n in reversed(names):
            v = self.find(n)
            keys.append(v.data.astype(str) if v.isstr else v.data)
        idx = np.lexsort(keys) if len(keys) > 1 else np.argsort(keys[0], kind="stable")
        if self.already_sorted([self.find(n).name for n in names], idx):
            return  # decisions 17: already sorted is left alone, order and mark unchanged
        self.take_rows(idx)
        self.sortedby = [self.find(n).name for n in names]
        # stable keeps tied rows in incoming order: it adds no mark, but unique keys still settle it
        self.update_sort_order(self.sortedby, None if stable else order_source)

    def already_sorted(self, names, idx):
        """True when our sort record begins with `names` and the rows really are in that
        order (idx is the stable sorting permutation). A stale record never counts."""
        return bool(names) and self.sortedby[:len(names)] == list(names) and bool(np.all(idx == np.arange(self.N)))

    def update_sort_order(self, names, source=None):
        """Track adjacent ties after sorting; only explicit sort commands introduce a mark."""
        if not source and not self.order_unsettled:
            return
        ties = np.ones(max(self.N - 1, 0), dtype=bool)
        for name in names:
            data = self.var(name).data
            ties &= data[1:] == data[:-1]
        if not ties.any():
            self.order_unsettled = None
            return
        if source and not self.order_unsettled:
            keys = set(names)
            for var in self.vars:
                if var.name not in keys and (ties & (var.data[1:] != var.data[:-1])).any():
                    self.order_unsettled = f"{source} has ties between distinguishable rows"
                    break
