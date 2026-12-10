"""matrix: build, fill, copy from results, name rows and columns, join, drop; element reads in expressions.

One session-level table (`it.matrices`), double precision, separate from scalars. A stored matrix is a
`Matrix`: a 2-D float64 array (missing values use the engine's encoding, missing.py) plus optional row and
column names (None = no names recorded). Every form builds a new array, so no two matrices share storage.

Everything outside the forms in docs/estimators/matrix.md raises Unsupported.
"""

import re

import numpy as np

from .. import expr as X
from .. import missing as M
from ..dataset import Variable
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import scan

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
RESULT = re.compile(r"([re])\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\Z")
MAX_ELEMENTS = 25_000_000
# Function names that take matrices: never evaluated, always a refusal inside a `matrix` command.
MATRIX_FUNCTIONS = {"inv", "syminv", "invsym", "det", "trace", "diag", "vec", "vecdiag", "corr", "cholesky",
                    "hadamard", "matuniform", "sweep", "solve", "norm", "mreldif", "issymmetric", "rownumb",
                    "colnumb", "rownames", "colnames", "I", "J"}
OTHER_FORMS = {"list", "dir", "input", "accum", "glsaccum", "svd", "symeigen", "eigenvalues", "eigenvectors",
               "roweq", "coleq", "score", "rename", "post", "vecaccum", "opaccum", "dissimilarity", "makeCns",
               "get", "mlog"}


class Matrix:
    __slots__ = ("a", "rn", "cn", "re", "ce")

    def __init__(self, a, rn=None, cn=None, re=None, ce=None):
        self.a = a
        self.rn = rn
        self.cn = cn
        self.re = re  # row equation names (a conjoint e(results) matrix); only a plain copy keeps them
        self.ce = ce  # one column equation name shared by every column (esttab's r(coefs)); plain copies and row joins keep it

    def names(self, axis):
        """Row (axis 0) or column (axis 1) names: the recorded ones, else the defaults r1, r2, … / c1, c2, …"""
        have = self.rn if axis == 0 else self.cn
        if have is not None:
            return list(have)
        return [f"{'r' if axis == 0 else 'c'}{k + 1}" for k in range(self.a.shape[axis])]

    def copy(self):
        return Matrix(self.a.copy(), None if self.rn is None else list(self.rn), None if self.cn is None else list(self.cn),
                      None if self.re is None else list(self.re), self.ce)


# --- reading matrices ----------------------------------------------------------------------------------------------

def stored(it, name):
    m = it.matrices.get(name)
    if m is None:
        raise StataError(f"matrix {name} not found", 111)
    return m


def _names(e, n):
    cols = e.get("_colnames")
    return list(cols) if cols is not None and len(cols) == n else None


def result_matrix(it, kind, name):
    """A copy of r(name) or e(name) when it is a matrix; None when it is absent or not a matrix."""
    if kind == "e":
        if name == "sample":
            raise Unsupported("matrix from e(sample)")
        held = it.e.get(name)
        if isinstance(held, Matrix):  # a stored result that is already a matrix (conjoint e(results…)): a plain copy
            return held.copy()
        if name in it.e.get("_unpinned", ()):
            raise Unsupported(f"matrix from e({name}): {it.e['_unpinned'][name]}")
        if name in ("b", "V") and any(col in it.e.get("_unpinned", ()) for col in it.e.get("_colnames", ())):
            raise Unsupported(f"matrix from e({name}) holding coefficients that are not pinned")
        if name == "b":
            b = it.e.get("_b")
            if b is None:
                return None
            a = np.array(b, dtype=np.float64).reshape(1, -1)
            return Matrix(a, None, _names(it.e, a.shape[1]))
        if name == "V":
            v = it.e.get("V")
            if v is None:
                return None
            a = np.array(v, dtype=np.float64)
            names = _names(it.e, a.shape[0])
            return Matrix(a, names, None if names is None else list(names))
        v = it.e.get(name)
        names = _names(it.e, v.shape[1]) if isinstance(v, np.ndarray) and v.ndim == 2 else None
    else:
        v = it.r_results().get(name)
        if isinstance(v, Matrix):  # a returned matrix that carries its row and column names (esttab's r(coefs))
            return v.copy()
        names = None
    if isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype.kind == "f":
        return Matrix(v.copy(), None, names)
    return None


def node_matrix(ev, node):
    """The matrix named by an expression-tree node: `A`, `r(name)` or `e(name)`."""
    it = ev.it
    if node.k == "var":
        return stored(it, node.a[0])
    if node.k == "call" and node.a[0] in ("r", "e") and len(node.a[1]) == 1 and node.a[1][0].k == "var":
        kind, name = node.a[0], node.a[1][0].a[0]
        m = result_matrix(it, kind, name)
        if m is None:
            if kind == "e" and not it.e:
                raise StataError("last estimates not found", 301)
            raise StataError(f"matrix {kind}({name}) not found", 111)
        return m
    raise Unsupported("matrix function argument that is not a matrix name or r()/e() matrix")


def _index(ev, node, what):
    v = ev.eval(node)
    if isinstance(v, np.ndarray):
        if v.size != 1:
            raise Unsupported(f"{what} index that is not a single number")
        v = v.reshape(-1)[0]
    if isinstance(v, str):
        raise StataError("type mismatch", 109)
    v = float(v)
    if v >= M.SYSMISS or v < 1:
        raise StataError("subscript invalid", 3301)
    if v != int(v):
        raise Unsupported(f"non-integer matrix {what} index")
    return int(v)


def element(ev, m, inode, jnode):
    """A[i,j] for expressions. Evaluates i, then j."""
    i = _index(ev, inode, "row")
    j = _index(ev, jnode, "column")
    r, c = m.a.shape
    if i > r or j > c:
        raise StataError("subscript invalid", 3301)
    return float(m.a[i - 1, j - 1])


def fn_el(ev, args):
    if len(args) != 3:
        raise StataError("invalid syntax", 198)
    return element(ev, node_matrix(ev, args[0]), args[1], args[2])


def fn_rowsof(ev, args):
    if len(args) != 1:
        raise StataError("invalid syntax", 198)
    return float(node_matrix(ev, args[0]).a.shape[0])


def fn_colsof(ev, args):
    if len(args) != 1:
        raise StataError("invalid syntax", 198)
    return float(node_matrix(ev, args[0]).a.shape[1])


# --- building matrices ---------------------------------------------------------------------------------------------

def _split_all(text, sep):
    parts, start = [], 0
    for i, c, depth, quoted in scan(text):
        if not quoted and depth == 0 and c == sep:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def _wrapped(text):
    """True when the first character is a `(` whose match is the last character."""
    if not text.startswith("(") or not text.endswith(")"):
        return False
    return all(depth >= 1 for i, c, depth, quoted in scan(text) if i < len(text) - 1)


def _scalar(it, text):
    """A scalar expression's value. A matrix used as a scalar, or a matrix function, is algebra: refused."""
    toks = X.tokenize(text)
    for i, (kind, tok) in enumerate(toks):
        if kind != "name":
            continue
        nxt = toks[i + 1][1] if i + 1 < len(toks) else None
        if nxt == "(" and tok in MATRIX_FUNCTIONS:
            raise Unsupported(f"matrix function {tok}()")
        if nxt not in ("(", "[") and tok in it.matrices and tok not in it.scalars:
            try:
                it.ds.find(tok)
            except StataError:
                raise Unsupported(f"matrix algebra: {text.strip()}") from None
    v = it.eval_scalar_expr(text)
    if isinstance(v, str):
        raise StataError("type mismatch", 109)
    return float(v)


def _dim(it, text, what):
    v = _scalar(it, text)
    if v >= M.SYSMISS or v != int(v) or v < 1:
        raise Unsupported(f"J() with a {what} count that is not a positive whole number")
    return int(v)


def _make_j(it, text):
    args = _split_all(text[2:-1], ",")
    if len(args) != 3:
        raise Unsupported("J() with other than three arguments")
    r = _dim(it, args[0], "row")
    c = _dim(it, args[1], "column")
    if r * c > MAX_ELEMENTS:
        raise Unsupported("matrix larger than the engine's limit")
    return Matrix(np.full((r, c), _scalar(it, args[2]), dtype=np.float64))


def _join(parts, axis):
    """axis 1 joins columns (`,`), axis 0 joins rows (`\\`)."""
    if len(parts) == 1:
        return parts[0]
    other = 0 if axis == 1 else 1
    if any(p.a.shape[other] != parts[0].a.shape[other] for p in parts):
        raise StataError("conformability error", 503)
    if any(p.re is not None for p in parts):
        raise Unsupported("joining a matrix that has row equation names")
    equations = {p.ce for p in parts}
    if equations != {None} and (axis == 1 or len(equations) != 1):
        raise Unsupported("joining matrices with column equation names other than rows of one shared equation")
    a = np.concatenate([p.a for p in parts], axis=axis)
    # Names along the joined axis, when any piece has names: the pieces' names end to end, an unnamed piece
    # contributing c1, c2, … of its own (witnessed: an open log prints a named matrix joined with an unnamed one-column J() matrix, and the new column is c1).
    # When no piece has names the result has none (the defaults r1, r2, … count along the result); that and the first
    # piece's names kept on the other axis are not witnessed.
    recorded = [p.cn if axis == 1 else p.rn for p in parts]
    along = None if all(r is None for r in recorded) else [n for p in parts for n in p.names(axis)]
    first = parts[0]
    kept = first.rn if axis == 1 else first.cn
    kept = None if kept is None else list(kept)
    return Matrix(a, kept, along) if axis == 1 else Matrix(a, along, kept, None, parts[0].ce)


def _transpose(m):
    if m.re is not None:
        raise Unsupported("transposing a matrix that has row equation names")
    if m.ce is not None:
        raise Unsupported("transposing a matrix that has a column equation name")
    return Matrix(m.a.T.copy(), None if m.cn is None else list(m.cn), None if m.rn is None else list(m.rn))


def build(it, text, scalar_ok=False):
    """Evaluate a matrix expression of the supported shapes: J(), a name, r()/e() matrix, transpose, joins."""
    text = text.strip()
    if not text:
        raise StataError("invalid syntax", 198)
    rows = _split_all(text, "\\")
    if len(rows) > 1:
        return _join([build(it, p, True) for p in rows], 0)
    cols = _split_all(text, ",")
    if len(cols) > 1:
        return _join([build(it, p, True) for p in cols], 1)
    if text.endswith("'"):
        return _transpose(build(it, text[:-1]))
    if _wrapped(text):
        return build(it, text[1:-1], True)
    if re.match(r"J\s*\(", text) and text.endswith(")"):
        return _make_j(it, re.sub(r"^J\s*\(", "J(", text))
    m = RESULT.match(text)
    if m:
        got = result_matrix(it, m.group(1), m.group(2))
        if got is not None:
            return got
        if not scalar_ok:
            if m.group(1) == "e" and not it.e:
                raise StataError("last estimates not found", 301)
            raise StataError(f"matrix {text} not found", 111)
    elif NAME.match(text) and text in it.matrices:
        return it.matrices[text].copy()
    if scalar_ok:
        return Matrix(np.array([[_scalar(it, text)]]))
    raise Unsupported(f"matrix expression {text}")


# --- the command ---------------------------------------------------------------------------------------------------

def _check_name(name):
    if not NAME.match(name) or len(name) > 32:
        raise StataError(f"{name} invalid name", 198)


def _set_names(it, which, name, text):
    m = stored(it, name)
    if m.re is not None:
        raise Unsupported(f"matrix {which} on a matrix that has row equation names")
    names = text.split()
    if any(not NAME.match(n) or len(n) > 32 for n in names):
        raise Unsupported(f"matrix {which} with a name that is not a simple name (equation names, operators)")
    n = m.a.shape[0] if which == "rownames" else m.a.shape[1]
    if len(names) != n:
        raise Unsupported(f"matrix {which} with {len(names)} names for {n} {'rows' if which == 'rownames' else 'columns'}")
    if which == "rownames":
        m.rn = names
    else:
        m.cn = names


def _drop(it, text):
    names = text.split()
    if not names:
        raise StataError("invalid syntax", 198)
    if names == ["_all"]:
        it.matrices.clear()
        return
    for n in names:
        stored(it, n)
    for n in names:
        del it.matrices[n]


LIST_WIDTH = 12


def _list_cell(value):
    """One `matrix list` cell, as far as the 88 cells of the two logged lists pin the format.

    |x| from 1.8e-5 to below 1: eight decimals, trailing zeros dropped, no leading zero (.31946208, .0263519,
    .00002417, -.04172365). |x| below 8.2e-6 down to 1e-9: mantissa with three decimals and a two-digit
    exponent (4.812e-07, 6.395e-06, 1.274e-09). Zero, values from 1, the interval between the smallest fixed and
    the largest exponent cell, a cell that rounds to magnitude 1, a mantissa that would end in zero,
    and missing values refuse.
    """
    x = abs(value)
    if not np.isfinite(value) or x >= 1 or x < 1e-9 or 8.2e-6 < x < 1.8e-5:
        raise Unsupported("matrix list of a value outside the witnessed forms (zero, missing, from 1, below 1e-9, "
                          "or between 8.2e-6 and 1.8e-5)")
    if x >= 1.8e-5:
        text = f"{value:.8f}".rstrip("0")
        if text in ("1.", "-1."):
            raise Unsupported("matrix list of a cell that rounds to magnitude 1 (not witnessed)")
        text = text.replace("0.", ".", 1) if text.startswith("0.") else text.replace("-0.", "-.", 1)
    else:
        text = f"{value:.3e}"
        if text.split("e")[0].endswith("0"):
            raise Unsupported("matrix list of an exponent cell whose mantissa ends in zero (not witnessed)")
    if len(text) > LIST_WIDTH - 1:
        raise Unsupported(f"matrix list cell {text!r} wider than the witnessed column")
    return text


def _list(it, text):
    """`matrix list NAME` for a matrix whose columns share one equation name (esttab's r(coefs) and their row joins).

    Witnessed twice in the QQGCLX author log (16 x 4 and 8 x 3, equation `active`): a blank line, the
    `name[r,c]` line, the equation line, the column-name line, then one row per line with the row name
    left-aligned and each cell right-aligned in 12 columns. The equation line ends each name one character
    to the right of its column, as the colon takes the separator space. Everything else refuses.
    """
    name = text.strip()
    if not NAME.match(name):
        raise Unsupported("matrix list with options or more than one name")
    m = stored(it, name)
    if m.ce is None or m.re is not None or m.rn is None or m.cn is None:
        raise Unsupported("matrix list of a matrix without a column equation and both name sets (layout not witnessed)")
    r, c = m.a.shape
    rw = max(len(n) for n in m.rn)
    if any(len(n) > LIST_WIDTH - 1 for n in m.cn) or len(m.ce) > LIST_WIDTH - 2 or rw + LIST_WIDTH * c + 1 >= it.linesize():
        raise Unsupported("matrix list wider than the screen or a name wider than its column (column split not witnessed)")
    lines = ["", f"{name}[{r},{c}]",
             " " * rw + f"{m.ce + ':':>{LIST_WIDTH + 1}}" + f"{m.ce + ':':>{LIST_WIDTH}}" * (c - 1),
             " " * rw + "".join(f"{n:>{LIST_WIDTH}}" for n in m.cn)]
    for i in range(r):
        lines.append(f"{m.rn[i]:{rw}}" + "".join(f"{_list_cell(float(v)):>{LIST_WIDTH}}" for v in m.a[i]))
    for line in lines:
        it.print(line)


ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[(.*)\])?\s*=(?!=)\s*(.*)\Z", re.S)


@command("matrix", 3)
def cmd_matrix(it, rest):
    rest = rest.strip()
    if rest.startswith("define") and re.match(r"define\s+[A-Za-z_]", rest):
        rest = rest[6:].strip()
    word = rest.split(None, 1)[0] if rest else ""
    if not rest:
        raise StataError("invalid syntax", 198)
    m = re.match(r"(rownames|colnames)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\Z", rest, re.S)
    if m:
        return _set_names(it, m.group(1), m.group(2), m.group(3))
    if re.match(r"drop(\s|\Z)", rest):
        return _drop(it, rest[4:])
    if re.match(r"list\s+[A-Za-z_]", rest):
        return _list(it, rest[4:])
    m = ASSIGN.match(rest)
    if not m:
        if word in OTHER_FORMS:
            raise Unsupported(f"matrix {word}")
        raise Unsupported(f"matrix form: {rest}")
    name, sub, rhs = m.group(1), m.group(2), m.group(3)
    if sub is None:
        _check_name(name)
        it.matrices[name] = build(it, rhs)
        return
    target = stored(it, name)
    parts = _split_all(sub, ",")
    if len(parts) != 2:
        raise Unsupported("matrix element assignment with other than [row, column]")
    ev = X.Evaluator(it)
    ev.scalar = True
    ev.rows = np.array([0]) if it.ds.N else np.array([], dtype=np.int64)
    i = _index(ev, X.parse(parts[0]), "row")
    j = _index(ev, X.parse(parts[1]), "column")
    value = _scalar(it, rhs)
    r, c = target.a.shape
    if i > r or j > c:
        raise StataError("subscript invalid", 3301)
    target.a[i - 1, j - 1] = value


SVMAT = re.compile(r"double\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*name\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\Z")


@command("svmat")
def cmd_svmat(it, rest):
    form = SVMAT.fullmatch(rest)
    if form is None or form[2] in ("col", "eqcol", "matcol"):
        raise Unsupported("svmat requires double MATRIX, name(PREFIX) with a plain prefix")
    name, prefix = form.groups()
    _check_name(name)
    matrix = stored(it, name)
    ds = it.ds
    rows, cols = matrix.a.shape
    if not rows or not cols or rows > ds.N:
        raise Unsupported(f"svmat matrix shape {rows} by {cols} for {ds.N} observations")
    ds.require_row_order("svmat")

    if len(prefix) + len(str(cols)) > 32:
        raise Unsupported("svmat generated variable name longer than 32 characters")
    names = [f"{prefix}{i}" for i in range(1, cols + 1)]
    for name in names:
        if name in ds.unbuilt:
            raise Unsupported(f"svmat would collide with unbuilt variable {name}")
        if ds.has(name):
            raise StataError(f"variable {name} already defined", 110)

    variables = []
    for name, column in zip(names, matrix.a.T):
        data = np.full(ds.N, M.SYSMISS)
        data[:rows] = column
        variables.append(Variable(name, "double", data))
    for variable in variables:
        ds.add(variable)
