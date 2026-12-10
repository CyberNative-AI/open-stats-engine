"""conjoint Y A1 ... Ak [if], est(amce|mm) id(v) [constraint(Ai#Aj)] [subgroup(v)] [base(# ...)]

Built only from what one open log shows (docs/estimators/conjoint.md): 15 calls of a user-written package, none of
its source or help read. Each call is one clustered least-squares fit per block (the whole sample, or one subgroup
value):

  est(amce) with constraint(A#B): Y on a constant, the other attributes' level dummies (base level left out) and
      dummies for the A x B cells that occur in the block. An unconstrained attribute's AMCE is its coefficient; a
      constrained attribute's level effect is the mean, over the other attribute's levels that occur with both the
      level and the base, of the fitted-cell-mean difference (uniform weights, not the empirical shares).
  est(mm): per attribute, Y on that attribute's level dummies with no constant; H0 is 0.5.
  Standard errors cluster on id() with the CR1 factor G/(G-1) * (N-1)/(N-k); t, p and the interval use t(G-1).

Everything the log does not show refuses, naming it.
"""
from decimal import ROUND_HALF_UP, Decimal
import re

import numpy as np
from scipy import stats as SS

from .. import missing as M
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_standard
from .data import row_mask
from .matrix import Matrix

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
RULE = 90          # one `{hline}` at `set linesize 90`, the only line size the log shows
TABLE_RULE = 86
LABEL_W = 25
HEAD = "        Variable / Levels |     Est.        SE         t     P>|t|       LCI       UCI "
TITLES = {"amce": "Estimated average marginal component effects (AMCEs) ",
          "mm": "Estimated marginal means (MMs) "}
ALLOWED_OPTIONS = ("est", "id", "constraint", "subgroup", "base")
UNREAD = ("conjoint results are read only as `matrix NAME = e(results…)`, and e(graph_code) after a subgroup mm call; "
          "no open log reads another one")


class _Unread(dict):
    """`_unpinned` for a conjoint result: every e() name that no open log reads refuses on read."""

    def __init__(self, readable):
        super().__init__()
        self.readable = set(readable)

    def __contains__(self, name):
        return name not in self.readable

    def __getitem__(self, name):
        return UNREAD


def result_name(label):
    """A matrix row name from a value label: other characters become `_`, a leading digit gets `_`."""
    out = re.sub(r"[^A-Za-z0-9_]", "_", label)
    return "_" + out if out[:1].isdigit() else out


def _cr1_fit(x, y, cluster):
    """OLS with the CR1 cluster covariance. `cluster` holds one integer 0..G-1 per row."""
    n, k = x.shape
    groups = int(cluster.max()) + 1
    if groups < 2 or n <= k or np.linalg.matrix_rank(x) < k:
        raise Unsupported("conjoint: design not of full rank, or fewer than two respondents")
    xtx_inv = np.linalg.inv(x.T @ x)
    b = xtx_inv @ (x.T @ y)
    score = x * (y - x @ b)[:, None]
    sums = np.zeros((groups, k))
    np.add.at(sums, cluster, score)
    v = xtx_inv @ (sums.T @ sums) @ xtx_inv * (groups / (groups - 1) * (n - 1) / (n - k))
    return b, v, groups


def _row(est, se, groups, h0):
    if not (np.isfinite(est) and np.isfinite(se) and se > 0):
        raise Unsupported("conjoint: a standard error that is not a positive number")
    t = (est - h0) / se
    q = SS.t.ppf(0.975, groups - 1)
    return [est, se, t, 2 * SS.t.sf(abs(t), groups - 1), est - q * se, est + q * se]


def _fit_mm(data, y, cluster, attrs):
    out = []
    for a in attrs:
        codes = data[a["name"]]
        n_l = np.array([(codes == lv).sum() for lv in a["levels"]], dtype=np.float64)
        sums = np.array([y[codes == lv].sum() for lv in a["levels"]])
        means = sums / n_l                       # the level means: each is exactly sum / count
        x = np.column_stack([(codes == lv).astype(np.float64) for lv in a["levels"]])
        _, v, groups = _cr1_fit(x, y, cluster)   # the slopes of a no-constant dummy fit are these means
        out.append([_row(float(m), float(np.sqrt(v[i, i])), groups, 0.5) for i, m in enumerate(means)])
    return out, groups


def _fit_amce(data, y, cluster, attrs, pair, base):
    cols, names = [np.ones(len(y))], ["_cons"]
    for a, b0 in zip(attrs, base):
        if a["name"] in pair:
            continue
        for lv in a["levels"]:
            if lv != b0:
                cols.append((data[a["name"]] == lv).astype(np.float64))
                names.append((a["name"], lv))
    first, second = pair
    cells = sorted(set(zip(data[first].astype(int).tolist(), data[second].astype(int).tolist())))
    for u, w in cells[1:]:
        cols.append(((data[first] == u) & (data[second] == w)).astype(np.float64))
        names.append(("cell", u, w))
    b, v, groups = _cr1_fit(np.column_stack(cols), y, cluster)

    def cell(u, w):
        vec = np.zeros(len(names))
        if (u, w) != cells[0]:
            vec[names.index(("cell", u, w))] = 1.0
        return vec

    out = []
    for a, b0 in zip(attrs, base):
        rows = []
        for lv in a["levels"]:
            if lv == b0:
                rows.append(None)
                continue
            if a["name"] in pair:
                if a["name"] == first:
                    shared = [w for w in sorted({w for _, w in cells}) if (lv, w) in cells and (b0, w) in cells]
                    diffs = [cell(lv, w) - cell(b0, w) for w in shared]
                else:
                    shared = [u for u in sorted({u for u, _ in cells}) if (u, lv) in cells and (u, b0) in cells]
                    diffs = [cell(u, lv) - cell(u, b0) for u in shared]
                if not diffs:
                    raise Unsupported(f"conjoint: level {lv} of {a['name']} has no feasible cell shared with the "
                                      f"base level in the constrained pair; its effect cannot be estimated")
                vec = sum(diffs) / len(diffs)
            else:
                vec = np.zeros(len(names))
                vec[names.index((a["name"], lv))] = 1.0
            rows.append(_row(float(vec @ b), float(np.sqrt(vec @ v @ vec)), groups, 0.0))
        out.append(rows)
    return out, groups


def _fmt(x, width):
    """Four decimals, the exact value of the double rounded half up (a tie such as 1311/2400 = 0.54625 prints 0.5463)."""
    return format(Decimal(x).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP), "f").rjust(width)


def _print_table(it, attrs, results, est):
    it.print("-" * TABLE_RULE)
    it.print(HEAD)
    sep = "-" * 26 + "+" + "-" * 59
    for a, rows in zip(attrs, results):
        it.print(sep)
        it.print(f"{a['head']:<26}|" + " " * 59)
        for lv, row in zip(a["levels"], rows):
            text = a["texts"][lv]
            if row is None:
                nums = _fmt(0.0, 9) + "".join(f"{'.':>10}" for _ in range(5))
            else:
                nums = _fmt(row[0], 9) + "".join(_fmt(x, 10) for x in row[1:])
            it.print(f"{text:>{LABEL_W}} |{nums} ")
    it.print("-" * TABLE_RULE)


def _parse(it, rest):
    parsed = parse_standard(rest, using=False)
    if parsed.weight or parsed.in_ is not None or parsed.exp is not None:
        raise Unsupported("conjoint with a weight, an in range or an assignment")
    words = parsed.varlist.split()
    if len(words) < 3 or not all(NAME.match(w) for w in words):
        raise Unsupported("conjoint needs an outcome and at least two attributes, as full variable names")
    for name in parsed.options:
        if name not in ALLOWED_OPTIONS:
            raise Unsupported(f"conjoint option {name}")
        if len(re.findall(rf"(?<![A-Za-z0-9_.]){name}\s*\(", parsed.opt_text)) > 1:
            raise Unsupported(f"conjoint with {name}() given twice")
    opts = {}
    for name, value in parsed.options.items():
        if value is True:
            raise StataError(f"option {name}() requires a value", 198)
        opts[name] = value.strip()
    if opts.get("est") not in ("amce", "mm"):
        raise Unsupported(f"conjoint est({opts.get('est', '')}): only est(amce) and est(mm) are built")
    if "id" not in opts or not NAME.match(opts["id"]):
        raise Unsupported("conjoint without id() naming one variable")
    return parsed, words, opts


@command("conjoint")
def cmd_conjoint(it, rest):
    parsed, words, opts = _parse(it, rest)
    est = opts["est"]
    ds = it.ds
    if it.width() != RULE:
        raise Unsupported(f"conjoint at linesize {it.width()}: the layout is witnessed at {RULE} only")
    if it.settings.get("level", "95") not in ("95", "95.0"):
        raise Unsupported("conjoint at a confidence level other than 95")
    for name in words + [opts["id"]]:
        if not ds.has(name):
            ds.find(name)                        # Stata's own error 111 for a name that matches nothing
            raise Unsupported("conjoint with an abbreviated variable name")
    if len(set(words) | {opts["id"]}) != len(words) + 1:
        raise Unsupported("conjoint with a repeated variable, or id() among the variables")
    outcome = ds.find(words[0])
    attrs = [{"name": w} for w in words[1:]]
    idvar = ds.find(opts["id"])
    for v in [outcome, idvar] + [ds.find(a["name"]) for a in attrs]:
        if v.isstr:
            raise StataError("type mismatch", 109)

    # options that name more than the log shows
    pair = None
    if "constraint" in opts:
        parts = opts["constraint"].split()
        if len(parts) != 1:
            raise Unsupported("conjoint with more than one constraint pair")
        names = parts[0].split("#")
        if (len(names) != 2 or names[0] == names[1] or not all(n in words[1:] for n in names)
                or words.index(names[0]) > words.index(names[1])):
            raise Unsupported("conjoint constraint() other than Ai#Aj with Ai before Aj in the attribute list")
        pair = tuple(names)
    if est == "amce" and pair is None:
        raise Unsupported("conjoint est(amce) without constraint(): no open log shows it")
    if est == "mm" and pair is not None:
        raise Unsupported("conjoint est(mm) with constraint(): no open log shows it")
    base_text = opts.get("base")
    if base_text is not None and est == "mm":
        raise Unsupported("conjoint est(mm) with base(): no open log shows it")
    sub = None
    if "subgroup" in opts:
        if not NAME.match(opts["subgroup"]) or opts["subgroup"] in words or opts["subgroup"] == opts["id"]:
            raise Unsupported("conjoint subgroup() other than one variable that is not in the model")
        if not ds.has(opts["subgroup"]):
            ds.find(opts["subgroup"])            # error 111 when nothing matches
            raise Unsupported("conjoint with an abbreviated subgroup() name")
        sub = ds.var(opts["subgroup"])
        if sub.isstr:
            raise Unsupported("conjoint with a string subgroup variable")

    # the estimation sample: the if-condition, then complete cases
    mask = row_mask(it, parsed)
    used = [outcome, idvar] + [ds.var(a["name"]) for a in attrs]
    if any((v.data[mask] >= M.SYSMISS).any() for v in used):
        raise Unsupported("conjoint with a missing outcome, attribute or id in the sample: no open log has one, "
                          "so the drop rule is not witnessed")
    if not mask.any():
        raise StataError("no observations", 2000)
    y_all = outcome.data
    if not np.isin(y_all[mask], (0.0, 1.0)).all():
        raise Unsupported("conjoint with an outcome that is not 0/1")

    for a in attrs:
        var = ds.var(a["name"])
        values = var.data[mask]
        if (values != np.floor(values)).any():
            raise Unsupported(f"conjoint attribute {a['name']} with non-integer levels")
        a["levels"] = [int(v) for v in np.unique(values)]
        table = ds.value_labels.get(var.vlabel) if var.vlabel else None
        if table is None or any(lv not in table for lv in a["levels"]):
            raise Unsupported(f"conjoint attribute {a['name']} without a value label on every level: "
                              f"no open log shows the row text")
        a["texts"] = {lv: table[lv] for lv in a["levels"]}
        a["head"] = var.label
        if not a["head"]:
            raise Unsupported(f"conjoint attribute {a['name']} without a variable label")
        if len(a["head"]) > 26 or any(len(t) > LABEL_W for t in a["texts"].values()):
            raise Unsupported("conjoint label wider than the layout the log shows (25 for a level, 26 for a head)")
        names = [result_name(a["texts"][lv]) for lv in a["levels"]]
        if len(set(names)) != len(names) or any(len(n) > 32 for n in names):
            raise Unsupported(f"conjoint row names for {a['name']} repeat or are longer than 32 characters")
        a["rownames"] = names

    # base(): positional per attribute, in attribute order
    base = [a["levels"][0] for a in attrs]
    if base_text is not None:
        try:
            given = [int(tok) for tok in base_text.split()]
        except ValueError:
            raise Unsupported("conjoint base() with a token that is not a whole number") from None
        if len(given) != len(attrs):
            raise Unsupported("conjoint base() with other than one number per attribute")
        for a, g in zip(attrs, given):
            if a["levels"] != list(range(1, len(a["levels"]) + 1)) or g not in a["levels"]:
                raise Unsupported(f"conjoint base() for {a['name']}: levels are not coded 1..k, so a position "
                                  f"and a code could differ (not witnessed)")
            if a["name"] in pair and g != 1:
                raise Unsupported(f"conjoint base() other than 1 on constrained attribute {a['name']}: "
                                  f"no open log shows it")
        base = given

    # blocks
    blocks = [(None, mask)]
    if sub is not None:
        stable = ds.value_labels.get(sub.vlabel) if sub.vlabel else None
        present = sub.data[mask & (sub.data < M.SYSMISS)]
        if (present != np.floor(present)).any():
            raise Unsupported("conjoint subgroup variable with non-integer values")
        codes = [int(v) for v in np.unique(present)]
        if stable is None or any(c not in stable for c in codes):
            raise Unsupported("conjoint subgroup variable without a value label on every value")
        # rows with a missing subgroup value belong to no block (the log's block sizes show it)
        # A hyphenated value label such as "north-east" prints as `region = north_east` and names its matrix
        # results_north_east: a hyphen becomes `_` in both places (witnessed). Other characters follow the same rule
        # (not witnessed).
        blocks = [(re.sub(r"[^A-Za-z0-9_]", "_", stable[c]), mask & (sub.data == c)) for c in codes]
        if any(label[:1].isdigit() or not label for label, _ in blocks) or len({b[0] for b in blocks}) != len(blocks):
            raise Unsupported("conjoint subgroup label that starts with a digit, is empty or repeats after the "
                              "name rule: the e() name is not witnessed")

    data = {a["name"]: ds.var(a["name"]).data for a in attrs}
    computed = []
    for label, rows in blocks:
        yb = y_all[rows]
        _, cluster = np.unique(idvar.data[rows], return_inverse=True)
        cluster = cluster.reshape(-1)
        block = {k: v[rows] for k, v in data.items()}
        for a in attrs:
            if [int(v) for v in np.unique(block[a["name"]])] != a["levels"]:
                raise Unsupported(f"conjoint block lacks a level of {a['name']}: no open log shows that layout")
        if est == "mm":
            results, groups = _fit_mm(block, yb, cluster, attrs)
        else:
            results, groups = _fit_amce(block, yb, cluster, attrs, pair, base)
        computed.append((label, int(rows.sum()), groups, results))

    # print, then store
    stored = {}
    for label, n, groups, results in computed:
        if sub is not None:
            it.print("-" * RULE)
        it.print()
        it.print(TITLES[est])
        if sub is not None:
            it.print(f"{sub.name} = {label}")
        it.print(f"Number of observations = {n}")
        it.print(f"Number of respondents = {groups}")
        if est == "mm":
            it.print("H0 = 0.5")
        it.print()
        _print_table(it, attrs, results, est)
        if pair is not None:
            it.print(f"Note: constraints between {pair[0]}#{pair[1]}")
        if sub is not None:
            it.print()
        a = np.full((sum(len(x["levels"]) for x in attrs), 6), M.SYSMISS)
        rn, eq, k = [], [], 0
        for attr, rows in zip(attrs, results):
            for name, row in zip(attr["rownames"], rows):
                rn.append(name)
                eq.append(attr["name"])
                if row is None:
                    a[k, 0] = 0.0
                else:
                    a[k] = row
                k += 1
        m = Matrix(a, rn, None, eq)
        stored["results" if sub is None else f"results_{label}"] = m

    readable = set()
    if est == "mm" and sub is not None:      # the one e() read an open log shows: empty after this kind of call
        readable.add("graph_code")
        stored["graph_code"] = ""
    stored["cmd"] = "conjoint"
    stored["_unpinned"] = _Unread(readable)
    it.e = stored
