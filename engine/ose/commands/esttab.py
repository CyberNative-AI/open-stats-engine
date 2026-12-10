"""esttab: stored estimates on screen or in CSV, LaTeX, RTF, and tab-delimited text.

Learned from the authors' published CSV files and logs (HNPXO1 tables 2, 3, 5, 6,
7, 9, 10a-c, 11a-c, 12; docs/estimators/esttab.md). The CSV call shape:

    esttab names using FILE.csv, replace mtitle(names) se b(%12.4f)
        star(* 0.1 ** 0.05 *** 0.01) s(N r2_a, fmt(%9.0f %9.4f %9.4f)) compress nogaps

LaTeX export also accepts eststo models without an explicit model list.
RTF export also accepts stored models and the active estpost results.
The tab-text layout follows a documented reading of the community package.
"""
import os
import re
from decimal import ROUND_HALF_DOWN, ROUND_HALF_UP, Decimal, localcontext

import numpy as np
from scipy import stats as SS

from ..errors import StataError, Unsupported
from ..fmt import fmt_num, fmt_width
from ..interp import command, require_identified_coefficients
from ..missing import MAXDOUBLE
from ..rtf import render_table
from ..syntax import parse_options, parse_standard, split_top, unquote
from ..table import abbrev
from ..tex import table as tex_table
from .core import path_of, write_output
from .eststo import listed as eststo_names
from .matrix import Matrix, result_matrix

STARS = [(0.01, "***"), (0.05, "**"), (0.1, "*")]
STAR_LEGEND = "* p<0.1, ** p<0.05, *** p<0.01"
STAR_LEVELS = "* 0.10 ** 0.05 *** 0.01"
STAR_LEVELS_LEGEND = "* p<0.10, ** p<0.05, *** p<0.01"
# Without star(): census legend after `esttab` echoes with no star() option, 38 tables in 11 logs, e.g.
# Dataverse 7077429:1035; every other legend after such an echo traced to a wrapped star() option.
DEFAULT_STARS = [(0.001, "***"), (0.01, "**"), (0.05, "*")]
DEFAULT_LEGEND = "* p<0.05, ** p<0.01, *** p<0.001"
CSV_REQUIRED = {"mtitle", "se", "b", "star", "s", "compress", "nogaps"}
OPTIONS = CSV_REQUIRED | {"replace"}
TEX_OPTIONS = OPTIONS | {"title", "label", "starlevels", "stats", "varlabels", "coeflabels",
                        "order", "addnotes", "nomtitles"}
TEX_COEFFICIENT = re.compile(r"(?:(?:[0-9]+[bo]*|[cbo])\.)?[A-Za-z_]\w*"
                             r"(?:#(?:(?:[0-9]+[bo]*|[cbo])\.)?[A-Za-z_]\w*)*")
NORMAL_MODELS = {"logit", "margins"}
SE_NOTE = "Standard errors in parentheses"
RTF_FLAGS = {"replace", "nomtitle", "nonumber", "label"}
MODEL_RTF_FLAGS = {"replace", "label", "nogap", "onecell", "compress", "unstack", "r2", "obs", "legend"}
MODEL_RTF_ARGS = {"title", "mtitle", "mtitles", "keep", "order", "varlabels"}
MODEL_RTF_FIXED = re.compile(r"%([1-9][0-9]{0,2})\.([0-9]{1,3})f")
TAB_FLAGS = {"tab", "label", "nobaselevels", "nomtitles", "nonumbers", "r2", "replace"}
TAB_ARGS = {"b", "se", "eqlabels", "interaction", "scalars", "title", "star"}
FACTOR_LEVEL = re.compile(r"([0-9]+)(bn|b|o|bo)?\.([A-Za-z_]\w*)")
BASE_LEVEL = re.compile(r"(?:^|#)[0-9]*bo?\.")
USING_TARGET = re.compile(r'\s*using\s+(?:"[^"]+"|`"[^"]+"\x27|[^"\s]+)\s*')
MODEL_TARGET = re.compile(r"\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)*" + USING_TARGET.pattern)
RTF_CELL = re.compile(r"(\w+)(?:\(fmt\(([0-9]{1,2})\)\))?")


def _cell(text):
    """One CSV cell the way the table writer quotes it: ="text"."""
    return '="' + text + '"'


def _titles(arg, *, option="esttab mtitle()"):
    """mtitle() words: bare words or "quoted strings", one per model."""
    out, i, s = [], 0, arg.strip()
    while i < len(s):
        if s[i].isspace():
            i += 1
        elif s[i] == '"':
            j = s.find('"', i + 1)
            if j < 0:
                raise Unsupported(f"{option} with an unclosed quote")
            out.append(s[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < len(s) and not s[j].isspace():
                j += 1
            out.append(s[i:j])
            i = j
    return out


def _variable_labels(arg, *, command_name="esttab"):
    if not isinstance(arg, str):
        raise Unsupported(f"{command_name} varlabels() requires coefficient-label pairs")
    option = "esttab mtitle()" if command_name == "esttab" else f"{command_name} varlabels()"
    words = _titles(arg, option=option)
    keys = words[::2]
    if (not words or len(words) % 2 or len(set(keys)) != len(keys)
            or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.#]*", key) for key in keys)):
        raise Unsupported(f"{command_name} varlabels() requires coefficient-label pairs (quote labels with spaces)")
    return dict(zip(keys, words[1::2]))


def _check_options(o, *, tex=False):
    allowed = TEX_OPTIONS if tex else OPTIONS
    for name in o:
        if name not in allowed:
            raise Unsupported(f"esttab option {name}")
    required = {"se"} if tex else CSV_REQUIRED
    missing = sorted(required - set(o))
    if missing:
        raise Unsupported(f"esttab without {', '.join(missing)} (required table options)")
    for flag in ("replace", "compress", "nogaps", "label", "nomtitles"):
        if flag in o and o[flag] is not True:
            raise Unsupported(f"esttab {flag}() with an argument")
    if "nomtitles" in o and "mtitle" in o:
        raise Unsupported("esttab with both nomtitles and mtitle()")
    for opt in ("mtitle", "title"):
        if opt in o and not isinstance(o[opt], str):
            raise Unsupported(f"esttab {opt} requires an argument")
    for opt, value in (
        ("b", "%12.4f"),
        ("star", "* 0.1 ** 0.05 *** 0.01"),
    ):
        accepted = {value}
        if tex and opt == "b":
            accepted.add("%12.3f")
        if opt in o and " ".join(str(o[opt]).split()) not in accepted:
            formats = ", ".join(sorted(accepted))
            raise Unsupported(f"esttab {opt}({o[opt]}) (pinned: {formats})")
    if o["se"] is not True and (not tex or o["se"].strip() != "%12.3f"):
        raise Unsupported("esttab se() format")
    if "starlevels" in o:
        if "star" in o or " ".join(str(o["starlevels"]).split()) != STAR_LEVELS:
            raise Unsupported("esttab starlevels() requires the pinned cuts and no star()")
    if "coeflabels" in o and (not isinstance(o["coeflabels"], str) or o["coeflabels"].strip()):
        raise Unsupported("esttab coeflabels() with a nonempty argument")
    if "stats" in o and "s" in o:
        raise Unsupported("esttab with both s() and stats()")
    if "s" in o:
        names, formats = split_top(str(o["s"]))
        fmt = re.fullmatch(r"fmt\(([^()]*)\)", (formats or "").strip())
        if names.split() != ["N", "r2_a"] or fmt is None or fmt[1].split() != ["%9.0f", "%9.4f", "%9.4f"]:
            raise Unsupported(f"esttab s({o['s']}) requires N and adjusted R-squared in the pinned formats")


def _coef(est, name):
    """(b, se) of one coefficient name; base levels and omitted columns are (0, 0)."""
    require_identified_coefficients(est, (name,))
    cols = est["_colnames"]
    if name not in cols:
        return 0.0, 0.0
    j = cols.index(name)
    return float(est["_b"][j]), float(np.sqrt(est["V"][j, j]))


def _star(b, se, df_r, cuts=STARS):
    statistic = abs(b / se)
    p = 2 * (SS.norm.sf(statistic) if df_r is None else SS.t.sf(statistic, df_r))
    for cut, mark in cuts:
        if p < cut:
            return mark
    return ""


def _rows(ests):
    """Row names: each model's names in its own order, new names appended, _cons last."""
    rows = []
    for e in ests:
        for n in e["_fullnames"]:
            if n != "_cons" and n not in rows:
                rows.append(n)
    if any("_cons" in e["_fullnames"] for e in ests):
        rows.append("_cons")
    return rows


def _stats_rows(ests, stats, *, command_name="esttab", tex_stats=False, blank_r2_for_pseudo=False):
    for key, label, display in stats:
        cells = [label]
        for e in ests:
            if tex_stats and key == "r2_a" and e["cmd"] == "margins" and key not in e:
                cells.append("")
            elif blank_r2_for_pseudo and key == "r2" and key not in e and np.isfinite(e.get("r2_p", np.nan)):
                # estout help, stats(): a statistic missing for a model leaves an empty results cell.
                # Only a fit that stores a pseudo R-squared, so has no ordinary one; any other model
                # without e(r2) still refuses (the engine may simply not store it yet).
                cells.append("")
            elif np.isfinite(e.get(key, np.nan)):
                value = e[key]
                if isinstance(display, str):
                    cells.append(_fixed_number(value, display, f"e({key})"))
                else:
                    cells.append(f"{value:.{display}f}")
            elif key == "r2_a":
                raise Unsupported("esttab adjusted R-squared unavailable for a stored model (r2_a)")
            else:
                raise Unsupported(f"{command_name} {key} unavailable for a stored model")
        yield cells


def _table_stats(options):
    if "stats" not in options:
        result = [("N", "N", 0)]
        if "s" in options:
            result.append(("r2_a", "r2_a", 4))
        return result
    if not isinstance(options["stats"], str):
        raise Unsupported("esttab stats() requires arguments")
    names, suboptions = split_top(options["stats"])
    config = parse_options(suboptions or "")
    if (names.split() != ["N", "r2_a"] or config.keys() != {"fmt", "labels"}
            or str(config["fmt"]).split() != ["0", "2"] or not isinstance(config["labels"], str)):
        raise Unsupported("esttab stats() requires N and r2_a with fmt(0 2) and labels()")
    labels = _titles(config["labels"])
    if len(labels) != 2:
        raise Unsupported("esttab stats() requires one label per statistic")
    return list(zip(names.split(), labels, (0, 2)))


def _tex_rows(ests, order):
    names = dict.fromkeys(order.split()) if isinstance(order, str) else {}
    if not names or any(not TEX_COEFFICIENT.fullmatch(name) for name in names):
        raise Unsupported("esttab order() requires exact coefficient names")
    # Unlisted rows keep the default merged order (_rows: first appearance, _cons last).
    return list(names) + [name for name in _rows(ests) if name not in names]


def _tex_varlabels(arg, rows):
    error = "esttab varlabels() requires coefficient-label pairs (quote labels with spaces)"
    if not isinstance(arg, str) or split_top(arg)[1] is not None:
        raise Unsupported(error)
    words = _titles(arg, option="esttab varlabels()")
    keys = words[::2]
    if (not words or len(set(keys)) != len(keys)
            or any(not TEX_COEFFICIENT.fullmatch(key) for key in keys)):
        raise Unsupported(error)
    if len(words) % 2 and words[-1] in rows:
        raise Unsupported(f"{error}; missing label for {words[-1]}")
    return dict(zip(keys, words[1::2]))


@command("esttab", 4)
def cmd_esttab(it, rest):
    p = parse_standard(rest, using=True)
    if p.if_ is not None or p.in_ is not None or p.weight or p.exp is not None:
        raise Unsupported("esttab with if, in, weights or =exp")
    if p.using is None:
        return _write_screen(it, p)
    target = unquote(p.using)
    if target.lower().endswith(".txt"):
        if "tab" not in p.options:
            raise Unsupported(f"esttab using {target} without tab (fixed-width text is not supported)")
        if not MODEL_TARGET.fullmatch(split_top(rest)[0]):
            raise Unsupported("esttab tab text requires using a single filename and named stored models")
        return _write_tab(it, p, target)
    if target.lower().endswith(".rtf"):
        if not MODEL_TARGET.fullmatch(split_top(rest)[0]):
            raise Unsupported("esttab RTF requires using a single filename and optional stored model names")
        if not p.varlist and it.e.get("cmd") == "estpost":
            return _write_rtf(it, p, target)
        return _write_model_rtf(it, p, target)
    tex = target.lower().endswith(".tex")
    if not tex and not target.lower().endswith(".csv"):
        raise Unsupported(
            f"esttab using {target} (this file format is unsupported. "
            "To skip this export, comment out the command and rerun.)"
        )
    if tex and not MODEL_TARGET.fullmatch(split_top(rest)[0]):
        raise Unsupported("esttab LaTeX requires using a single filename")
    _check_options(p.options, tex=tex)
    names = p.varlist.split()
    if tex and not names:
        names = eststo_names(it)
    if not names:
        raise Unsupported("esttab requires stored eststo models" if tex else "esttab without model names")
    ests = _models(it, names, target="tex" if tex else "csv")
    stats_rows = list(_stats_rows(ests, _table_stats(p.options), tex_stats=tex and "stats" in p.options))
    lines = [[""] + [f"({i})" for i in range(1, len(names) + 1)]]
    if "mtitle" in p.options:
        titles = _titles(p.options["mtitle"])
        if len(titles) != len(names) or any('"' in t for t in titles):
            raise Unsupported("esttab mtitle() other than one plain title per model")
        lines.append([""] + titles)
    elif tex and "nomtitles" not in p.options:
        lines.append([""] + [e.get("depvar", "") for e in ests])

    labels = _labels(it, ests) if "label" in p.options else {}
    rows = _tex_rows(ests, p.options["order"]) if "order" in p.options else _rows(ests)
    overrides = _tex_varlabels(p.options["varlabels"], rows) if "varlabels" in p.options else {}
    if "starlevels" in p.options:
        cuts, legend = STARS, STAR_LEVELS_LEGEND
    elif "star" in p.options or not tex:
        cuts, legend = STARS, STAR_LEGEND
    else:
        cuts, legend = DEFAULT_STARS, DEFAULT_LEGEND
    b_format = ".3f" if p.options.get("b", "").strip() == "%12.3f" else ".4f"
    se_format = ".4f" if p.options["se"] is True else ".3f"
    lines.extend(_coefficient_rows(ests, labels, cuts, b_format=b_format, se_format=se_format,
                                   overrides=overrides, rows=rows))
    lines.extend(stats_rows)
    lines.extend([[SE_NOTE], [legend]])
    if tex:
        notes = []
        if "addnotes" in p.options:
            arg = p.options["addnotes"]
            if not isinstance(arg, str) or not (notes := _titles(arg, option="esttab addnotes()")):
                raise Unsupported("esttab addnotes() requires note text (quote each line with spaces)")
        title = unquote(p.options["title"]) if "title" in p.options else None
        data = tex_table(lines, title, notes)
    else:
        data = "".join(",".join(_cell(c) for c in cells) + "\n" for cells in lines).encode("utf-8", "surrogateescape")
    _save_table(it, p, target, data)


def _models(it, names, *, target):
    ests = []
    kinds = {"tex": NORMAL_MODELS | {"reghdfe", "regress"},
             "screen": {"margins"}, "csv": {"reghdfe", "clus_nway"}, "estout": {"logit", "xtreg", "xtlogit"},
             "rtf": None, "tab": {"regress"}}[target]
    command_name = {"estout": "estout", "tab": "esttab tab text"}.get(target, "esttab")
    for name in names:
        if name not in it.estimates:
            raise Unsupported(f"{command_name} model {name} (no stored estimate of that name)")
        est = it.estimates[name]
        kind = est.get("cmd")
        if kind == "teffects":
            raise Unsupported(f"{command_name} model {name} from teffects")
        if kind == "areg":
            raise Unsupported(f"{command_name} model {name} from areg (no log shows the columns an areg fit gets)")
        if target == "tab" and (
            "_eqnames" in est or any(":" in col for col in est.get("_fullnames", ()))
            or any(":" in col for col in est.get("_colnames", ()))
        ):
            raise Unsupported(f"{command_name} model {name} has multiple equations")
        if kinds is not None and kind not in kinds:
            raise Unsupported(f"{command_name} model {name} from {kind}")
        if target == "estout" and kind in {"xtreg", "xtlogit"} and est.get("model") != "fe":
            raise Unsupported(f"estout model {name} requires a fixed-effects fit")
        fields = ("_b", "_colnames", "V", "N")
        if kind != "margins":
            fields += ("depvar",)
        if any(key not in est for key in fields) or not np.isfinite(est["N"]):
            raise Unsupported(f"{command_name} model {name} has incomplete coefficient results")
        if target == "rtf":
            if "_eqnames" in est or any(":" in col for col in est["_colnames"]):
                raise Unsupported(f"esttab RTF model {name} has multiple equations (unstack requires one equation)")
            if est.get("_unpinned", {}).keys() - {"ll"}:
                raise Unsupported(f"esttab RTF model {name} holds results that are not pinned")
            if "df_r" in est and not 0 < est["df_r"] <= MAXDOUBLE:
                raise Unsupported(f"esttab RTF model {name} has no usable residual degrees of freedom")
        elif not _normal_stars(est, command_name) and not (np.isfinite(est.get("df_r", np.nan)) and est["df_r"] > 0):
            raise Unsupported(f"{command_name} model {name} has no usable residual degrees of freedom")
        if "_fullnames" not in est:
            if target == "csv":
                raise Unsupported(f"esttab model {name} has no full coefficient names")
            est = dict(est, _fullnames=est["_colnames"])
        ests.append(est)
    return ests


def _normal_stars(est, command_name):
    return est["cmd"] in NORMAL_MODELS or (command_name == "estout" and "df_r" not in est)


class _Labels:
    """Variable labels for the table rows, read only for the names a row shows.

    A label nobody shows is never read, so an unwitnessed label (center) refuses only where it would print.
    """

    def __init__(self, it, ests, *, max_length=None):
        self._vars = {}
        self._max_length = max_length
        for e in ests:
            ds = e.get("_sample_ds", it.ds)
            for var in ds.vars:
                self._vars.setdefault(var.name, []).append((var, ds.value_labels))

    def get(self, name, default):
        for var, _ in self._vars.get(name, ()):
            if var.label:
                    return var.label[:self._max_length]
        return default

    def level(self, name, level):
        labels = {tables.get(var.vlabel, {}).get(level) for var, tables in self._vars.get(name, ())}
        if not labels or None in labels:
            raise Unsupported(f"esttab tab text missing value label for {level}.{name}")
        if len(labels) != 1:
            raise Unsupported(f"esttab tab text conflicting value labels for {level}.{name}")
        return next(iter(labels))


def _labels(it, ests, *, max_length=None):
    return _Labels(it, ests, max_length=max_length)


def _row_label(row, labels):
    bits = []
    for bit in row.split("#"):
        prefix, sep, name = bit.rpartition(".")
        bits.append(prefix + sep + labels.get(name, name))
    return "#".join(bits)


def _checked_coef(est, row, command_name):
    b, se = _coef(est, row)
    if not np.isfinite(b) or not np.isfinite(se):
        raise Unsupported(f"{command_name} coefficient {row} has a nonfinite estimate or standard error")
    if se == 0.0 and b != 0.0:
        raise Unsupported(f"{command_name} coefficient {row} with zero standard error")
    return b, se


def _coefficient_rows(ests, labels, cuts, *, b_format=".4f", se_format=".4f", overrides=None,
                      command_name="esttab", rows=None):
    if rows is None:
        rows = _rows(ests)
    for row in rows:
        label = overrides.get(row) if overrides else None
        bs, ses = [label if label is not None else _row_label(row, labels)], [""]
        for e in ests:
            if row not in e["_fullnames"]:
                bs.append("")
                ses.append("")
                continue
            b, se = _checked_coef(e, row, command_name)
            if se == 0.0:
                bs.append(format(0., b_format))
                ses.append("(.)")
            else:
                df = None if _normal_stars(e, command_name) else e["df_r"]
                star = _star(b, se, df, cuts)
                # A margins post after a linear fit: releases that give margins the fit's residual degrees of
                # freedom test on t, older ones on the normal; no log pins which, so a star they disagree on refuses.
                fit_df = e.get("_fit_df_r") if e["cmd"] == "margins" else None
                if fit_df is not None and _star(b, se, fit_df, cuts) != star:
                    raise Unsupported(f"{command_name} star of {row} after a linear-fit margins post depends on "
                                      "the release (normal or t on the fit's degrees of freedom)")
                bs.append(f"{b:{b_format}}{star}")
                ses.append(f"({se:{se_format}})")
        yield bs
        yield ses


def _screen_row(cells, label_width, *, command_name, starred=False):
    """Right-align model cells before the three characters reserved for stars."""
    parts = [re.fullmatch(r"(.*?)(\*{0,3})", cell).groups() for cell in cells[1:]] if starred else [
        (cell, "") for cell in cells[1:]
    ]
    if any(len(value) > 13 for value, _ in parts):
        raise Unsupported(f"{command_name} screen cell wider than its column")
    return f"{cells[0]:{label_width}}" + "".join(f"{value:>13}{stars:3}" for value, stars in parts)


CI_NOTE = "95% confidence intervals in brackets"
# Width of the model column that holds an interval cell in the 16 witnessed displays of esttab with ci
# (Dataverse QQGCLX author log, topics 1-8 x two arms): 12 for the label, 23 for the model, 3 for stars.
CI_MODEL_WIDTH = 23


def _write_active_ci(it, p):
    """`esttab` with the one option `ci` or `se` on the active result of one posted `xlincom`: the table and r(coefs).

    `ci` is witnessed 16 times and `se` 8 times in the QQGCLX author log. The table prints the posted
    coefficient with stars on the t distribution of the fit's residual degrees of freedom, then its 95%
    interval in brackets (`ci`) or its standard error in parentheses (`se`), then N. The active model has no
    stored name, so the matrix returned in r(coefs) carries b, ci_l, ci_u and p (`ci`) or b, se and p (`se`).
    """
    e = it.e
    needed = ("_b", "V", "_colnames", "N", "df_r")
    kind = "ci" if p.options == {"ci": True} else "se" if p.options == {"se": True} else None
    if e.get("cmd") != "xlincom" or any(k not in e for k in needed) or len(e["_colnames"]) != 1:
        raise Unsupported(f"esttab, {kind or 'ci'} without model names requires one posted xlincom contrast")
    if kind is None:
        raise Unsupported("esttab, ci with other options")
    df = e["df_r"]
    b, variance, n = float(e["_b"][0]), float(e["V"][0, 0]), float(e["N"])
    if not (np.isfinite([b, variance, n, df]).all() and variance > 0 and df > 0 and n == int(n)):
        raise Unsupported(f"esttab, {kind} contrast has an invalid estimate, variance, count or degrees of freedom")
    se = float(np.sqrt(variance))
    critical = float(SS.t.ppf(.975, df))
    lower, upper = b - critical * se, b + critical * se
    pvalue = float(2 * SS.t.sf(abs(b / se), df))
    # Every witnessed value has 0.00193 <= |x| < 0.32; "#.3g" prints three significant digits there and
    # elsewhere would need the rule for exponents, bare points and carries, which no log pins.
    for value in (b, lower, upper) if kind == "ci" else (b, se):
        if not 1e-3 <= abs(value) < .9995:
            raise Unsupported(f"esttab, {kind} value outside the witnessed magnitude range")
    name = e["_colnames"][0]
    if not name.isidentifier() or len(name) > 12:
        raise Unsupported(f"esttab, {kind} coefficient name outside the witnessed label width")
    linesize = it.linesize()
    star = _star(b, se, df, DEFAULT_STARS)
    if kind == "se":
        # The witnessed cells (QQGCLX, 8 displays) have 0.00667 <= |b| <= 0.0919 and 0.0300 <= se <= 0.0495; the
        # same "#.3g" cell as the named-model display, in its 28-wide table (label 12, cell 13, stars 3).
        width = 12 + 16
        rule = "-" * width

        def srow(label, value, stars=""):
            return f"{label:12}{value:>13}{stars:3}"

        lines = ["", rule, srow("", "(1)"), srow("", "."), rule, srow(name, f"{b:#.3g}", star),
                 srow("", f"({se:#.3g})"), rule, srow("N", f"{int(n)}"), rule, SE_NOTE, DEFAULT_LEGEND]
        for line in lines:
            if len(line) >= linesize:
                it.print_wrapped(line)
            else:
                it.print(line)
        it.r = {"coefs": Matrix(np.array([[b, se, pvalue]]), [name], ["b", "se", "p"], None, "active")}
        return
    interval = f"[{lower:#.3g},{upper:#.3g}]"
    width = 12 + CI_MODEL_WIDTH + 3
    if len(interval) > CI_MODEL_WIDTH:
        raise Unsupported("esttab, ci interval wider than the model column")

    def row(label, value, stars=""):
        return f"{label:12}{value:>{CI_MODEL_WIDTH}}{stars:3}"

    rule = "-" * width
    lines = ["", rule, row("", "(1)"), row("", "."), rule, row(name, f"{b:#.3g}", star), row("", interval),
             rule, row("N", f"{int(n)}"), rule, CI_NOTE, DEFAULT_LEGEND]
    for line in lines:
        if len(line) >= linesize:
            it.print_wrapped(line)
        else:
            it.print(line)
    it.r = {"coefs": Matrix(np.array([[b, lower, upper, pvalue]]), [name], ["b", "ci_l", "ci_u", "p"], None, "active")}


def _write_screen(it, p):
    names = p.varlist.split()
    if not names and p.options in ({"ci": True}, {"se": True}):
        return _write_active_ci(it, p)
    if not names or p.options != {"se": True}:
        raise Unsupported("esttab without using requires explicit posted model names and bare se")
    linesize = it.linesize()
    if linesize < 4:
        raise Unsupported("esttab screen linesize below four characters")
    ests = _models(it, names, target="screen")
    rows = _rows(ests)
    if len(rows) != 1 or any(e["_fullnames"] != rows for e in ests) or not rows[0].isidentifier():
        raise Unsupported("esttab on screen requires one shared, unqualified coefficient")
    # Witnessed cells (3823737:85-88, 891-894, 1684-1687) all have 0.00637 <= |x| <= 0.332.
    # "#.3g" leaves a bare point at 100 ("123.") and switches to an exponent at 1000 and
    # below 1e-4, so magnitudes outside [1e-4, 1) refuse instead of printing a guess.
    for e in ests:
        for value in (e["_b"][0], np.sqrt(e["V"][0, 0])):
            if not 1e-4 <= abs(value) < 1:
                raise Unsupported("esttab screen value outside the witnessed magnitude range")
    bs, ses = _coefficient_rows(ests, {}, DEFAULT_STARS, b_format="#.3g", se_format="#.3g")
    n, = _stats_rows(ests, _table_stats(p.options))
    headings = [""] + [f"({i})" for i in range(1, len(names) + 1)]
    bs[0] = abbrev(bs[0], 12)

    def align(cells, *, starred=False):
        return _screen_row(cells, 12, command_name="esttab", starred=starred)

    rule = "-" * (12 + 16 * len(names))
    lines = ["", rule, align(headings), " " * len(rule), rule,
             align(bs, starred=True), align(ses), rule, align(n), rule, SE_NOTE, DEFAULT_LEGEND]
    for line in lines:
        if len(line) >= linesize:
            it.print_wrapped(line)
        else:
            it.print(line)


def _save_table(it, p, target, data):
    path = path_of(it, p.using)
    if target.lower().endswith(".csv") and not os.path.isdir(os.path.dirname(path) or "."):
        raise Unsupported(f"esttab target directory missing for {target}")
    replace = "replace" in p.options
    existed = os.path.exists(path)
    try:
        write_output(path, data, replace=replace)
    except FileExistsError:
        raise StataError(f"file {target} already exists", 602) from None
    except OSError:
        raise StataError(f"file {target} could not be opened", 603) from None
    # Newest form, e.g. Dataverse log 7240177:410–411, 695–696 and 839–840.
    if replace and not existed:
        it.print(f"(file {target} not found)")
    it.print(f"(output written to {target})")


def _tab_format(option, spec):
    match = MODEL_RTF_FIXED.fullmatch(spec)
    if match and int(match[2]) < int(match[1]):
        return int(match[2]), spec
    if re.fullmatch(r"[0-9]{1,2}", spec) and int(spec) <= 15:
        return int(spec), None
    raise Unsupported(f"esttab tab text {option}({spec}): unsupported numeric format")


def _tab_rows(est, drop_base):
    if not drop_base:
        return list(est["_fullnames"])
    base = {col.name for col in est.get("_cols", ()) if col.base}
    return [row for row in est["_fullnames"] if row not in base and not BASE_LEVEL.search(row)]


def _tab_label(row, labels, interaction):
    if labels is None:
        return interaction.join(row.split("#"))
    if row == "_cons":
        return "Constant"
    parts = []
    for part in row.split("#"):
        factor = FACTOR_LEVEL.fullmatch(part)
        if factor:
            parts.append(labels.level(factor[3], int(factor[1])))
        else:
            name = part.removeprefix("c.")
            parts.append(labels.get(name, name))
    return interaction.join(parts)


def _tab_number(value, display, cell):
    digits, fixed = display
    if not -MAXDOUBLE <= value <= MAXDOUBLE:
        raise Unsupported(f"esttab tab text {cell} has no finite stored value")
    with localcontext() as ctx:
        exact = Decimal(float(value))
        ctx.prec = max(ctx.prec, exact.adjusted() + digits + 2)
        _round_no_tie(exact, Decimal(1).scaleb(-digits), f"esttab tab text {cell}")
    if fixed is None:
        return f"{value:.{digits}f}"
    return _fixed_number(value, fixed, cell, command_name="esttab tab text")


def _tab_pair(est, row, cuts, b_format, se_format):
    b, se = _checked_coef(est, row, "esttab tab text")
    b_text = _tab_number(b if se else 0.0, b_format, f"coefficient {row}")
    if se == 0:
        return b_text, "(.)"
    star = _star(b, se, est["df_r"], cuts)
    if star != _star(b, se, None, cuts):
        raise Unsupported(f"esttab tab text star for {row} differs between t and normal probabilities")
    se_text = _tab_number(se, se_format, f"standard error for {row}")
    return b_text + star, f"({se_text})"


def _write_tab(it, p, target):
    options = p.options
    for name, value in options.items():
        if (name in TAB_FLAGS and value is True) or (name in TAB_ARGS and isinstance(value, str)):
            continue
        raise Unsupported(f"esttab tab text option {name}")
    for name, supported in (("eqlabels", "none"), ("scalars", "N")):
        if name in options and options[name].strip() != supported:
            raise Unsupported(f"esttab tab text {name}() requires {supported}")
    b_format = _tab_format("b", options.get("b", "3").strip())
    se_format = _tab_format("se", options.get("se", "3").strip())
    cuts, legend = _stars_option(options.get("star"), command_name="esttab tab text", compare="p<")
    interaction = unquote(options["interaction"]) if "interaction" in options else " # "

    names = p.varlist.split()
    if not names:
        raise Unsupported("esttab tab text requires named stored regress models")
    ests = _models(it, names, target="tab")
    rows = _tab_rows(ests[0], "nobaselevels" in options)
    if any(_tab_rows(est, "nobaselevels" in options) != rows for est in ests[1:]):
        raise Unsupported("esttab tab text requires identical coefficient lists across models")
    labels = _labels(it, ests) if "label" in options else None

    lines = []
    if "title" in options:
        lines.extend([[unquote(options["title"])], []])
    if "nonumbers" not in options:
        lines.append(["", *(f"({i})" for i in range(1, len(ests) + 1))])
    if "nomtitles" not in options:
        depvars = [est["depvar"] for est in ests]
        lines.append(["", *(labels.get(name, name) if labels is not None else name for name in depvars)])
    lines.append([])
    for i, row in enumerate(rows):
        bs, ses = zip(*(_tab_pair(est, row, cuts, b_format, se_format) for est in ests))
        lines.extend([[_tab_label(row, labels, interaction), *bs], ["", *ses]])
        if i < len(rows) - 1:
            lines.append([])
    lines.append([])
    lines.extend(_stats_rows(ests, [("N", "Observations", 0)], command_name="esttab tab text"))
    if "r2" in options:
        lines.append(["R-squared", *(_tab_number(est.get("r2", np.nan), (3, None), "R-squared") for est in ests)])
    lines.extend([[], [SE_NOTE], [legend]])
    if any(any(char in cell for char in "\t\r\n") for line in lines for cell in line):
        raise Unsupported("esttab tab text cells cannot contain tabs or line breaks")
    data = "".join("\t".join(line) + "\n" for line in lines).encode("utf-8", "surrogateescape")
    path = path_of(it, p.using)
    if not os.path.isdir(os.path.dirname(path) or "."):
        raise Unsupported(f"esttab target directory missing for {target}")
    _save_table(it, p, target, data)


def _rtf_cells(it, options):
    for key, value in options.items():
        if not (key in RTF_FLAGS and value is True
                or key == "t" and isinstance(value, str) and value.strip() == "3"
                or key == "cells" and isinstance(value, str)):
            raise Unsupported(f"esttab RTF option {key}")
    sub = it.e.get("_subcommand") if it.e.get("cmd") == "estpost" else None
    if sub not in ("summarize", "tabulate"):
        raise Unsupported("esttab RTF requires results from estpost summarize or tabulate")
    if "cells" not in options and sub == "summarize":
        raise Unsupported("esttab RTF after estpost summarize requires cells()")
    specs = unquote(options.get("cells", "b")).split()
    if not specs:
        raise Unsupported("esttab RTF requires at least one cell statistic")
    cells = []
    for spec in specs:
        match = RTF_CELL.fullmatch(spec)
        if not match:
            raise Unsupported(f"esttab RTF cell statistic {spec}")
        key, digits = match[1], int(match[2] or 3)
        matrix = result_matrix(it, "e", key)
        if digits > 15 or key.startswith("_") or matrix is None:
            raise Unsupported(f"esttab RTF cell statistic {spec}")
        cells.append((key, f"%9.{digits}f", matrix.a[0]))
    return sub, cells


def _write_rtf(it, p, target):
    est = it.e
    sub, cells = _rtf_cells(it, p.options)
    names = est["_colnames"]
    headers = [key for key, _, _ in cells]
    lines = []
    if "nonumber" not in p.options:
        lines.append(["", "(1)", *[""] * (len(cells) - 1)])
    if "nomtitle" not in p.options:
        lines.append(["", sub, *[""] * (len(cells) - 1)])
    lines.append(["", *headers])
    labels = est["_labels"] if "label" in p.options else names
    for index, label in enumerate(labels):
        values = [fmt_num(data[index], fmt).strip() for _, fmt, data in cells]
        lines.append([label, *values])

    _save_table(it, p, target, render_table(lines))


def _check_model_rtf_options(options):
    values = {"b": "2", "scalars": "ll", "collabels": "none"}
    formats = {}
    for name, value in options.items():
        if (name in MODEL_RTF_FLAGS and value is True
                or name in MODEL_RTF_ARGS and isinstance(value, str) and value.strip()
                or name == "se" and value is True
                or name == "t" and isinstance(value, str) and value.strip()
                or name in values and isinstance(value, str) and value.strip() == values[name]
                or name == "star"):
            continue
        if name == "se" and isinstance(value, str) and value.strip() in ("a", "a3"):
            continue
        if name in {"b", "se", "r2"} and isinstance(value, str):
            spec = value.strip()
            match = MODEL_RTF_FIXED.fullmatch(spec)
            if match and int(match[2]) < int(match[1]):
                formats[name] = spec
                continue
            raise Unsupported(f"esttab RTF option {name}({spec}): unsupported numeric format")
        raise Unsupported(f"esttab RTF option {name}")
    if "mtitle" in options and "mtitles" in options:
        raise Unsupported("esttab RTF with both mtitle() and mtitles()")
    if "se" not in options:
        raise Unsupported("esttab RTF requires se, se(a), or se(%w.df)")
    return formats


def _fixed_number(value, spec, cell, *, command_name="esttab RTF"):
    if not -MAXDOUBLE <= value <= MAXDOUBLE:
        raise Unsupported(f"{command_name} {cell} has no finite stored value")
    text = fmt_num(value, spec).strip()
    if len(text) > fmt_width(spec):
        raise Unsupported(f"{command_name} {cell} does not fit {spec}")
    return text


def _stars_option(option, *, command_name="esttab RTF", compare="p < "):
    if option is None:
        return DEFAULT_STARS, DEFAULT_LEGEND.replace("p<", compare)
    fields = option.split() if isinstance(option, str) else []
    if not fields or len(fields) % 2:
        raise Unsupported(f"{command_name} star() requires symbol and threshold pairs")
    cuts, notes = [], []
    previous = 1.0
    for symbol, level in zip(fields[::2], fields[1::2]):
        try:
            cut = float(level)
        except ValueError:
            raise Unsupported(f"{command_name} star() invalid threshold {level}") from None
        if not 0 < cut <= 1 or (cuts and cut >= previous):
            raise Unsupported(f"{command_name} star() threshold {level} is outside (0,1] or out of order")
        cuts.append((cut, symbol))
        notes.append(f"{symbol} {compare}{level}")
        previous = cut
    return list(reversed(cuts)), ", ".join(notes)


# The published a3 rule (esttab help, "Numerical formats", item 3): below 1 in absolute value, three
# significant decimals; above 1, at least one decimal place and at least four digits; integers with
# none. Its examples are 0.00123456 and 1234.56. It also says very large or very small numbers switch to
# exponential format without giving the cutoffs, and it does not say what happens when rounding carries
# into the next power of ten (0.99996, 9.99996) or lands on an exact tie. Those cases refuse.
A3_LOW, A3_HIGH = Decimal("0.001"), Decimal("10000")


def _round_no_tie(value, quantum, cell):
    rounded = value.quantize(quantum, rounding=ROUND_HALF_UP)
    if rounded != value.quantize(quantum, rounding=ROUND_HALF_DOWN):
        raise Unsupported(f"{cell}: exact rounding tie")
    return rounded


def _a3(value, row):
    exact = Decimal(value)
    size = abs(exact)
    if exact == exact.to_integral_value() and size < A3_HIGH:
        return f"{exact:f}"
    if not A3_LOW <= size < A3_HIGH:
        raise Unsupported(f"esttab RTF a3 for {row}: outside the range where the rule is written down")
    magnitude = size.adjusted()  # floor(log10(size))
    places = 2 - magnitude if size < 1 else max(1, 3 - magnitude)
    quantum = Decimal(1).scaleb(-places)
    rounded = _round_no_tie(size, quantum, f"esttab RTF a3 for {row}")
    if rounded.adjusted() != magnitude:
        raise Unsupported(f"esttab RTF a3 for {row}: rounding carries to the next power of ten")
    return ("-" if exact < 0 else "") + f"{rounded:f}"


def _model_rtf_rows(ests, options):
    available = _rows(ests)
    keep = options.get("keep", "").split()
    order = options.get("order", "").split()
    for option, names in (("keep", keep), ("order", order)):
        for name in names:
            if name not in available:
                raise Unsupported(f"esttab RTF {option}() coefficient {name} absent from every model")
        if len(names) != len(set(names)):
            raise Unsupported(f"esttab RTF {option}() with duplicate coefficient names")
    return [name for name in dict.fromkeys(order + available) if not keep or name in keep]


def _model_rtf_pair(est, row, cuts, *, b_format, se_format):
    # Same reading as the CSV/TeX rows: a name the model never had is an empty cell; a base level or an
    # omitted column (in _fullnames, zero in V) is 0 with (.), never a standard error of 0.00.
    if row not in est["_fullnames"]:
        return "", ""
    b, se = _coef(est, row)
    if not (-MAXDOUBLE <= b <= MAXDOUBLE and 0 <= se <= MAXDOUBLE):
        raise Unsupported(f"esttab RTF coefficient {row} has an invalid estimate or variance")
    if se == 0 and b != 0:
        raise Unsupported(f"esttab RTF coefficient {row} with zero standard error")
    b_text = _rtf_number(b, b_format, f"coefficient {row}")
    if se == 0:
        return b_text, "(.)"
    star = _star(b, se, est.get("df_r"), cuts)
    se_text = _rtf_number(se, se_format, f"standard error for {row}")
    return b_text + star, f"({se_text})"


def _rtf_number(value, display, cell):
    if display == "a3":
        return _a3(value, cell)
    if display == "2":
        return f"{value:.2f}"
    return _fixed_number(value, display, cell)


def _write_model_rtf(it, p, target):
    options = p.options
    formats = _check_model_rtf_options(options)
    cuts, legend = _stars_option(options.get("star"))
    names = p.varlist.split() or eststo_names(it)
    if not names:
        raise Unsupported("esttab RTF requires stored eststo models or explicit model names")
    ests = _models(it, names, target="rtf")
    b_format = formats.get("b", "2" if "b" in options else "a3")
    se_format = formats.get("se", "a3" if options["se"] is not True else b_format)
    ll_values = []
    if "scalars" in options:
        for name, est in zip(names, ests):
            if "ll" in est.get("_unpinned", {}):
                reason = est["_unpinned"]["ll"]
                raise Unsupported(f"esttab RTF model {name}: e(ll) is not pinned ({reason})")
            ll = est.get("ll", np.nan)
            if not -MAXDOUBLE <= ll <= MAXDOUBLE:
                raise Unsupported("esttab RTF scalars(ll) requires a finite stored e(ll) in every model")
            ll_values.append(ll)
    titles_arg = options.get("mtitles", options.get("mtitle"))
    if titles_arg is None:
        titles = [e.get("depvar", "") for e in ests]
        if "label" in options:
            titles = [_labels(it, [est]).get(name, name) for est, name in zip(ests, titles)]
    else:
        titles = _titles(titles_arg, option="esttab RTF mtitles()")
        if len(titles) != len(ests):
            raise Unsupported("esttab RTF mtitles() requires one title per model")
    labels = _labels(it, ests) if "label" in options else {}
    overrides = _variable_labels(options["varlabels"], command_name="esttab RTF") if "varlabels" in options else {}
    if "label" in options:
        overrides.setdefault("_cons", "Constant")
    lines = [["", *(f"({i})" for i in range(1, len(ests) + 1))], ["", *titles]]
    gap = [""] * (len(ests) + 1)
    rows = _model_rtf_rows(ests, options)
    for i, row in enumerate(rows):
        label = overrides[row] if row in overrides else _row_label(row, labels)
        pairs = [_model_rtf_pair(e, row, cuts, b_format=b_format, se_format=se_format) for e in ests]
        if "onecell" in options:
            lines.append([label, *pairs])
        else:
            bs, ses = zip(*pairs)
            lines.extend([[label, *bs], ["", *ses]])
        if "nogap" not in options and i < len(rows) - 1:
            lines.append(gap)
    stats_from = len(lines)
    stats = [("N", "Observations" if "obs" in options else "N", 0)]
    if "r2" in options:
        stats.append(("r2", "R2", formats.get("r2", 3)))
    lines.extend(_stats_rows(ests, stats, command_name="esttab RTF", blank_r2_for_pseudo=True))
    if ll_values:
        lines.append(["ll", *(_rtf_number(ll, b_format, "e(ll)") for ll in ll_values)])
    title = unquote(options["title"]) if "title" in options else None
    _save_table(it, p, target, render_table(
        lines, title=title, compact="compress" in options, notes=(SE_NOTE, legend), heading_rows=2,
        stats_from=stats_from,
    ))
