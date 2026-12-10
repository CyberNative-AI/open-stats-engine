"""One posted subtraction, or one difference of two subtractions, of numbered predictive margins."""

import re

import numpy as np
from scipy.stats import t

from ..errors import Unsupported
from ..interp import command
from ..table import NAMEW, NUMW, coef_line

MARGIN = r"([1-9][0-9]*\._at)"
SUBTRACTION = re.compile(rf"{MARGIN}\s*-\s*{MARGIN}\s*,\s*(?i:post)")
# ((A-B)-(C-D)): the witnessed form, QQGCLX Main_analysis.do line 264.
DIFFERENCE = re.compile(
    rf"\(\(\s*{MARGIN}\s*-\s*{MARGIN}\s*\)\s*-\s*\(\s*{MARGIN}\s*-\s*{MARGIN}\s*\)\)\s*,\s*(?i:post)")


@command("xlincom")
def cmd_xlincom(it, rest):
    match = SUBTRACTION.fullmatch(rest)
    if match is not None:
        lhs, rhs = match.groups()
        terms, label = [(lhs, 1.0), (rhs, -1.0)], f"{lhs}-{rhs}"
    else:
        match = DIFFERENCE.fullmatch(rest)
        if match is None:
            raise Unsupported("xlincom requires one unnamed subtraction, or a difference of two subtractions, "
                              "of numbered margins and bare post")
        a, b, c, d = match.groups()
        # (a-b)-(c-d) = a - b - c + d. The label prints without the outer parentheses.
        terms = [(a, 1.0), (b, -1.0), (c, -1.0), (d, 1.0)]
        label = f"({a}-{b})-({c}-{d})"
    source = it.e
    if source.get("cmd") != "margins" or "df_r" not in source or "N" not in source:
        raise Unsupported("xlincom requires posted linear predictive margins")
    names = source["_colnames"]
    used = [name for name, _ in terms]
    if len(set(used)) != len(used) or any(name not in names for name in used):
        raise Unsupported("xlincom requires distinct posted margin names")
    weights = np.zeros(len(names))
    for name, weight in terms:
        weights[names.index(name)] = weight
    estimate = float(weights @ source["_b"])
    variance = float(weights @ source["V"] @ weights)
    df = source["df_r"]
    if not np.isfinite([estimate, variance, df]).all() or variance <= 0 or df <= 0:
        raise Unsupported("xlincom has invalid contrast variance, estimate or degrees of freedom")
    se = np.sqrt(variance)
    statistic = estimate / se
    p = 2 * t.sf(abs(statistic), df)
    critical = t.ppf(.975, df)
    row = (estimate, se, statistic, p, estimate - critical * se, estimate + critical * se)
    if not np.isfinite(row).all():
        raise Unsupported("xlincom has nonfinite contrast statistics")

    name = "lc_1"
    rule = "-" * (NAMEW + NUMW)
    it.print("")
    it.print(f"{name:>{NAMEW}}:  {label} = 0")
    it.print("")
    it.print(rule)
    it.print(" " * (NAMEW + 1) + "| Coefficient  Std. err.      t    P>|t|     [95% conf. interval]")
    it.print("-" * (NAMEW + 1) + "+" + "-" * (NUMW - 2))
    it.print(coef_line(name, False, *row))
    it.print(rule)
    it.r = {"level": 95.0, "table": np.array([*row, df, critical, 0.0]).reshape(-1, 1)}
    it.e = {
        "cmd": "xlincom", "N": source["N"], "df_r": df, "properties": "b V",
        "depvar": source.get("depvar", ""), "predict": "xlincom_p",
        "_b": np.array([estimate]), "V": np.array([[variance]]), "_colnames": [name],
        "_sample": source["_sample"], "_sample_ds": source["_sample_ds"],
        "_sample_epoch": source["_sample_epoch"],
    }
