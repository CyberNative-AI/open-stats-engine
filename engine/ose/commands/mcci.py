"""Immediate 2×2 matched case-control table at the default 95% level."""

from math import erfc, exp, sqrt
import re
from statistics import NormalDist

from scipy.special import betaincinv
from scipy.stats import binom

from ..errors import Unsupported
from ..fmt import gnum
from ..interp import command

Z_95 = NormalDist().inv_cdf(0.975)
COUNT = re.compile(r"[0-9]{1,10}")
TABLE_RULE = "-----------------+------------------------+-----------"


def _mcnemar(b, c):
    discordant, imbalance = b + c, abs(b - c)
    chi = imbalance**2 / discordant
    asymptotic = erfc(sqrt(chi / 2))
    corrected = erfc(max(0, imbalance - 1) / sqrt(2 * discordant))
    if f"{asymptotic:.4f}" != f"{corrected:.4f}":
        raise Unsupported("mcci asymptotic p-value rules disagree at display precision")

    smaller = min(b, c)
    doubled_tail = 2 * binom.cdf(smaller, discordant, 0.5)
    exact = min(1.0, doubled_tail)
    mid_p = doubled_tail - binom.pmf(smaller, discordant, 0.5)
    if f"{exact:.4f}" != f"{min(1.0, mid_p):.4f}":
        raise Unsupported("mcci exact p-value rules disagree at display precision")
    return chi, asymptotic, exact


def _effect_rows(a, b, c, d, total):
    cases, controls = a + b, a + c
    difference = (b - c) / total
    difference_se = sqrt(((a + d) * (b + c) + 4 * b * c) / total**3)
    difference_radius = Z_95 * difference_se + 1 / total
    ratio = cases / controls
    ratio_log_radius = Z_95 * sqrt((b + c) / (cases * controls))

    control_unexposed = b + d
    case_unexposed = c + d
    relative = (b - c) / control_unexposed
    relative_radius = Z_95 * sqrt((b + c) * case_unexposed / control_unexposed**3)

    lower_probability = betaincinv(b, c + 1, 0.025)
    upper_probability = betaincinv(b + 1, c, 0.975)
    return (
        ("difference", difference, difference - difference_radius, difference + difference_radius),
        ("ratio", ratio, ratio * exp(-ratio_log_radius), ratio * exp(ratio_log_radius)),
        ("rel. diff.", relative, relative - relative_radius, relative + relative_radius),
        ("odds ratio", b / c, lower_probability / (1 - lower_probability),
         upper_probability / (1 - upper_probability)),
    )


def _table_row(label, left, right):
    return f"{label:>16} |{left:>10}{right:>12}  |{left + right:>11}"


@command("mcci")
def cmd_mcci(it, rest):
    tokens = rest.split()
    if len(tokens) != 4 or not all(COUNT.fullmatch(token) for token in tokens):
        raise Unsupported("mcci requires four nonnegative integer counts and no options")
    if it.settings.get("level", "95") != "95" or it.by is not None or it.by_rows is not None:
        raise Unsupported("mcci requires the default 95% level and no by prefix")
    a, b, c, d = map(int, tokens)
    total = a + b + c + d
    if not b or not c:
        raise Unsupported("mcci requires two positive discordant counts")
    if total >= 10**10 or it.linesize() < 63:
        raise Unsupported("mcci counts or linesize outside the table width")

    chi, asymptotic, exact = _mcnemar(b, c)
    chi_text = f"{chi:.2f}"
    if len(chi_text) > 9:
        raise Unsupported("mcci chi-square outside the table width")
    rows = _effect_rows(a, b, c, d, total)

    it.r = {"_unavailable": "mcci stored results"}
    it.print("")
    it.print("                 |        Controls        |")
    it.print("Cases            |   Exposed   Unexposed  |      Total")
    it.print(TABLE_RULE)
    it.print(_table_row("Exposed", a, b))
    it.print(_table_row("Unexposed", c, d))
    it.print(TABLE_RULE)
    it.print(_table_row("Total", a + c, b + d))
    it.print("")
    it.print(f"McNemar's chi2(1) ={chi_text:>10}    Prob > chi2 ={asymptotic:7.4f}")
    it.print(f"Exact McNemar significance probability       ={exact:7.4f}")
    it.print("")
    it.print("Proportion with factor")
    it.print(f"        Cases{gnum((a + b) / total):>15}")
    it.print(f"        Controls{gnum((a + c) / total):>12}     [95% conf. interval]")
    it.print("                   ---------     --------------------")
    for label, estimate, lower, upper in rows:
        suffix = ""
        if label == "odds ratio":
            it.print("")
            suffix = "   (exact)"
        it.print(f"        {label:<11}{gnum(estimate):>9}{gnum(lower):>14}{gnum(upper):>11}{suffix}")
    it.print("")
