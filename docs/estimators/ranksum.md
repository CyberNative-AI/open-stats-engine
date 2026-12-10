# `ranksum`: two-sample Wilcoxon rank-sum (Mann–Whitney) test

**Form.** `ranksum v [if] [in], by(g)` with `v` numeric, `g` numeric with the values 0 and 1 and no value
labels, no options. Prints the title, a three-row table (group 0, group 1, Combined) of observations, rank sum
and expected rank sum, the unadjusted variance, the adjustment for ties, the adjusted variance, the `H0:` line,
`z` and `Prob > |z|`, and the two-line note that the exact p-value is not computed above 200. The data in memory
are not changed. Saved in `r()`: `N_1`, `N_2`, `z`, `Var_a`, `group1`, `sum_obs`, `sum_exp` (the list in the
Stata manual's stored-results section; no log reads them, so they are not witnessed).

**Algorithm.** Rows with `v` or `g` missing are dropped, then `if`/`in`. Pool the sample of N = n₁ + n₂ values
and give each its midrank (tied values share the mean of the ranks they occupy). Group 1 is the group with the
lower value of `g`.

| Quantity | Formula |
|---|---|
| rank sum R₁, R₂ | sum of the midranks of the group |
| expected rank sum | n_g (N + 1) / 2 |
| unadjusted variance | n₁ n₂ (N + 1) / 12 |
| adjustment for ties | − n₁ n₂ Σ(t³ − t) / (12 N (N − 1)), t over the groups of tied values |
| adjusted variance | unadjusted + adjustment |
| z | (R₁ − E₁) / √(adjusted variance) |
| Prob > \|z\| | 2 (1 − Φ(\|z\|)), the normal distribution, no continuity correction |

Sources: Lehmann, *Nonparametrics: Statistical Methods Based on Ranks*, ch. 1 (the rank-sum statistic and its
tie-corrected null variance); Hollander and Wolfe, *Nonparametric Statistical Methods*, ch. 4. Midranks come from
`scipy.stats.rankdata(method="average")`, the normal tail from `scipy.stats.norm.sf`.

## Number format (the rule written down)

Every number in the three variance lines and the rank-sum table uses Stata's automatic `%10.0g`: an integer
prints whole if it fits, otherwise as many decimals as leave nine characters of digits and the point in all
(so a six-digit value keeps two decimals, a five-digit value three, an eight-digit value none), trailing zeros
dropped. Examples with invented values: `361524.5`, `301122`, `21093400`, `-41277.319`, `-212844.91`,
`20104773`. The engine's `gnum(x, 10)` is that rule. `z` prints in `%6.3f` and the probability in `%6.4f`. The
labels `Unadjusted variance`, `Adjustment for ties` and `Adjusted variance` are padded to 19 and the numbers
right-aligned to column 31; the rule under the ties line is ten dashes ending at column 31. The table has a
12-wide right-aligned stub, a ` |`, then `Obs` in nine columns and the two sums in twelve.

## Names

The stub is the by-variable's name cut to 12 characters and the `H0:` line cuts both variable names to 8, in
the same form as `summarize`: first characters, `~`, then the shortest tail (at least one character) that no
other dataset column shares together with that head. A name that fits is printed whole.

## Refused (Unsupported, before anything prints)

`exact`, `porder`, weights, the `by:` prefix, no `by()`, several variables, string variables, a `by()` variable
with value labels or with values other than 0 and 1 or with other than two groups, a `by()` name of 12
characters or fewer (the stub width for a short name is not in any log), and a sample of 200 or fewer after
dropping (Stata then computes the exact p-value and prints other text). An option outside `by exact porder`
is the Stata error `option … not allowed` (198).

## Checks

- `tests/unit/test_ranksum.py`: exact `Fraction` midranks and tie sums written in the test, and
  `scipy.stats.mannwhitneyu(method="asymptotic", use_continuity=False)` for z and p, on four invented samples
  (heavy ties, few ties, unequal groups); the layout; the number-format rule; every refusal; the abbreviation.
- `tests/unit/logderived/test_ranksum_logs.py` (private): all 16 blocks of the open Appendix log replayed
  one by one, identical; the printed numbers equal exact `Fraction` arithmetic from the dataset.
- Harness: `dv-EX9SDT-Appendix` reaches and matches the first block; the other fifteen lie behind a two-way
  `tab` whose column-variable label wraps.

## What the checks cannot catch

The exact arithmetic and the engine share the textbook formulas, so a wrong formula would pass both; only
the logged blocks (sixteen, each of about nine hundred observations) pin the tie adjustment and the variance against Stata.
They contain no sample under 201 and no labelled group, so those layouts are refused rather than guessed.
