# collapse

**Status (2026-11-24):** built in `engine/ose/commands/shape.py`. `reshape` was added later in the same file.

## Algorithm

Rows outside `if`/`in` are dropped; with `cw`, rows missing any source variable too. Rows are
stable-sorted by the `by()` variables; each group yields one row. Each statistic uses the group's
non-missing values of its source variable, in data order:

| Statistic | Rule | Empty group |
|---|---|---|
| mean, min, max | arithmetic mean, smallest, largest | missing |
| sum, rawsum | sum (equal without weights) | 0 |
| count | number of non-missing values | 0 |
| sd, semean | sample sd with n−1, plain two-pass in data order (below); sd/√n | missing if n < 2 |
| median, p1–p99, iqr | the summarize percentile rule (`commands/summ.py:pctile`) | missing |
| first, last | first/last row of the group, missing or not | — |
| firstnm, lastnm | first/last non-missing value | missing |
| percent | 100 × group count / count over all used rows | — |

Result order: by-variables, then results in the order written. Labels: `(stat) <source name>`, even when
the source has a variable label (witness: UYWSDC open log l.1838, where `sum, d` after a `collapse (sd)` of a
labelled variable heads the column with the statistic and the source name).
Refused loudly: weights, `sebinomial`/`sepoisson`/`cv`, string sources, `reshape`.

**sd summation order (2026-12-02).** mean = (x₁ + x₂ + … + xₙ)/n, added left to right
in data order; sd = √(Σ(xᵢ − mean)² / (n − 1)), also added left to right. A group of equal values
therefore gives 0 when n·x is exact in a double (integers, float-stored values) and can give a
few 1e-16 for a double whose repeated sum rounds. Witness: UYWSDC open log l.1932–1935, `sum …, d`
after `collapse (sd) … , by()` on a country identifier. The one double-stored constant group (value 0.757,
n = 12) prints sd dust near 2e-16, which this order gives to the printed digits. The 25 constant groups
of one byte, two float and two further variables (one country, all 0) print 0;
this order gives 0 for all of them. Excluded by the same rows: the one-pass formula
(Σx² − (Σx)²/n) gives about 1e-8 on the float groups; a pairwise sum, Welford updating and the
earlier identical-values rule give 0 for 0.757. `egen sd()` and `summarize` keep their own rule (exactly
0 for equal values) until a log witnesses them on a double constant group.

## Storage types: INFERRED, not yet witnessed

count → long; sum/rawsum → double; min, max, first, last, firstnm, lastnm → source type and
format; every other statistic → double if the source is double, else float. No log on the open
set yet `describe`s collapsed data, so this is unconfirmed. Float storage rounds later output, so
a wrong choice would show as WRONG on a later command. **Confirm or correct it from the first
open-set log that describes or lists collapsed data with full precision.**

## Checks

- `tests/unit/test_shape.py`: hand-computed groups, the missing-value rules, refusals.
- Independent implementation: a plain-Python dict/loop reference, written apart from the engine,
  for mean/sum/count on 400 random rows across 9 groups. Agreement within a relative 1e-12. No
  pandas or R in the engine's environment; a statsmodels/R cross-check is NOT RUN.
- Independent exact-arithmetic check of sd and semean (2026-11-25): a standard-library script,
  kept outside this tree, writes the input with its own file writer, reads the saved results with
  its own reader and computes each expected value from exact fractions, correctly rounded. 87 cells
  over 11 groups (ordinary, n = 2, singleton, empty, `.` and `.a` dropped, a 1e9 offset, scales of
  1e±150, a constant group, n = 97), double and float sources, with and without `if`. All 87 agree:
  counts and missing cells exactly, float results to 0 ulp, double results within a relative
  6.9e-15 (largest: 44 ulp, the 1e9-offset group). Before the identical-values rule, the constant
  group gave sd 5.4e-16 instead of 0. `summarize` and `egen sd` still use the plain two-pass
  formula and were not part of this check.
- Authors' logs: `dv-R7RYIV-table6and7` and `dv-R7RYIV-table_appendix5and6` (doi:10.7910/DVN/R7RYIV,
  CC0, IPUMS-derived microdata fetched at test time). Every command from the collapse at do-file
  line 24 through line 169 matches, including the `replace ... (27 real changes made)` counts that
  depend on the collapsed rows (one row per region × birth year). Both stopped at `append`, which was not yet built.
