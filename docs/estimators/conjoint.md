# conjoint (est(amce), est(mm))

**Status (2026-11-26):** implemented in `engine/ose/commands/conjoint.py`; tests in `tests/unit/test_conjoint.py`.
`conjoint` is a user-written package, not part of Stata. Its source and help file were not read: the open log and
its data are the whole specification. Only the forms that log shows are built; everything else refuses.

## Syntax built

```
conjoint Y A1 ... Ak [if], est(amce|mm) id(v) [constraint(Ai#Aj)] [subgroup(v)] [base(# ...)]
```

| Form | Built |
|---|---|
| `est(amce)` with `constraint(Ai#Aj)`, two attributes, `Ai` before `Aj` in the list | yes |
| `est(mm)`, no constraint, no `base()` | yes |
| `subgroup(v)` with either estimand | yes; one block per value of `v`, ascending |
| `base(# ...)` with `est(amce)` | yes, one number per attribute in list order; see below |
| `if` | yes |

## Algorithm

One block is the whole estimation sample, or the rows of one subgroup value. Every standard error is clustered on `id()`
with the factor G/(G-1) * (N-1)/(N-k) (G respondents, N rows, k columns of the design); t, p and the interval use
t with G-1 degrees of freedom at level 95.

**est(mm).** For each attribute, least squares of Y on that attribute's level dummies with no constant. The estimate of
a level is its mean of Y; t = (estimate - 0.5)/SE, and the block prints `H0 = 0.5`. The engine takes the level mean as
sum/count, so a value that is exactly a tie at four decimals is exact (see Rounding).

**est(amce) with constraint(A#B).** One least-squares fit of Y on a constant, the level dummies of every unconstrained
attribute (base level left out) and dummies for the A x B cells **that occur in the block's data** (the first cell left
out). The cells come from the data, never from the constraint text.

- An unconstrained attribute's AMCE is its coefficient.
- A level l of A (not its base b) is the mean, over the levels m of B for which both cell (l, m) and cell (b, m) occur,
  of fitted-cell-mean(l, m) - fitted-cell-mean(b, m). **Uniform weights over the feasible levels**, not the empirical
  shares. A level that occurs with only one level of B uses that one cell. B is handled the same way with the roles
  swapped.
- When a level has no feasible cell shared with the base (a structural zero that leaves the contrast without any
  cell), the command refuses at its line and prints nothing.

The weighting is settled only at the printed precision: uniform weights match the log at all 4 printed decimals on the
blocks below; empirical shares differ by one unit in the fourth decimal on one cell. The doc claims no more than that.

**Sample.** The `if` condition, then every block uses the rows where the subgroup variable equals the block's value.
Rows with a missing subgroup value belong to no block: witnessed by the block sizes, which add up to the sample size
minus the rows with a missing subgroup value (a few dozen rows in the open log's data), for two different subgroup variables.
A missing outcome, attribute or id in the sample refuses: the data has none, so no log shows the drop rule.

**base().** Read as a level code, one per attribute in list order, and only when every attribute's levels are coded
1..k (a position and a code are then the same number; which one the package means is not witnessed). A base
other than 1 on one of the two constrained attributes refuses (no log shows it). Witnessed: a `base()` that moves the base of one
unconstrained attribute to level 2, on all three blocks of a subgroup call. The base level's row prints `0.0000` with `.` in the other five columns.

**Rounding.** Printed numbers are the exact value of the double rounded half up at four decimals. One open-log cell is
a near-tie: 1311/2400 = 0.54625 prints `0.5463`, and the least-squares solution lands a hair under it, so the level mean
is computed as sum/count. A tie that is exactly representable in binary (for example 1/32) has no conjoint witness;
half up follows the commands that do have one.

## Printed layout

The title lines keep their trailing space. No subgroup:

```

Estimated average marginal component effects (AMCEs) 
Number of observations = N
Number of respondents = G

<table>
Note: constraints between A#B
```

(`Estimated marginal means (MMs) ` and a `H0 = 0.5` line before the blank line for `est(mm)`; no `Note:`.) With a
subgroup, each block starts with a 90-wide rule (one `{hline}` at `set linesize 90`), then a blank line, the title, a
`var = label` line, the counts, and ends with its table, the `Note:` when there is a constraint, and a blank line. The
command refuses at any other line size.

The table is 86 wide: a rule, the header `Variable / Levels | Est. SE t P>|t| LCI UCI`, then per attribute a separator
rule, a head line (the attribute's variable label, left-aligned in 26) and one line per level (the value label,
right-aligned in 25). A variable label wider than 26, a value label wider than 25, a missing variable or value label,
and a block that lacks a level of some attribute refuse.

The subgroup label is the value label with every character outside letters, digits and `_` turned into `_`
(a label `north-east` prints as `region = north_east` and is read as `e(results_north_east)`: witnessed for a hyphen).
A label that starts with a digit, or two labels that collide after the rule, refuse.

## Stored results

- The result named `results` (no subgroup) or `results_<label>` per subgroup value, read through `e()` (a subgroup call stores no plain `results`):
  a matrix with one row per level, attribute by attribute, and six columns `Est SE t P LCI UCI`. A baseline row holds 0 in
  column 1 and missing in columns 2 to 6.
- **Row names** come from the value labels the way the do-file's `coeflabels()` spells them: every character outside
  letters, digits and `_` becomes `_`, and a leading digit gets a leading `_` (`Plan b 1` is `Plan_b_1`,
  `10 units` is `_10_units`). **Equation names** are the attribute variable names. The row names are witnessed only by
  that `coeflabels()` list; **the equation names are inferred, not witnessed.** Column names are not recorded.
- `matrix NAME = e(results...)` copies silently, with names, equations and missing cells; a copy shares no storage with the
  result. A matrix with row equation names refuses `rownames`, transpose and a join.
- `e(graph_code)`: the only read an open log shows is `display _asis "`e(graph_code)'"` after
  a `conjoint` call with `est(mm)`, `id()` and `subgroup()` (and an `if` condition): it expands to nothing. Which of the
  estimand, the subgroup or the variable makes it empty is not witnessed, so it reads empty after an `est(mm)` call
  **with** `subgroup()` and refuses after any other call.
- Every other `e()` read refuses (`e(N)`, `e(cmd)`, `e(b)`, `e(V)`, `e(sample)`, `_b[...]`), and `eststo` / `esttab` refuse.
- `display _asis "string"` prints the string (the do-file's `display _asis` after the call prints one blank line).
  `_asis` before anything but a quoted string refuses.

## What refuses at its line

A second constraint pair (also `constraint()` given twice, or `A#B#C`); a pair not in list order; `est(amce)` without
`constraint()`; `est(mm)` with `constraint()` or `base()`; any `est()` value but `amce` and `mm`; any other option
(including an abbreviation of one); a weight, `in` or `=exp`; a missing `est()` or `id()`; a subgroup variable that is in
the model or is a string; `base()` with the wrong count, a value that is not a level, or levels not coded 1..k; an outcome
that is not 0/1; a string or non-integer attribute; a repeated variable; a line size other than 90 or a level other than 95.

## Evidence

Census, counted 2026-11-26 over 3,332 cached logs, echoes only and no output read: `conjoint` appears in **2 logs, 22
echoes** (15 + 7). 12 echoes use `est(amce)` with `constraint()`, 10 `est(mm)`, 17 `subgroup()`, 2 `base()`. The 15-echo log is the
open-list package this page is built from. The other 7 echoes all use a **three-attribute** `constraint(a#b#c)`, which
refuses here, so the build unblocks one package.

Open list, one package, 15 echoes = 35 blocks, 3,120 estimate cells (15 `est(amce)` blocks with a constraint, 20
`est(mm)` blocks):

- **Witness** (numpy and scipy, from the data and each echoed command only, no engine code): 35 of 35 blocks agree on N
  and G, and 3,119 of 3,120 cells agree at four decimals. The one cell is the 0.54625 near-tie above, which prints right once
  the level mean is sum/count.
- **Engine, line by line:** all 15 calls, run through the engine from a scratch do-file of the setup lines and the 15 `conjoint`
  lines, give output identical to the authors' log (blank lines after silent commands and the echo wrap aside).
  The case's own replay passes l.21 to l.43 and stops at the first `coefplot` (l.47).
- **Statsmodels:** `tests/unit/test_conjoint.py` compares an invented 3 x 3 design with one structural-zero cell (and a second
  attribute pair variant that has one shared cell, and one with none) against full-precision statsmodels numbers
  (OLS, `cov_type="cluster"`, `t_test` of each contrast vector) and a numpy reference with the contrast vectors written out.

Not witnessed, and so not built: `est(amce)` without `constraint()`, `est(mm)` with `constraint()`, `base()` on a
constrained attribute, `base()` with `est(mm)`, the drop rule for missing outcome, attribute or id, a subgroup block that lacks
a level, a three-attribute constraint, a line size other than 90.
