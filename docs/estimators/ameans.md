# ameans, and `mean v, over(g)`

**Status (2026-11-25):** implemented in `engine/ose/commands/means.py`; the by-group
loop is in `commands/byprefix.py` (`BY_LOOP`). Source: the open case `dv-3EDO2Y-DietrichEtAl_JEPS_BrandedAid`
(doi:10.7910/DVN/3EDO2Y, CC0 1.0): nine by-prefixed `ameans v [if ...]` calls (45 tables) and nine
`mean v [if ...], over(g)` calls. No other open-list log uses either command.

## Algorithm

**ameans** (one variable, 95 %): for the n non-missing values of the group, t = t(0.975, n−1).

| Row | Mean | Limits |
|---|---|---|
| Arithmetic | x̄ | x̄ ± t·s/√n |
| Geometric | exp(mean ln x) | exp(mean ln x ± t·s_ln/√n) |
| Harmonic | 1/mean(1/x) | 1/(m ∓ t·s_inv/√n), m = mean(1/x): the ends swap |

An empty group prints Obs 0 and `.` in every column (one empty group in 3EDO2Y).

**mean, over(g)**: one subpopulation per level of g in the estimation sample (x and g non-missing, `if`), in
ascending order. Standard error sqrt(S/(n(n−1))) with n and S of the group; limits mean ± t(0.975, **N−1**)·se
with N the whole estimation sample (not n−1, not N−groups: the log's half-width divided by its standard error equals
t(0.975, N−1) to 7 digits). `Number of obs` is N.

**by-group header** (`bysort v: cmd` for a printing command): blank line, `linesize−1` dashes, `-> v = value`
(value label text if the variable has one), then the command's output, which opens with its own blank line. Witnessed at
linesize 105 (3EDO2Y, 104 dashes) and linesize 80 (HNPXO1 table 8, a by-prefixed summarize, 79 dashes). Only `ameans`
is on the loop list; `summarize`, `tabulate` and the rest stay `Unsupported` under `by` until a log is replayed for them.

## Layout (all pinned by the 18 blocks)

ameans row: `{name:>12} | {type:>10}{obs:>13,}{mean:>12}{lo:>16}{hi:>11} `, name abbreviated first 10 `~` last 1
(`abcdefghij~z`), numbers in automatic `%9.0g`, table rule 77 dashes. mean, over(): stub = variable name width W,
rule W+50, `Over` right-aligned in W, separator `-`×(W+1) `+` `-`×48, columns 11/11/14/12.

## Refused (Unsupported, not guessed)

ameans: several or no variables, `level()`, weights, a string variable, a value ≤ 0 in the group (how Stata treats
the geometric and harmonic rows then is not witnessed), a group of one observation, no observation passing `if`,
several by variables, `in` under `by`, by-variable value that is not an integer or labelled.
mean: no `over()`, several variables or over-variables, `level()`, `vce()`, `nolabel`, weights, strings, a variable
name outside 13..22 characters (five distinct witnessed widths in that range), a group of one observation, `by:`.
`e()` after `mean` holds only `cmd`, `N`, `df_r`; `lincom`/`testparm` after it are refused (Unsupported), not answered with an error Stata would not give.
`r()` after ameans: N, mean, lb, ub, and `_g`, `_h` variants (no `se`: not witnessed).

## Checks

- `tests/unit/test_ameans.py`: (1) independent arithmetic: exact `Decimal` sums with the tabulated Student t
  (not scipy) for three samples and for `mean, over()` at N = 10; the engine agrees to 1e-9 (scipy's t quantile is good to
  about 1e-11). (2) The authors' data and log: all nine ameans blocks and all nine mean blocks reproduce the log text
  line for line (skipped if the two cache files are absent). (3) Refusals.
- Harness: case `dv-3EDO2Y-…` ran to the end of the do-file (exit 0).
- What this cannot catch: the independent check shares the formulas' definitions with the engine (it is a separate
  computation, not a separate reading of the definitions); the geometric and harmonic definitions rest on the 45 witnessed
  tables, all with values 1..5.

## Open

One value differs in the last digit from the log: in one of the nine `mean …, over()` blocks, one subpopulation
mean prints one unit higher in its 7th significant digit in the log than in the engine. The mean is a decimal tie at
the 8th digit (…5 exactly in decimal), and its double sits just below it in binary. Python's `%.6f` rounds on the exact binary value; Stata's output suggests it rounds the shortest decimal
form half up. One data point cannot tell this from a one-ulp difference in Stata's accumulation, so `fmt.gnum`
is unchanged. The harness's last-digit tolerance counts the line as a match; the unit test pins the single known
difference.
