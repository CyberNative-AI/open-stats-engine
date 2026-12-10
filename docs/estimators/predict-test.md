# predict and test after regress and logit

Engine: `engine/ose/commands/predict.py` and `engine/ose/commands/test.py`. Tests: `tests/unit/test_predict.py` and
`tests/unit/test_test.py`. Real-data witnesses: open-list package UYWSDC (author log 7161797: two `predict …,
residuals` after `reg` at l.5386 and l.5692, four `test` blocks after `reg …, robust` at l.6961, l.7050, l.7407, l.7495)
and G1UYL0 (author log 4641899: `predict phat` after `logit`, l.612). Lead census of the 1,771 open-list logs: `test`
after `reg` 486 echoes, after `logit` 53; `predict` default after `reg` 115, after `logit` 111; `, xb` 56;
`, residuals` 71 or more.

## What is built (2026-11-26)

`predict [type] newvar [if] [in] [, statistic]`

| Fit | Statistic | Value |
|---|---|---|
| `regress` | `xb` (default) | x'b |
| `regress` | `residuals` (also `r`, `re`, `res`, `resid`) | y − x'b |
| `logit` | `pr` (default) | 1 / (1 + exp(−x'b)) |
| `logit` | `xb` | x'b |

`type` is any numeric storage type except the integer ones (refused); the default is the session type, `float`. Values are
computed in double and then rounded to the storage type, so a later `gen e2 = e^2` sees the float residual, as in the
logs. Any other statistic or option (`leverage`, `stdp`, `cooksd`, `score`, `rstandard`, `deviance`, `residuals` after
`logit`, …) refuses at its line, as does a fit with weights (`e(wtype)` set: analytic weights with clustering, and
the weighted `regress [pweight], robust` fit), another estimator, a fit whose regressors changed since the estimation
(any replaced value of a model variable, rows dropped or reordered), time-series operators in the model, and a
factor level in a row to be predicted that the estimation sample never held.

`test` forms: `test v1 [v2 …]` (each coefficient zero, jointly), `test v1 = 0`, `test v1 = v2`, and one restriction
whose sides are sums and differences of names, or 0 on the right (`test a + ab = c + cb`, `test a - b = 0`). The
restriction is left side minus right side; its ` ( 1)` line lists the nonzero terms in model column order, a leading
`- ` when the first is negative, as for `v1 = v2`. Witness: an open log with 48 such tests after `reg …, robust`, each
constraint line and F pair equal (12-06 replay). Names are a variable
name exactly as the model prints it (an abbreviation refuses: no log shows how `test` resolves one), a factor-level coefficient (`2.g`, as the model prints it) or `_cons`.
Refused: options (`accumulate`, `coef`, `equal`, `matvlc`, …), parentheses, equations (`[eq]x`), `_b[x]`, chained
equalities, constants other than 0 (and a 0 on the left of a sum), coefficients times constants, a coefficient named twice, a name that is not a
coefficient of the model, an omitted coefficient, constraints whose R V R' is singular (Stata drops a constraint and prints
a note no log shows to us), more than 99 constraints, a statistic of 100000 or more (census F lines show at most four integer digits), and a fit with weights.

## Algorithm and sources

- Wald statistic for H0: R b = 0, with R the constraint matrix (one row per printed constraint) and V the stored
  coefficient covariance of the fit (unadjusted, HC1 robust or one-way cluster for `regress`; observed information,
  robust or cluster for `logit`): W = (Rb)'(R V R')⁻¹(Rb) (Wald 1943, *Trans. Amer. Math. Soc.* 54:426; Greene,
  *Econometric Analysis*, ch. 5).
- After `regress`: F = W / q on (q, e(df_r)) degrees of freedom, p = upper tail of F. e(df_r) is N − k for the
  unadjusted and robust fits and G − 1 for the clustered fit, so the F denominator follows the fit. After `logit`:
  chi2 = W on q degrees of freedom, p = upper tail of chi2. Distributions from SciPy.
- `predict`: the fit's design columns (with their fit-time factor levels) are rebuilt for every row of the data in
  memory; a row with a missing value in any model variable (for `residuals` also in y) gets a missing value. Rows
  outside the estimation sample get values (Stata documents `xb`, `pr` and `residuals` as available out of sample);
  `if` and `in` restrict the rows that get values; `(N missing values generated)` counts every row left missing,
  including rows excluded by `if`.
- Stored results: `r(F)`, `r(df)`, `r(df_r)`, `r(p)`, `r(drop)` (= 0) after `regress`; `r(chi2)`, `r(df)`, `r(p)`,
  `r(drop)` after `logit`.

## Layout learned from open-list and census logs

- `predict` with no statistic first prints `(option xb assumed; fitted values)` after `regress` (2,397 census lines across all estimators that predict `xb` by default)
  or `(option pr assumed; Pr(depvar))` after `logit` (G1UYL0, 69 census lines). An explicit statistic prints no
  such line. Then, if any value is missing, `(N missing values generated)`, with `1 missing value` in the singular
  and thousands separators (UYWSDC, both blocks).
- Variable labels: `xb` carries `Linear prediction` (census: 29 summary tables titled so) and `pr` carries `Pr(depvar)`
  (the title of G1UYL0's summary table). No log shows the label of `residuals`, so reading it refuses.
- `test`: a blank line, one line per constraint, ` (%2d)  ` followed by the constraint text, a blank line, then
  `F(%3d,%6d) =%8.2f` right-aligned under seven spaces and `Prob > F =%10.4f` under twelve (UYWSDC); after `logit`
  `chi2(%3d) =%8.2f` under eleven spaces and `Prob > chi2 =%10.4f` under nine (G1UYL0). The tenth constraint prints
  ` (10)` (census).
- Constraint text: `v = 0` for a zero constraint (also `1.x = 0` for a factor level and `_cons = 0`); `test a = b` prints the
  terms in model column order with a leading `- ` when the first term's coefficient is −1: ` ( 1)  a - b = 0` when a is
  the earlier column and ` ( 1)  - b + a = 0` when b is (both appear in the census, and the order of the model's own
  `reg` line explains each).

## Checks

- Unit tests (53): the numbers against a numpy least-squares/IRLS covariance and a hand-written R; layout strings;
  every refusal named above.
- UYWSDC replay (scratch do-file from the `reg` before do l.295 and l.318 and the four `reg` before the `test` lines,
  run on the case's own data): both `predict` blocks and all four `test` blocks are **byte-identical** to the author log,
  including `F` and `Prob > F`. The open case itself stops earlier (at `xtpcse`), so this is a replay, not the case score.
  The `predict …, leverage` line that follows each residual block refuses.
- Independent check with statsmodels 0.15.0 in a contained container, on invented data (700 rows, 23 missing regressors,
  a four-level factor, 40 clusters): `OLS(...).f_test` with the fit's own covariance (unadjusted, HC1, cluster
  with `use_correction`) and `Logit(...).wald_test(cov_p=…)` with covariance from statsmodels' own
  score/Hessian (HC0 × N/(N−1) for robust, clustered × G/(G−1)). 8 cases × 8 constraint sets, plus `predict`
  of fitted values, residuals, `pr` and `xb` on all rows including rows outside the fit. Largest differences:
  statistic 2.6e-10 relative, p 4.9e-11 absolute (5.2e-10 relative above 1e-10), denominator df 0 (the
  cluster fit gives 39 = G − 1 on both sides), `predict` 1.6e-9 relative (logit `xb`; the logit fit stops at the
  engine's convergence tolerance), OLS fitted values 1.3e-11 relative, residuals 2e-15 absolute. Missing-value patterns
  are identical. What it cannot catch: the printed layout, and the choice of covariance formula where statsmodels and
  Stata share a convention.

## Not verified by any log

- Residuals and `xb` out of sample: Stata's manual lists them as unstarred (available out of sample). UYWSDC does not
  separate the readings (no row outside the sample has complete regressors there), so the out-of-sample count and
  values rest on the documentation and the unit tests.
- The `(N missing values generated)` count under an `if`: counted over all rows, as `generate` does; no open log shows it.
- The `- b + a = 0` rule is read off two census blocks; a three-term or reordered constraint is not built.
