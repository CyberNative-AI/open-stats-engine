# `mlogit`: multinomial logistic regression, and `margins, dydx(i.x) atmeans` after it

**Form.** `mlogit y varlist [if] [in], base(#) [robust]` with `y` a numeric outcome taking nonnegative integer
values (no value labels) and the regressors continuous variables or two-level factors `i.v`, each printing on one
row. Prints the iteration log, the header and one coefficient panel per outcome. Then
`margins, dydx(i.v) atmeans [post]` for a two-level factor `v` of the model, with the outcomes numbered 1..K.

Witness: open-list package EX9SDT, `Replication_Appendix_Log.log` (file 10871675): 7 `mlogit … , base(1)` fits of
a four-outcome variable (3 with `robust`, 4 without), each followed by `margins, dydx(i.x) atmeans post`. All 14
blocks are byte-identical on replay (`tests/unit/logderived/test_mlogit_logs.py`, private). Census reach, counts
only: `mlogit` is echoed 328 times in 64 Dataverse logs; 10 logs show the multi-outcome `_predict` margins legend.

## Algorithm

Outcomes v₁ < … < v_K, base outcome b. For each non-base outcome j, a coefficient vector β_j over the regressors
and a constant; β_b = 0. For row i with regressors x_i,

  Pr(y_i = v_j) = exp(x_i β_j) / Σ_m exp(x_i β_m),   log L = Σ_i log Pr(y_i = observed outcome).

With P the N × (K−1) matrix of fitted non-base probabilities and Y the matching indicators:

| Quantity | Formula |
|---|---|
| score for β_j | X'(Y_j − P_j) |
| information block (j, l) | X' diag(P_j (1[j=l] − P_l)) X |
| start | slopes 0; constant of outcome j = log(n_j / n_b), the constant-only fit; its log likelihood is iteration 0 |
| step | Newton direction, then the shared step and stopping rule of `ose/ml.py` (the one `logit` and `xtpoisson` use: full step, halved on a fall, else extended by 1/8, 1/4, … while the likelihood rises; stop when the likelihood moved by less than 1e-7 relative and g'H⁻¹g < 1e-5) |
| default covariance | inverse information at the estimate (`OIM`) |
| `robust` | H⁻¹ (Σ_i s_i s_i') H⁻¹ × N/(N−1), s_i the row's score; the factor is the one `logit, robust` uses (EX9SDT, docs/estimators/logit.md) |
| `LR chi2(df)` | 2 (log L − log L₀), df = (K−1)(k−1), k counting the constant |
| `Wald chi2(df)` (robust) | β_s' V_s⁻¹ β_s over every slope of every non-base outcome |
| `Pseudo R2` | 1 − log L / log L₀ |
| z, P>\|z\|, interval | b/se, 2(1 − Φ(\|z\|)), b ± 1.959964 se |

Sources: McFadden, "Conditional logit analysis of qualitative choice behavior" (1974); Greene, *Econometric
Analysis*, the multinomial logit section (likelihood, score and Hessian); White (1982) for the sandwich. The
starting values and the stopping rule were read from the authors' iteration logs: every one of the 7 fits' lines
(5 to 10 iteration lines each) is reproduced by the shared rule with no change.

**Separation.** A regressor level whose rows all fall in one outcome has no finite maximum; the coefficient grows
until the stopping rule ends the fit. EX9SDT has this twice (a binary control with a handful of rows, all in one
outcome): the log prints the coefficient (above 10) and its robust SE with no note, and the engine reproduces both
to the last digit because it stops at the same iteration. This is accepted. Refused: a coefficient beyond 20, a
fit that does not converge, and an outcome *completely* determined (every row of the outcome with fitted
probability above 1 − 1e-5 and every other row below 1e-5), none of which is in a log.

## Layout (the rule written down)

- A blank line, the iteration lines `Iteration 0:  Log pseudolikelihood = -1234.5678  ` (`Log likelihood`
  without `robust`; label padded to 14, value `%10.0g` right-aligned in 10, two trailing blanks), a blank line.
- Header: `Multinomial logistic regression` padded to 56, then `Number of obs`, `Wald chi2(df)` or `LR chi2(df)`,
  `Prob > chi2`, and `Log pseudolikelihood = …` on the left of `Pseudo R2`; labels padded to 13, ` = `, values in 6.
- Table: the name column is the longest row label (12 at least; widened while the table stays 6 or more columns
  inside the line, as for every coefficient table). `Robust` over `std. err.` with robust; capital `Std. err.`
  without. Then for each outcome in increasing order: a rule `----+----`, the outcome value left-aligned on its own
  line, and its rows (regressors in order, then `_cons`). The base outcome's panel is the single line
  `1            |  (base outcome)`. A closing rule.
- Cells use the coefficient-table number rule (`ose/table.py`): `%9.0g`, with 7 fixed decimals for magnitudes in
  [1e-5, 1e-4) and `%.2e` (trailing zero kept) below 1e-5. Census of table rows in 3,332 logs, counts only: in
  [1e-5, 1e-4) 3,450 fixed and none in e-notation in the coefficient column; below 1e-5, 4,542 in e-notation and
  none fixed; 422 mantissas end in 0, none are stripped. The engine used the stripped `gnum` form in the newer
  layout before this change; the margins table of EX9SDT block 5 has a cell in [1e-5, 1e-4).

## `margins, dydx(i.v) atmeans` after `mlogit`

x̄ is the profile at the estimation-sample means (a factor contributes the share of each level), with v set to
its base level l₀ or to its other level l₁. For each outcome k = 1..K (base included):

  effect_k = p_k(x̄ | v = l₁) − p_k(x̄ | v = l₀),   ∂p_k/∂β_j = p_k (1[k=j] − p_j) x̄,

and the delta-method covariance is G V G' with G the difference of the two gradients and V the fit's covariance.
The effects sum to zero over the outcomes.

Layout: `Conditional marginal effects` with `Number of obs = N` ending at column 78; `Model VCE: Robust` (or
`OIM`); `dy/dx wrt: 1.v` (one space; no `Expression:` line); one line per outcome
`k._predict: Pr(y==k), predict(pr outcome(k))`; the `At:` block (as after `logit`); the table, whose name column is
the longer level label plus one; `0.v  |  (base outcome)`; a rule; `1.v  |`; `_predict` right-aligned; the rows
`1` … `K` indented one column; a rule; the factor note.

Refused: no `atmeans` (average effects: no log), a continuous variable or several variables in `dydx()`, a factor
with three or more levels, a value-labelled factor, outcomes not numbered 1..K, a name column of 12 or less or
beyond 32, a table within 6 columns of the line, and any change to the regressors since the fit. `post` replaces
the estimates with a result that keeps no coefficient vector, so `_b[]`, `matrix e(b)`, `esttab` and `coefplot`
refuse after it (the posted column names are not witnessed).

## Independent check

`tests/unit/test_mlogit.py`: the likelihood written again with `scipy.special.log_softmax`, maximised by BFGS
with the gradient X'(Y − P) and polished by Newton steps on a central finite-difference Hessian, to a gradient
below 1e-8; robust meat from finite-difference per-row scores. Invented three-outcome data (N ≈ 810, a binary
factor and a continuous regressor), seeds 5–7:

| | largest difference |
|---|---|
| coefficients | 3.5e-7 (the engine stops at the 1e-7 likelihood tolerance, as the log does) |
| OIM standard errors | 5.6e-7 relative |
| robust standard errors | 1.1e-6 relative (the finite-difference reference's own error) |

Margins: effects and delta-method SEs against finite differences of the probabilities written in the test
(effects within 6e-7, SEs within 1e-5 relative). statsmodels `MNLogit`: **NOT RUN**, statsmodels is not in the
engine environment and host installs are blocked; the scipy fit above is the second implementation.

## Not built (refused with Unsupported)

Weights; a base outcome given other than as `base(#)` (including `baseoutcome(#)` and the default, the most
frequent outcome); `rrr`, `constraints()`, `noconstant`, `level()`, `nolog`, clustered or other `vce()`; an
outcome that is not a nonnegative integer, is value-labelled or takes one value; `base()` naming a value the
outcome does not take; collinear regressors (no omission note in a log); factors of three or more levels,
labelled factors and interactions (no panel layout in a log). The stored `e()` keeps the scalars (`N`, `ll`,
`ll_0`, `r2_p`, `chi2`, `p`, `df_m`, `k_out`, `baseout`, `ibaseout`, `converged`, `ic`) but no `e(b)`/`e(V)`.
