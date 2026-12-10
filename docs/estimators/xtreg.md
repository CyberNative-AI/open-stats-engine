# xtreg: random-effects GLS on an unbalanced panel, and the within estimator

`xtreg y x1 x2 i.t` and `xtreg y x1 x2 i.t, re` fit the one-way random-effects model

```text
y_it = x_it' b + a + u_i + e_it      u_i ~ (0, s2_u),  e_it ~ (0, s2_e),  t = 1..T_i
```

on the panel declared by `xtset panelvar timevar`, where the group sizes T_i differ. The sample applies `if`,
`in` and complete-case selection on the outcome, the regressors and the panel variable. A row in that sample
with a missing time value stops the command: no open log shows whether it would stay in the sample.
Groups of one row stay in. Factor terms and their base levels come from the shared factor-variable code, and the
table is the shared one in its z form (columns `z` and `P>|z|`, normal intervals), closed by a second rule that
carries `sigma_u`, `sigma_e` and `rho`.

Not built, so refused with `Unsupported`: `be`, `mle`, `pa`, `sa`, `theta`,
weights, `level()`, a missing declared panel variable, collinear random-effects regressors
(Stata would drop them with a note no open-list log shows), a single group, and a non-positive estimate of
`s2_u` (a log would print `sigma_u = 0`; none is on the open list). The supported variance options and
time-series operators are specified below for each estimator.

## Method

The variance components are Swamy-Arora estimators; the quasi-demeaning is the Fuller-Battese transformation
(Baltagi, *Econometric Analysis of Panel Data*, chapter 2 for the balanced panel, section 9.2 for the unbalanced
panel; Fuller and Battese, 1973, *JASA* 68). Let N be the number of rows, n the number of groups, `xbar_i` and
`ybar_i` the group means, and `T_h = n / sum_i (1 / T_i)` the harmonic mean of the group sizes.

```text
within regression   y_it - ybar_i  on  x_it - xbar_i   (no constant)
                    r_w  = rank of the within-demeaned regressors (columns that never vary in a group drop out)
                    s2_e = RSS_w / (N - n - r_w)

between regression  ybar_i  on  xbar_i and a constant, one row per group
                    r_b  = rank of that n x (K+1) matrix
                    s2_B = RSS_B / (n - r_b)

                    s2_u = s2_B - s2_e / T_h

quasi-demeaning     theta_i = 1 - sqrt( s2_e / (T_i s2_u + s2_e) )
                    y*_it = y_it - theta_i ybar_i,   z*_it = z_it - theta_i zbar_i,   z = (x, 1)
                    b = (Z*'Z*)^-1 Z*'y*                              (OLS on the transformed data)

covariance          V = [ RSS* / (N - K - 1) ] (Z*'Z*)^-1,   RSS* = sum (y* - z* b)^2
Wald chi2(K)        b_x' V_xx^-1 b_x   over the K slopes, P from the chi-squared distribution
rho                 s2_u / (s2_u + s2_e)
R-squared           squared correlation of  (y - ybar_i, xb - mean_i(xb))  within,
                    (ybar_i, mean_i(xb)) between, (y, xb) overall, with xb = z b
Obs per group       min, N / n (one decimal), max
```

### What the digits decided

Three rules are not in a textbook form and were found from the authors' digits, then confirmed against a second
implementation (below). Each was one of several candidates, tried against the open-list witness (5T2U2K, a panel of
1 to 4 rows per group with time-invariant regressors and factor-by-treatment terms among the regressors):

| Rule | Candidates tried | Result |
| --- | --- | --- |
| Degrees of freedom of `s2_e` | N-n-K, N-n-K+1, N-n, N-n-r_w | only N-n-r_w gives `sigma_e` to all 8 printed digits. With K regressors in the model but r_w < K varying within groups (time-invariant columns), N-n-K is off in the fourth significant digit |
| Degrees of freedom of `s2_B` | n-K-1, n-K, n, n-r_b | only n-r_b (the between design is rank deficient: the group means of the factor dummies are collinear) gives `sigma_u` to all 8 digits |
| Harmonic versus arithmetic mean of T_i in `s2_u` | T_h, N/n | only T_h; the arithmetic mean moves `sigma_u` in the second digit |
| Scale of V | `s2_e (Z*'Z*)^-1`, or the transformed regression's own residual variance `RSS*/(N-K-1)` | only the second reproduces the standard errors; the first gives standard errors larger by the constant factor 1.00083 on every row (a variance factor of 1.00167, common to all rows, which is how it was recognised) |

`r_w` and `r_b` are numerical ranks (singular values below `max(rows, cols) * eps * largest` count as zero,
after scaling each column by its largest entry; a within column counts as constant when its demeaned size is under
1e-10 of its raw size).

All candidates of the table were scored in one scratch script against the one witness, so no second attempt was
needed: the first search found a variant that matches.

## Stored results

`e(b)`, `e(V)`, `e(N)`, `e(N_g)`, `e(sigma_u)`, `e(sigma_e)`, `e(rho)`, `e(chi2)`, `e(df_m)`, `e(sample)`, and the
three R-squared values (`e(r2_w)`, `e(r2_b)`, `e(r2_o)`) and group sizes (`e(g_min)`, `e(g_avg)`, `e(g_max)`).
There is no `e(df_r)`: the table uses z, so a later `coefplot` draws normal intervals as the log's table prints them.

## Independent check

1. **`linearmodels` 7.1 `RandomEffects`** (Python, run in a container; a different implementation with its own
   variance-decomposition code) on the 5T2U2K regression, 6,290 rows, 1,792 groups, 16 coefficients:

   | Quantity | Largest absolute difference | Largest relative difference |
   | --- | ---: | ---: |
   | coefficients b | 6.3e-15 | |
   | covariance V (256 entries) | 1.8e-17 | 5.6e-11 |
   | variance of u_i, residual variance | agree to the digits printed by the library (6) | |

   The library reaches the same standard errors, so its covariance has the same scale rule as the one found above.

2. **Dense GLS** written for this check: for every group the matrix `Omega_i = s2_e I + s2_u 11'` is built and
   inverted, `b = (sum Z_i' Omega_i^-1 Z_i)^-1 sum Z_i' Omega_i^-1 y_i`, using the engine's `s2_e` and `s2_u`. Largest
   difference in b 8.6e-14. The covariance `(sum Z_i' Omega_i^-1 Z_i)^-1` is larger than the engine's by the same
   constant factor on every diagonal entry (engine/dense = 0.998335), and the factor equals the generalised residual sum of squares
   `Q = sum (y_i - Z_i b)' Omega_i^-1 (y_i - Z_i b)` divided by `N - K - 1`: with that scale the largest difference
   is 4.9e-16 (relative 1.2e-10).
3. The unit tests (`tests/unit/test_xtreg.py`) repeat the dense GLS with loop-written within and between regressions
   on an invented unbalanced and an invented balanced panel, check that on a balanced panel b equals the matrix-weighted
   combination of the within and between estimators, and pin the `linearmodels` result on the invented unbalanced panel.

What the check cannot catch: both references take their variance components from a Swamy-Arora-type estimator
like the engine's. The dense GLS takes the components from the engine itself, so it proves the transformation and the
covariance and not `s2_e` and `s2_u`. Those two are tied to the authors' printed digits (one panel) and to the
library's own estimates (same value on that panel and on the invented one). A panel on which the library and the
authors' program choose different variants (for example, one with a group-size mix that separates the harmonic mean
from another mean) would not be told apart by one witness: the harmonic-mean rule is pinned only by this panel.

## Replay and scope

The open case `dv-5T2U2K-Replication` holds the one `xtreg` block (default estimator, no options). It lies behind the
`coefplot` commands that precede it in the do-file, so the harness reaches it only once `coefplot` is available;
`tests/unit/logderived/test_xtreg_logs.py` replays the do-file lines from the reshape through `xtreg` and checks the
printed block against the authors' log character by character (private test: it quotes the log).

## Panel-clustered random effects

`xtreg y x, robust` uses the panel declared before the fit as the cluster. The same covariance is
available as `xtreg y x, re vce(cluster panelvar)`. The explicit `re` is optional and
`i(panelvar)` is an optional check against the declared panel's full variable name, including on
a conventional RE fit. It cannot declare or replace a panel. Other cluster variables, multiple
cluster variables, `cluster()`, `vce(robust)` and combinations of variance options are refused.
The clustered form also accepts first-order lags of numeric regressors with a declared time
variable. The shared time-series code resolves each lag within its panel and before estimation
sample selection.

The same Swamy–Arora components and quasi-demeaned GLS fit produce the coefficients. Let
`Z*` be the transformed design, `e*` the transformed residual, `G` the number of fitted panels,
and `K` the number of fitted columns including the constant. For each panel form the score
`s_g = Z*_g' e*_g`. With `B = (Z*'Z*)^-1`, the covariance is
`[G/(G-1)] [(N-1)/(N-K)] B (sum_g s_g s_g') B`. The Wald chi-squared tests all slopes using
this covariance. Coefficient tests and 95% intervals use the normal distribution. A
rank-deficient transformed design or panel-clustered covariance is refused before storing
or printing a fit. The score rank is tested after dividing each column by its transformed
regressor's norm, with a tolerance of `1e-10` times the transformed residual norm.

The existing HWMZII open case pins the data and author log from
[Harvard Dataverse](https://doi.org/10.7910/DVN/HWMZII), version 1.0, CC0 1.0. The author
log shows 12 `robust` random-effects fits with the declared importer panel as the cluster.
An independent NumPy replay of the admitted inputs compared three finite-sample scales.
Only the product above reproduced all 120 standard errors and all 12 Wald statistics to
their logged precision. The direct engine test removes the `asdoc` wrapper, checks the
displayed statistics against the log, and verifies that the candidate's explicit cluster
spellings produce the same fit. A separate dense GLS calculation with explicit panel
covariance blocks checks the full covariance matrix on invented balanced and unbalanced
panels. The engine reports the existing current-form headings and stores `e(clustvar)`,
`e(N_clust)`, `e(vce)` as `cluster`, and `e(vcetype)` as `Robust` for either spelling.

The author script itself wraps each fit in `asdoc` ([asdoc](asdoc.md)), which passes `robust` to
`xtreg`. Replayed whole, its 12 blocks match the log at linesize 80 once the first block's
existing-file notice is set aside: the author's `Myfile.doc` existed before the run, and a fresh
working directory has none. The table's name column is 13 wide there: a 13-character dependent
variable sets the column when the table still fits the line, and longer regressor names are cut
to 13 (first 11 characters, `~`, last); see `engine/ose/table.py`. `tests/unit/test_asdoc.py` replays the
script (private test: it quotes the log).

## Fixed effects: `xtreg y x ..., fe vce(cluster panelvar)`

The within (fixed-effects) estimator with covariance clustered on the panel variable takes
`fe` together with `vce(cluster v)`, `vce(clu v)` or `cluster(v)`, where `v` is the panel variable declared by `xtset`
(or restored from the data file, below), unweighted, with `if` and `in` as `regress` takes them and factor terms.
The quiet unclustered form is described below. Printed `fe` without a variance option, `robust`, `vce(robust)`,
clustering on another variable, weights, `be`, `mle`, `pa`, `sa` and time-series operators raise `Unsupported`.

```text
within transform    ytilde_it = y_it - ybar_i,   xtilde_it = x_it - xbar_i          (over the estimation sample)
regressors          the columns of the varlist, in order; a column is omitted when what the earlier kept columns
                    leave of its within-demeaned self is under 1e-9 of its size around the overall mean
slopes              b = (Xt'Xt)^-1 Xt'yt                      K = number of kept columns, n = groups, N = rows
constant            a = mean(y) - mean(x) b
covariance, slopes  V = c (Xt'Xt)^-1 [ sum_g (Xt_g' e_g)(Xt_g' e_g)' ] (Xt'Xt)^-1,   c = G/(G-1) * (N-1)/(N-K-1)
covariance, a       var(a) = mean(x)' V mean(x),  cov(b, a) = -V mean(x)   (the residuals of a within regression sum to
                                                      zero in every panel, so the constant's own score is zero)
t, intervals        t with G-1 degrees of freedom
F(df, G-1)          df = rank of the cluster scores (below); F = b' V^-1 b / K when that rank is K, else missing (.)
sigma_e             sqrt( RSS_w / (N - n - K) )
sigma_u             standard deviation (divisor n-1) of u_i = ybar_i - xbar_i b - a;   rho = s_u^2 / (s_u^2 + s_e^2)
R-squared           within: 1 - RSS_w / TSS_w;  between: corr(ybar_i, xbar_i b)^2;  overall: corr(y, x b)^2
corr(u_i, Xb)       correlation over the N rows of u_i with x_it b
```

Sources: Wooldridge, *Econometric Analysis of Cross Section and Panel Data* (2nd ed.), chapter 10, section 10.5 (the
fixed-effects estimator and its robust variance, which is the sandwich above on the transformed data) and Cameron and
Miller (2015), *J. Human Resources* 50(2), for the `G/(G-1)` cluster factor; the `(N-1)/(N-K-1)` part and the other
rules of this section come from the authors' digits, as follows.

### What the digits decided

Scored in one script against the open-list witness (H0TT9U, Table A1: five printed fits on a balanced panel of
325 groups with 10 rows each, models of 10 to 407 columns; models 2 and 3 were used to find the rules, models 4 and 5
confirmed them):

| Rule | Candidates tried | Result |
| --- | --- | --- |
| Small-sample factor of V | `G/(G-1)`; times `(N-1)/(N-K)`; times `(N-1)/(N-K-1)`; times `(N-1)/(N-K-G)`; times `(N-1)/(N-K-G+1)` | only `G/(G-1) (N-1)/(N-K-1)` gives the standard error of the regressor of interest to all 6 printed digits in both models; the first candidate is 0.15% low, the `(N-K)` one 0.015% low, the last two 5.4% high. It is the `regress, vce(cluster)` factor with the constant counted in K, which is what a regression of the shifted outcome on the shifted regressors and a constant gives |
| Standard error of the constant | the sandwich of that regression with the constant column; `mean(x)' V mean(x)`; adding `var(ybar)` | the first two are algebraically equal here and give the printed standard errors of the constants to all digits; the third is not needed |
| `sigma_u` | `s_B^2 - s_e^2/T`; `var(u_i)` with divisor n or n-1 | only `sd(u_i)` with divisor n-1, to all printed digits (the Swamy-Arora subtraction of the random-effects section gives zero here) |
| Rank of V for the F line | rank of V; of the cluster scores; sequential pivots | see the next subsection |

All five candidates of the first row were scored in one script against models 2 and 3; the one with `(N-1)/(N-K-1)`
hit every digit, so no second variant had to be documented and the stop rule was not reached.

### The rank behind a missing F

The log prints `F(k,G-1) = .` (a missing value) for the four models whose cluster
covariance is singular (a regressor fitted exactly, or more columns than the scores can span). The engine takes the
rank from the singular values of the cluster scores `S` (rows are groups; covariance = bread S'S bread, so the ranks
are equal), each column of `S` scaled to unit length unless it is below 1e-10 of the size a regressor with a real
residual would have (a coefficient fitted to nothing has noise scores and must not be scaled up). The rank is
the count above 1e-8 of the largest singular value; it is trusted only when the count above 1e-13 is the same.
Results on the witness:

| Model | Columns kept | Log df | Engine rank (1e-8 / 1e-13) | |
| --- | ---: | ---: | --- | --- |
| 2 (two noise coefficients) | 10 | 8 | 8 / 8 | equal |
| 3 | 19 | 19 (F computed) | 19 / 19 | equal |
| 4 | 155 | 152 | 152 / 152 | equal |
| 5 | 209 | 199 | 199 / 199 | equal |
| 6 | 407 | 272 | 276 / 282 | **differs**: the engine refuses to print |

For model 6 neither the scores, the covariance (rank 271 at the default tolerance, 272 at 1e-14, 276 at 1e-15),
nor sequential pivots (275) reproduce 272 with a tolerance that also holds for models 4 and 5. The engine stores
`e(df_m)` as missing for that fit and stops with `Unsupported` if it is asked to print it; a quiet fit (as in the
open case's Table 2) stores everything else. Not found: the rule that gives 272.

### Omission, repeated variables and cell terms

* Columns are tested in varlist order; the first column of a collinear set is kept and the later ones omitted, with
  `note: NAME omitted because of collinearity.` printed before the header (one line per column, in column order)
  and `0  (omitted)` in the table. The log shows time-invariant regressors dropping out in this way, factor
  dummies spanned by earlier dummies, and cell columns whose within-demeaned sum is zero.
* A variable written twice gives two columns and the later one is omitted (the log's `z` ends in a variable that the
  varlist repeats, and `Trade` and `TradeC` are the same variable); `FV.parse` removes repeats, so `xtreg` builds its
  design token by token.
* `i.A#i.B` without `##`: the log shows two fits, `i.A#i.B` and `i.C#i.A`, each with
  `i.A` as a main effect later in the varlist. Both list every cell of the factor that has a main effect and
  every cell of the other factor except its lowest level; the cell labels right-align each level to the widest level
  of its factor (`39  800` beside `39 1000`; shared `display_rows`). That shape is built. Any other shape (no main
  effect, both with one) is built only for a quiet fit and only when two extreme cell sets, every cell and
  every cell but the lowest level of both factors, keep the same number of columns: they bracket whatever Stata
  keeps, equal counts mean equal spans, and the coefficients of the other regressors depend on the span only
  (Frisch-Waugh). An empty cell is allowed on a quiet fit only (the column is zero and is omitted); how a printed table
  shows it is not pinned.
* The table is the shared one with the `Robust` title and the older small-number form `.0000742` (the digits
  are never normalised by the scorer); the name column widens to a 3-column gap from the line (84 in 87), the
  smallest gap a log shows (`name_width(margin=3)`; other estimators keep 6).

### Panel setting from the data file

The do-file never runs `xtset`. The data file carries the setting in `_dta[_TSpanel]`, `_dta[_TStvar]`, `_dta[_TSdelta]`
(a hexadecimal float, `+1.0000000000000X+000` is 1) and the older `iis` and `tis`; `use` now restores it silently
(`restore_declaration` in `commands/tsset.py`). The panel variable must be in the file, numeric and integer-valued.
The file of the witness names a time variable it no longer holds, and its log still prints the panel variable, so a
missing time variable leaves a panel-only setting. A time variable that is in the file but string, calendar-formatted or
not integer-valued, a delta that is not a positive integer, and characteristics that disagree with each other leave
the data undeclared, as before. No variable is chosen by its name.

### What is refused when printing

A quiet fit stores its results as they are; a fit that prints is refused (`Unsupported`, nothing printed) when:
a coefficient has no sampling variance (an exactly fitted series: the log prints its coefficient as rounding noise,
`2.32e-15`, which no engine reproduces); the panel is unbalanced (the `sigma_u`, between-R-squared and group-size
rows are pinned only for a balanced panel); the F degrees of freedom is not stable (above); a cell term has an unpinned
shape or an empty cell.

### Stored results

`e(b)` and `e(V)` over all columns including omitted ones (zero rows and columns) and the constant last,
`e(N)`, `e(N_g)`, `e(N_clust)`, `e(df_m)`, `e(df_r)` (G-1), `e(F)`, `e(rss)`, `e(sigma_u)`, `e(sigma_e)`, `e(rho)`,
`e(r2_w)`, `e(r2_b)`, `e(r2_o)`, `e(corr)`, `e(g_min)`, `e(g_avg)`, `e(g_max)`, `e(vce)`, `e(vcetype)`, `e(clustvar)` and
`e(sample)`. `sigma_u`, `rho`, `r2_b` and `corr` are not computed on an unbalanced panel or for the quiet unclustered
form; reading them stops with an Unsupported error instead of returning missing. Earlier builds stored the
cov(b, a) entries of the clustered form with the wrong sign (+V mean(x)); the standard errors were not affected.

A quiet fit stores some values its printed form would refuse: coefficients of a cell term whose base cells no log
shows (and the constant, which moves with them), exactly fitted coefficients (rounding noise), and `e(df_m)`/`e(F)`
when the rank of the cluster covariance depends on the tolerance. Those entries are listed as not pinned, and reading
one through `_b[]`, `_se[]`, `e()`, `matrix … = e(b)`/`e(V)`, `coefplot` or `margins, dydx()` stops with an
Unsupported error. The other coefficients do not depend on that choice (same span), so they stay readable.

After a linear fit, `margins, dydx() post` keeps the fit's residual degrees of freedom. Releases differ on whether
the posted table tests on the normal or on t with those degrees of freedom; `esttab` prints a star only when both
give the same star, and refuses otherwise.

### Independent check

1. **`linearmodels` 7.1 `PanelOLS`** with `entity_effects=True` and `cov_type="clustered", cluster_entity=True,
   debiased=False` (run in a container; a different implementation of the within estimator and of the clustered
   sandwich), on two regressions: the witness's model 3 on the real data (3,250 rows, 325 groups, 19 regressors) and an
   invented unbalanced panel (198 rows, 60 groups, 2 regressors). The library's undebiased covariance times
   `G/(G-1) (N-1)/(N-K-1)` against the engine's:

   | Regression | Largest absolute difference in b | Largest relative difference in b | Largest relative difference in V |
   | --- | ---: | ---: | ---: |
   | real, model 3 | 1.4e-15 | 1.2e-13 | 1.5e-13 |
   | invented, unbalanced | 0 | 0 | 1.3e-16 |

   The library's own `debiased=True` rule is a different small-sample factor (it is 1.0059 and 1.0102 times its undebiased
   covariance here, against the engine's 1.0090 and 1.0274); it does not reach the authors' digits and is not used.
2. **A dummy-variable regression** written for the unit tests (`tests/unit/test_xtreg_fe.py`): explicit group dummies,
   `np.linalg.lstsq`, a cluster sandwich over groups, then the same factor; and the regression of the shifted outcome on
   the shifted regressors and a constant for the constant's standard error. Agreement to 1e-9 (b) and 1e-8 (V) on a
   balanced and an unbalanced invented panel.

What these checks cannot catch: both references apply the factor `G/(G-1) (N-1)/(N-K-1)` that was read off the
authors' digits, so they prove the algebra (within transform, sandwich, constant) and not the factor itself, which
rests on one balanced witness (K from 2 to 155 columns, G = 325). The rank behind a missing F, the omission order and
the cell-term shape are tied to the authors' printed lines only; the library has no counterpart. `sigma_u` and `corr(u_i,
Xb)` are checked against the digits on a balanced panel only.

### Replay

`tests/unit/logderived/test_xtreg_fe_logs.py` replays Table A1 and Table 2 of the open case `dv-H0TT9U-...` (private: it
quotes the log). Table A1 models 3, 4 and 5 are identical to the log apart from the older-only wording listed in that
test; model 2 differs only in the three noise rows; model 6 only in the F degrees of freedom (272 in the log).
The six posted `margins` results of Table 2 equal the digits of the author's `esttab`.

## Quiet unclustered fixed effects: `quietly xtreg y x ..., fe`

This form uses the same complete-case sample and within regression. Singleton groups stay in the sample. Let `N`
be the number of retained rows, `G` the number of retained groups, `K` the number of retained slopes, `Xt` the
demeaned regressors and `xm` their grand mean before demeaning.

```text
residual df         N - G - K
variance scale      s2 = RSS / (N - G - K)
slope covariance    V = s2 (Xt'Xt)^-1
intercept           mean(y) - xm b
intercept variance  s2/N + xm V xm'
slopes vs intercept covariance  -V xm'
log likelihood      -(N/2) [log(2π) + 1 + log(RSS/N)]
model rank for AIC and BIC        K + 1
```

Coefficient tests use the t distribution with `N - G - K` degrees of freedom. The conventional covariance is
equivalent to least squares with a dummy for each group and an observation-weighted intercept contrast.
[StataCorp fixed-effects intercept explanation](https://www.stata.com/support/faqs/statistics/intercept-in-fixed-effects-model/)

An independent within fit and an explicit dyad-indicator QR fit agree within `2.79e-13` for coefficients and
`8.89e-16` for covariance. The private log-derived fixture fits the original quiet Model A3.7 command on 618 rows
in 146 dyads, including 48 singletons. It checks all 11 coefficients, standard errors and significance marks,
plus N, log likelihood, AIC and BIC against the deposited table. The rounded cells fit residual divisors 460–463,
give the same stars under t and normal tests, and do not distinguish the two tested intercept variances. The
six-row invented fixture exercises the singleton rule, full covariance and the difference between t and normal
stars. Direct display, including the panel-effects F-test, remains unsupported. [3ZVRIQ v1.0](https://doi.org/10.7910/DVN/3ZVRIQ)
