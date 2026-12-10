# Predictive margins and average marginal effects

## Predictive margins

After an unweighted `regress` or `logit`, `margins` averages predictions
over the fitted sample. A factor marginlist sets each observation to the
requested factor level or combination of levels. Use `at()` to fix a
regressor at a value or to request profiles from a numeric list. Other
regressors keep their observed values.

```stata
logit passed i.section##c.hours rainfall, robust
margins section, at(hours=(0 1 2)) post
```

`atmeans` and `at((means) _all)` replace regressors with their means
over the estimation sample. `at((mean) hours)` averages only the named
regressor. For factors, the mean of each indicator is its sample share.
Explicit values and the factor levels under evaluation take precedence
when calculating predictions. Interaction columns are rebuilt from the
profile's components.

For profile a, let Xᵢ(a) be its design row for observation i, b the
fitted coefficients, and V their covariance from the chosen estimator.
The prediction and gradient are

```text
linear: m(a) = mean_i(X_i(a) b)
        G(a) = mean_i(X_i(a))

logit:  p_i(a) = logistic(X_i(a) b)
        m(a) = mean_i(p_i(a))
        G(a) = mean_i(p_i(a) (1 - p_i(a)) X_i(a))
```

The joint delta-method covariance is G V Gᵀ, and each standard error is
the square root of its diagonal entry. The linear table uses the fit's
residual degrees of freedom for t tests and 95% intervals. The logit
table uses normal tails and intervals. See Cameron and Trivedi,
*Microeconometrics*, chapter 14, for averaging and the delta method.

`r(b)`, `r(V)` and `r(table)` give the estimates, covariance and
statistic rows. `post` also puts the predictions and their covariance
in `e(b)` and `e(V)` for `eststo` and `coefplot`. Posted linear
predictions carry the fit's residual degrees of freedom, so the plot
uses the same intervals as the table. The fit stays active when `post`
is absent.

Both estimators use the current margins layout. The numbered profile
legend is pinned by census log 7517666, lines 243–259, and its mean
entries and factor shares by 14337749, lines 415–433. Single-profile
spacing is pinned by 6304880, lines 374–389, and 10871675, lines
1652–1669. The table widens for a long interaction heading as in
10263853, lines 786–801.

Against a separate scalar calculation on invented linear and logistic
datasets, the largest absolute difference was 1.11 × 10⁻¹⁶ for a
prediction and 6.94 × 10⁻¹⁷ for a standard error. The comparison also
checks the off-diagonal covariance.

Prediction requires the original estimation sample and unchanged
fitted design. Unsupported forms include continuous marginlist terms,
regressors outside the model, weighted fits, alternative prediction
functions, unconditional variance, `over()`, `by()`, `if`, `in`,
and combinations of `at()` with derivatives or elasticities. Multiple
`at()` profiles crossed with a factor interaction also stop because
the table heading for that combination has no current layout witness.
A factor in the marginlist with a value label attached stops too: its
rows would print the labels, and that layout is not implemented yet.

The title is `Adjusted predictions` when every model variable is fixed
by `at()`, set to its mean, or named in the marginlist, and `Predictive
margins` otherwise (census log 11582836, lines 2395–2398, shows a model
of marginlist factors alone printing `Adjusted predictions`).

### Posting one difference of numbered linear predictions

`xlincom 6._at-4._at, post` looks up two names from the active linear
`margins, at() post` results. The estimate is m₆ − m₄ and the variance is
V₆₆ + V₄₄ − V₆₄ − V₄₆ using the joint covariance of those margins. The
t statistic, two-sided p-value and 95% limits use the fit's residual
degrees of freedom. Posted numbered linear predictions retain the
sample and its count for this calculation.

`xlincom` replaces the active coefficients and covariance with one row
named `lc_1` and its variance. It carries the sample, count and degrees
of freedom through to the new results and returns the coefficient
table and level in `r()`. The first two subtractions in Figure 6 of the
[QQGCLX replication](https://doi.org/10.7910/DVN/QQGCLX) witness this
form and its output. See the [xlincom command reference](https://github.com/WWakker/xlincom/blob/master/xlincom.sthlp)
for the documented posting and inference rules.

The same command also posts one difference of two subtractions,
`xlincom ((3._at-1._at)-(6._at-4._at)), post` (the form of Figure 6, source line 264).
The weights are +1, −1, −1, +1 on the four named margins, the estimate is
their weighted sum, and the variance is w′Vw over the joint covariance of
all four, so covariances between the pairs count. The printed label drops
the outer parentheses. Everything after posting is as for one subtraction.

The supported syntax takes one unnamed subtraction, or this one witnessed
difference of two subtractions with four distinct margins, and bare `post`.
Other expressions, nonnumbered margins and nonlinear fits refuse.

### Plotting a numeric profile

Immediately after predictive `margins, at()` with one fixed continuous
regressor and no marginlist, run `marginsplot` to connect the predictions
in increasing numeric order. The graph draws the confidence limits already
stored in `r(table)` and accepts explicit numeric tick positions with quoted
labels. Each position in the profile must be distinct.

```stata
margins, at(hours=(0 2.5 8))
marginsplot, title("") xtitle("Hours") ytitle("Predicted probability") ///
    xlabel(0 "None" 2.5 "Short" 8 "Full") plot1(color(black)) ///
    graphregion(color(white)) legend(off)
graph export predictions.svg
```

The resulting graph is also available to `graph save`. The saved lag-grid
form continues to use `marginsplot, title() saving(name, replace)`.
The open case for [Daniels's replication package](https://doi.org/10.7910/DVN/3ZVRIQ)
records the ordinary graph's transcript.

### Plotting offset factor profiles

After ordinary linear predictive margins with two fixed factors, the witnessed
`mplotoffset` form draws a complete grid with two series. The first factor in
`at()` gives the x positions and the second gives the plot groups, sorted by
numeric level. This dimension order is independent of the order used to number
the stored predictions. `offset(s)` shifts the first group's dots and spikes
by `-s/2` and the second group's by `s/2`. The ticks, predictions and confidence
limits retain their original values.

This form takes `recast(scatter)`, `recastci(rspike)`, a filled-circle marker
and explicit black or gray colors for each dot and spike layer, and a
two-column bottom legend. Layers 1 and 2 are the confidence intervals and
layers 3 and 4 are the corresponding scatter keys. The two legend labels
must be printable ASCII. The renderer also supports the witnessed y-axis
range and a single numeric reference line. Figure 4 in the QQGCLX analysis
exercises this form. Spacing around the legend, marker size, and typography
use the engine's PDF layout.

### Saving predictive margins for two fixed factors

After an unweighted clustered regression, `margins, at() saving(name, replace)`
can save a grid of two fixed factors, each with at least two distinct levels
that fit in a byte. Use two explicit factor lists and omit a marginlist,
means and `post`. The saved file is a regular DTA that `use` and `append`
can read. The current dataset and fit stay active.

The file implements the consumer in QQGCLX, Figure 5 (do-file
lines 197–234). `_at1` and `_at2` follow the printed factor assignments,
which put treatment before political knowledge in that case.
`_margin`, `_ci_lb` and `_ci_ub` carry the prediction and its 95% limits
from the same calculation as `r(table)`. The engine stores the two factor
columns as bytes and the predictions and limits as doubles.

Three more columns follow what appending these files prints in the
QQGCLX log; the census holds no other witness:

- `_term` and `_atopt` are byte columns equal to 1, each with a value label
  of the same name. Appending a saved file to one already in memory prints
  the already-defined label note for `_term`, then for `_atopt`. `append`
  prints this note only for a label that a variable appended from that file
  uses. No log shows the label text. The engine writes its own term name
  (`_cons` for no marginlist) and the `at()` request as typed.
- `_pvalue` is the `r(table)` p-value at float precision, stored in the
  smallest type that holds it exactly. When every p-value of a grid rounds
  to zero at float precision, the column is a byte. A later file with a
  nonzero p-value widens it, and `append` prints the storage note before
  the label notes, as in the QQGCLX log: there the first two topics
  save bytes and the third widens the column to float. A p-value below
  float's normal range (about 1.2e-38) that would not round to zero is
  refused, because no log shows whether it would be stored as a subnormal.

The deposited consumer reads these columns by name. The authors' files may
hold columns no log shows (the standard error and test statistic, for
example), and their physical column order is unknown.

## Average marginal effects

`margins, dydx(varlist)` prints the effect of each requested regressor on the predicted probability, averaged over
the fitted sample, or evaluated at the regressors' means with `atmeans`. Use `post` to make the results available to
`estimates store`.

```stata
logit passed hours i.section, robust
margins, dydx(hours) post
estimates store hourly_effect

logit passed i.arm hours i.section, robust
margins, dydx(arm) atmeans post
```

The command uses the fitted design and estimation sample. A regressor entered as a plain variable is continuous,
whatever its values: a binary variable entered without `i.` gets the derivative, not a discrete change. A factor
regressor (`i.x` in the fit, named `x` or `i.x` in `dydx()`) gets the discrete change from its base level.

### Calculation

Let X be the logit design including its intercept and any factor columns, b the fitted coefficients, and V their
covariance from the fit (observed information, robust or cluster, as fitted). Write p(x) = logistic(x b) and
w(x) = p(x)(1 − p(x)).

Continuous regressor in column k, averaged over the n fitted rows (with `atmeans`, evaluated at the one row of means):

```text
AME[k] = mean_i(b[k] * w[i])
G[k,j] = mean_i(b[k] * w[i] * (1 - 2*p[i]) * X[i,j])
         + (j == k) * mean_i(w[i])
```

Factor regressor with base level 0 and level l: let m(l) be the mean predicted probability with the factor set to l
for every row (the other regressors keep their observed values), or, with `atmeans`, the probability at the means
profile with the factor set to l (the other factors' indicators at their sample shares). Then

```text
effect(l) = m(l) - m(0)
G(l)      = mean(w * X(l)) - mean(w * X(0))
```

where X(l) is the design with the factor set to l. The delta-method covariance of the requested effects is G V Gᵀ.
Its diagonal gives the squared standard errors. The table uses z = effect / SE, a two-sided normal tail probability
and a 95% normal confidence interval. The profile and gradient code is the one the predictive margins use. Source:
Cameron and Trivedi, *Microeconometrics*, chapter 14, and Greene, *Econometric Analysis*, chapter 17.

### Layout

Without `atmeans` the title is `Average marginal effects`; with it, `Conditional marginal effects`. The `Number of
obs` count sits flush right at column 78 with no padding. The `Model VCE:` line reads `OIM` or `Robust` (a clustered
fit also prints `Robust`). With `atmeans`, an `At:` block follows `dy/dx wrt:` and lists every regressor's sample mean
in model order, a factor as one line per level giving its sample share, each ending `(mean)`. A factor regressor's
table has one row per non-base level and the table ends with the line `Note: dy/dx for factor levels is the discrete
change from the base level.` The name column widens to the row label (24 characters at 10871675, line 1594).
The pinned witnesses are census log 10871675, lines 312–326 (robust, `atmeans`, factor), the further blocks at lines
367–1082, and lines 1594–1609 for the wider label.

After a `logit` whose perfect-prediction cut leaves a control `i.v` at level 0 in the sample, with its other level
shown as `(empty)`, the `At:` block lists that factor once by its bare name at `0`, with no `(mean)`, in model order
(10871675, line 1676; five such blocks in the log). The other means are taken over the rows the logit kept. Because
the factor's coefficient is 0 and its value at the profile is 0, the effect equals the one from the same fit without
the factor on the kept rows, and a unit test checks exactly that.

A control `i.v` that holds a single level in the estimation sample because of an `if v==#` filter is fitted as an
`(omitted)` column at that level. The `At:` block lists it the same way, by its bare name at its level, with no
`(mean)` (10871675, lines 4045, 4137, 4222 and 4307: two blocks at level 0 and two at level 1; the first also lists an
`(empty)` factor). Its coefficient and covariance are 0, so the effect equals the one from the same fit without the
factor, which a unit test checks at two levels.

### Supported results

The preceding estimate must be an unweighted `logit` with oim, robust or cluster covariance on the current dataset
with its original row order, and no regressor may have changed value in the estimation sample since the fit (margins
predicts from the data in memory; we keep only the fitted design, so a change stops with `Unsupported`). Each
requested variable must have its own main-effect term (continuous, or a factor) and appear in no interaction. Factor
controls can remain in the model. A list naming a factor may name only that factor.

With `post`, `e(cmd)` is `margins`. The stored coefficients and covariance are the effects and their joint
covariance, in request order, named `x` for a continuous regressor and `k.x` for a factor level. The estimation
sample and model diagnostics are absent from the posted results. Without `post`, the logit estimation record stays
active.

Stops with `Unsupported`: `dydx(*)`, `dydx(_all)` and wildcards; a factor regressor with three or more levels (no
log shows its `dy/dx wrt:` line); a factor named together with other variables; `i.x` naming a variable entered as
continuous; `c.x`; `at()`; `atmeans` when the model has interactions or time-series operators; a variable entered
both as a factor and as continuous under `atmeans`; a control factor holding one level in the estimation sample, except the `(empty)` and `(omitted)` forms above under `atmeans` (a
nonzero `(empty)` level, an interacted term, or the same model without `atmeans` still stop);
an explicit factor base that the sample does not hold; a row label over 32 characters; alternative covariance
for `margins` (`vce()`), elasticities and the other `margins` options.

### Verification

The open replication cases supply eight exact tables for the continuous slope (5T2U2K) and the twelve factor blocks
before `rwolf2` in EX9SDT's appendix, plus two more of its calls (after the `(empty)` form, 18 of the log's 29 `margins, dydx()` blocks that run are
strict matches; the replay then stops at `mlogit`). The unit tests read the hash-pinned
data and logs from the local cache, so the authors' files stay outside the source tree.

Three independent calculations:

* a scalar calculation in the unit tests (loops over rows, factor set to a level by hand, one coefficient at a time)
  agrees with the effects, standard errors and posted covariance to 10⁻¹² for oim, robust and cluster fits, with and
  without `atmeans`, for a binary factor, a four-level factor and continuous slopes;
* central differences of the mean predicted probability agree with the analytic continuous effects, Jacobian and
  posted covariance to absolute tolerance 10⁻⁷;
* statsmodels `Logit(...).get_margeff(at="overall" or "mean", dummy=True)`, given the engine's own coefficients and
  covariance, agrees on invented data, with the same coefficients and covariance in both. Largest absolute differences: 1.1 × 10⁻¹⁶
  for an effect and 2.3 × 10⁻¹⁷ for a standard error (18 statsmodels cases and two four-level-factor cases, 30
  comparisons; the four-level factor is checked against the scalar calculation instead, because statsmodels sets one
  indicator at a time). Only standard errors, not off-diagonal covariance, are compared with statsmodels.

## After a multinomial logit fit

`margins, dydx(x) atmeans [post]` supports one continuous additive regressor in a fitted model that can also
contain controls. The profile uses estimation-sample means for continuous regressors and proportions for
factor levels. At this profile, the effect on outcome \(k\) is
\(p_k(b_k - \sum_j p_j b_j)\), where \(p\) is the fitted outcome probability vector and \(b\) holds the slopes,
including zero for the base. The design profile stays fixed when differentiating the effects with respect to the
coefficients of every fitted column, including the controls and intercept. The delta covariance is \(G V G^T\)
using the fitted covariance in non-base
equation order, including covariance across equations. SEs, z statistics and 95% intervals use normal inference.

The open EX9SDT Main Paper replay supplies three continuous output witnesses, two with controls. The table displays every outcome,
including the base, in the same order as the prediction legend. A two-level factor still reports the discrete
probability change between the fitted levels. With `post`, both forms retain the effects and their joint
covariance internally. Generic readers require coefficient names that the transcript does not establish.

The invented fixed-fit test compares all 24 inference cells and all 16 covariance entries against a separately
written NumPy calculation. On the author fit, finite differences of the probabilities and their coefficient
sensitivity agreed with the reference analytic effects within 7e-14 and delta SEs within 4e-11. The fixture
also distinguishes the derivative at the mean from a forward unit change and an average derivative.
An invented robust fit with a continuous control and a factor control checks the effects against central
differences of the probabilities and the posted covariance against central differences over the fitted coefficients.
Removing the cross-equation covariance changes the resulting standard errors beyond the test tolerance.

The continuous form requires `atmeans`, one plain regressor and an unlabelled outcome with levels numbered
from 1 through K. It refuses a continuous target that also appears as a factor or in an interaction, and options
other than `atmeans` and `post`.

## After a linear fit: `margins, dydx(varlist) post`

After `regress` (plain, robust or cluster covariance) or `xtreg, fe vce(cluster v)`, `margins, dydx(varlist) post` stores
the coefficient of each named regressor and its covariance. A linear prediction has the constant slope b_x, so there is
no averaging and no delta method: the effect is b_x and the covariance is the matching block of the fit's `e(V)`.
`e(b)`, `e(V)` and `e(N)` are posted with one column per requested variable, so `eststo` and `esttab` can print them.

Built only for the quiet form (`quietly margins`, `eststo m1: quietly margins`, `quietly eststo m1: margins`): the
author logs that run this additive `post` form print nothing, so its printed table is refused.
Refused too: no `post`, `atmeans`, weights, a regressor that is a factor (`i.x`), in an interaction, omitted from the fit
or absent from it, repeated names, an `if` or `in`, and any change to the data in memory since the fit (the fit's
design is rebuilt and compared). After `xtreg, re` it stops: the random-effects estimator has no pinned `margins` form.

A name in `dydx()` is looked up among the model's variables first, then as an abbreviation of exactly one of them. In
H0TT9U the dataset holds a variable whose name is the stem of a fitted regressor and that is in no model; naming the stem
reports the fitted regressor, and the author's `esttab` labels the row so. A word that abbreviates two model
variables is refused. The check against an independent scalar calculation is trivial (the posted numbers are the
fit's own entries) and is made in `tests/unit/test_xtreg_fe.py`.

## Binary factor effects after `regress`

`margins, dydx(group) at(stratum=(...))` uses a stored unweighted `regress` fit with plain, robust or cluster
covariance. `group` must be an unlabelled binary factor with a main effect and one interaction with the factor
`stratum`. The `at()` list selects distinct levels observed in the estimation sample, in the supplied order.

At each profile the contrast is the design at the fitted nonbase level minus the design at the fitted base level.
This gives the whole change between levels even if their numeric codes are more than one unit apart. Only the main
effect and interaction columns for the changed factor contribute. With the contrasts as rows of `G`, the effects
are `G b` and their joint covariance is `G V G'` from the stored fit. The table uses the fit's residual degrees
of freedom for the t tests and 95% limits. The command leaves the fit in `e()` and returns `r(b)`, `r(V)` and
`r(table)` in profile order. It refuses a stale fit sample, a contrast that changes an omitted regressor, and
unusable covariance or degrees of freedom.

The deposited QQGCLX main analysis pins the six estimates and intervals for Figure 2. An invented saturated
clustered design checks the effects and joint covariance independently from paired cell means within clusters.

`margins, dydx(group) over(stratum)` uses the same contrast for each level of `stratum` in the estimation sample,
in numeric order. Here `stratum` also needs a main effect in the fit, its levels must be unlabelled, and the fit
must have no omitted regressors. The changed factor enters only through its main effect and its interaction
with `stratum`, so its design contrast is constant within each stratum. That makes its within-stratum mean the
same contrast used for a fixed profile. All strata use the original fit, including its cross-stratum covariance
and degrees of freedom. The command returns the fitted strata in `r()` with the estimate table.

The [QQGCLX replication log](https://doi.org/10.7910/DVN/QQGCLX) witnesses the eight numeric rows for Figure 3
(main analysis line 158). The paired-cell fixture also checks that a group outside the estimation sample is
excluded and that the table uses actual group levels.
