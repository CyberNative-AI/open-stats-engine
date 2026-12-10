# Estimator record: `reghdfe` (linear regression absorbing several fixed effects)

Status 2026-11-24. `reghdfe` is a community command (Sergio Correia,
MIT licence), not a StataCorp program. No `.ado`/`.mata` source of it was read; the method comes from the
papers below and the output layout from published logs (clean-room rule 4).

## What is implemented

`reghdfe depvar indepvars [if] [in], absorb(v1 v2 [v3 ...]) cluster(c) | vce(cluster c)`, two or more
plain absorbed variables (numeric or string), one-way clustering, factor variables `i.` `c.` `ib#.` and `##`.
One lone `c.x#i.g` or `i.g#c.x` is supported when neither variable occurs in another term, the factor is
unlabelled, and the continuous variable is constant within an absorbed effect on the estimation sample.

`allbaselevels` displays the reference level of each main-effect factor in sorted level order, with `0 (base)`.
The two HNPXO1 Figure 4 models establish the base-row layout, including how a long value label is abbreviated.
The option requires a model without factor interactions. Base rows affect only the printed table.

Refused with `not implemented` (no log pins them yet): one absorbed variable, unadjusted or `vce(robust)`
standard errors, other multi-way clustering configurations, other weight forms, `absorb()` with interactions or saved FEs, other lone
interactions, other collinearity among regressors, a continuous regressor or single interaction column
collinear with the fixed effects, factor-level labels longer than 11 characters.

### Lone slope interaction

The [HNPXO1 replication package](https://doi.org/10.7910/DVN/HNPXO1) pins this case in Table 4 models 1
and 2. A lone interaction creates one `x * (g == level)` column for every observed level, including the
lowest. Their sum is `x`. In these models `x` is constant within firm, so the sum lies in the absorbed
firm effects. The engine checks that identity on the final estimation sample, partials every column,
then omits the highest level before fitting. The stored coefficient and covariance entries for the
omitted level are zero. A remaining rank deficiency still stops execution.

## Algorithm and sources

| Step | What we do | Source |
|---|---|---|
| Sample | complete cases on depvar, regressors, absorbed and cluster variables, then `if`/`in` | |
| Singletons | drop observations alone in any FE group, repeat until none | Correia (2015), *Singletons, cluster-robust standard errors and fixed effects: a bad mix* |
| Partialling | symmetric Kaczmarz sweep (demean FE 1..G, then G-1..1) as the operator T; conjugate gradient on (I - T)x = (I - T)y, all columns at once | Correia (2017), *Linear models with high-dimensional fixed effects: an efficient and feasible estimator*; Hernández-Ramos, Escalante and Raydan (2011) |
| Stopping | sqrt(alpha_k ‖r_k‖² / remaining_k) <= 1e-8 for every column, remaining_0 = y'y (raw), remaining_k = remaining_{k-1} - alpha_k ‖r_k‖² | Hestenes and Stiefel (1952) error estimate |
| Collinear with FEs | partialled sum of squares / centred sum of squares < 1e-9: coefficient omitted, note printed | |
| Coefficients | OLS on partialled data; constant = mean(y) - mean(X)b | Frisch-Waugh-Lovell |
| VCE | CR1 sandwich on [partialled X + mean(X), 1], scale (N-1)/(N-K) · G/(G-1) | Cameron and Miller (2015) |
| t, CI, F | t with G-1 df; Wald F on the slopes with (k, G-1) df | |
| Redundant FE levels | connected components of the bipartite graph of two FEs | Abowd, Creecy and Kramarz (2002) |

### Degrees of freedom (learned from HNPXO1 logs, four cluster choices)

- An FE whose every group lies in one cluster is **nested**: all its levels redundant, marked `*`.
- Among the rest, in order: the first gives up 1 level if any FE was nested, else 0; the second gives up its
  connected-component count with the first (exact); later ones the largest count against any earlier
  non-nested FE, marked `?` (lower bound).
- K for the VCE scale = sum of Num. Coefs + k + (1 if any FE nested). Without nesting the constant lives in
  the first FE and is not counted again.
- Root MSE and adjusted R² use N - k - sum(Num. Coefs) - sum(levels of nested FEs).

## Independent checks and the largest differences seen

| Check | Result |
|---|---|
| Authors' published output, HNPXO1 `02_table2_baseline` (4 models, cluster id) | every printed digit matches (coefficients, SEs, t, p, CIs, F, R², within R², adj. R², Root MSE, DoF table, singleton and iteration counts) |
| Authors' published output, HNPXO1 `04_table4_robustness` (models 1 and 2, lone slope) | all 32 fitted year coefficients match the printed values, with 2014 omitted in both models. Model 1's 1999 lower confidence bound differs by 1e-7, within the harness tolerance. |
| HNPXO1 `05_table5_clustering` blocks with cluster countycode (nothing nested), citycode (two nested), industrycode (second FE nested), run from a scratch driver | every printed digit matches; these three fixed the no-nesting constant rule (the alternative missed SEs in the 5th digit) |
| HNPXO1 open set, 17 cases | every `reghdfe` block the engine ran matched; 0 WRONG |
| Iteration counts | all four printed counts in table 2 match; the stopping rule was chosen on models 1 and 4 and then predicted models 2 and 3 |
| Explicit dummy-matrix least squares (`tests/unit/test_reghdfe.py`, no partialling code shared) | slopes within 1e-6; cluster SEs within 1e-6 relative |
| Separately coded R `stats` 4.6.1 fit with explicit dummies for both FEs (`lm` QR; CR1 built from per-observation influence rows), one generated 480-row frame (A 8 levels crossed with B 5 levels, seed 26631), 2026-11-24 | 12 clusters crossing A and B: slopes 7.8e-16 absolute, SEs 4.2e-15 relative, df and Root MSE agree. A nested in 4 clusters: slopes, df and Root MSE agree; all 9 covariance entries differ by the one factor 474/473 (to 2e-15), which is the K in (N-1)/(N-K): the R script used K = 6, this record's rule above gives K = 7. With the R covariance rescaled to K = 7 after the run (post-hoc), SEs agree to 8.8e-16 relative. R has no `reghdfe` count, so this check cannot confirm the +1 for a nested FE; the `05_table5_clustering` citycode and industrycode blocks above remain the evidence for it. |
| statsmodels / R fixest | **NOT RUN**: neither is in the engine environment; not yet installed. Next check. |

Known limits: the redundancy rule for three or more non-nested FEs is a lower bound by construction (as the
logs mark it); the iteration count depends on floating-point order and could differ by one on other data.
If a held-out case shows that, the count is the first thing to look at.

## Two-way clustered covariance

Plain cluster pairs use `cluster(c d)` or `vce(cluster c d)` with two plain absorbed variables.
An absorbed effect nested in either cluster dimension is redundant for the covariance adjustment.
Weights, omitted slopes and `allbaselevels` are outside this layout. The two-way command prints
a table only when the raw covariance needs clipping and the repaired slope block is rank deficient.
The available two-way tables both use a missing joint F. A positive-semidefinite raw covariance
or a full-rank repaired slope block raises Unsupported.

The [UYWSDC replication package](https://doi.org/10.7910/DVN/UYWSDC) gives two tables with nine slopes
and 1,069 observations at do-file lines 110 and 381. Both have 57 and 42 cluster groups and use 41
reference degrees of freedom for t intervals and tests. The [command author's FAQ](https://www.scorreia.com/software/reghdfe/faq.html)
explains the nested-FE degrees-of-freedom rule.

1. Form the three score products on `[partialled X + mean(X), 1]`. Add the products for the two
   cluster dimensions and subtract the product for their intersections, as described by
   [Cameron, Gelbach and Miller](https://doi.org/10.1198/jbes.2010.07136), §2.3.
2. Apply one factor `(N−1)/(N−K) · G/(G−1)` to the sandwich, with `G = min(G₁, G₂)`.
   Both published fits count the nine slopes and the constant in `K = 10`. Their two absorbed
   effects are both nested.
3. Scale the slope coefficients by the sample standard deviations of their original columns
   on the estimation sample, using divisor `N−1`. Keep the reported intercept's origin and scale.
   Set the negative eigenvalues of the resulting joint covariance to zero and undo the scaling.
   The repaired slope block has rank eight in each fit. The engine reports the witnessed missing F
   when the rank falls below the number of tested slopes.

A separate QR calculation verified the raw covariance in both the full dummy model and the
estimable coefficient basis. With original sample standard deviations and the common minimum-cluster
factor, all 20 standard errors round to the authors' printed values. The largest absolute deviations
before rounding are 4.8e-7 and 2.3e-6. Using population standard deviations rounds to only 7/10 and
9/10 of those values. Clipping in unscaled reported coefficient coordinates with the same factor
misses by up to 0.139 and 0.143. Clipping before projecting out the fixed-effect coefficients and
using a separate cluster count correction for each component also fail to match both tables.

Known limit: release layout. Both two-way witnesses come from an older release, so the two-way
table prints that release's capitalised cluster note and coefficient-table widths, while the one-way
table prints the newer form. Public logs print two-way cluster notes in both forms (counted 11-26 over
the census logs for every command: 219 newer-form lines in 16 logs, 136 older-form lines in 4 logs).
A newer-release two-way table will therefore differ in layout, not in numbers. Pinning the newer form
needs an open-listed newer-release witness; until then this is a known layout difference.

The synthetic test fits an explicit dummy model and aggregates observation pairs that share either
cluster. It uses an SVD to repair the covariance and checks the full result against the command.

## Analytic weights with one-way clustering

The [HNPXO1 Table 8 replication](https://doi.org/10.7910/DVN/HNPXO1) uses a
numeric weight variable with three distinct absorbed variables and clustering
on the first. This form accepts analytic weights and the corresponding factor
terms, including a binary factor whose main effect is absorbed while its
interaction with a continuous regressor remains estimable.

Missing and zero weights leave the sample before recursive singleton removal.
The remaining weights are scaled to mean one. In square-root-weight
coordinates each FE projection subtracts the weighted group mean. The slopes
come from least squares on the projected columns. The intercept uses the
original weighted means. The cluster score uses the analytic weight in each
observation's residual contribution. The existing CR1 scale counts the slope
parameters, the constant and the absorbed degrees of freedom displayed in
the FE table. Cluster-nested effects contribute zero to this scale. The
algorithm counts FE redundancies by group connectivity as above. R² and Root
MSE use weighted sums of squares.

On the synthetic panel in `tests/unit/test_reghdfe_weights.py`, an independent
dense-dummy WLS fit with CR1 gives maximum absolute differences of
2.7e-15 in coefficients and 7.0e-16 in standard
errors, including the intercept. The dense fit uses a pseudoinverse of the
explicit design and a separate cluster-score calculation. A second fixture
checks the within slope against integer row duplication. Tests also cover
weight scale invariance, sample selection and unwitnessed forms that refuse.

A separately authored explicit-dummy QR check used 24 invented observations
and eight clusters. The maximum coefficient, covariance and standard-error
differences were 3.3e-11, 6.9e-12 and 1.8e-11. Multiplying the weights by
seven preserved those differences. The dense design's rank is 18, while the
cluster correction counts 11 parameters. The check distinguishes this
correction from one based on the dense rank.

## Component CR1 with `clus_nway`

Stored results. `e(r2_a)` is `1 - (RSS/TSS) * (N-1) / (N-k-absorbed)`, with TSS centered
on the estimation sample and three candidate absorbed counts: the unclustered pairwise
count, the second-axis count and the intersection count. It is stored only when all three
give the same residual df; otherwise the fit still prints and a read of `e(r2_a)` refuses.
The first-axis count is not a candidate: in Table 5 it treats the nested firm effect as
redundant, and the deposited footers print the shared value instead. All three candidates
give 21,278 on reg1–reg4, consistent with the four deposited four-decimal footers
(HNPXO1 v1.0, file 14443855). The wrapper's own list of stored results is not witnessed
beyond that, so `e(b)`, `e(V)`, `e(N)`, `e(df_r)`, `e(df_m)`, `e(N_clust)`, `e(clustvar)`,
`e(depvar)`, `e(cmd)` and `e(sample)` read and every other `e()` name refuses instead of
reading as missing. `e(_fullnames)` lists base levels as native `reghdfe` does, which the
CSV writer needs.

The two-variable form `clus_nway reghdfe y x [if], absorb(...) vce(cluster A B)` uses
the fit and nested-effect count described above. It runs after complete-case filtering and
recursive singleton removal. Weighted fits and other wrapper options are outside this form.

1. Partial out the fixed effects once, using a projection tolerance of `1e-12` for the
   wrapper. Build scores on `[partialled X + mean(X), 1]` and aggregate separately by
   A, B and the observed pairs of A and B.
2. Form a one-way CR1 sandwich for each partition using its own cluster count G and
   the K from the one-way nesting rule for that partition. Multiply each sandwich by
   `G/(G−1) · (N−1)/(N−K)`.
3. Use inclusion–exclusion, `V_A + V_B − V_AB`, and set negative eigenvalues to zero in
   reported coefficient units. Use `min(G_A, G_B) − 1` degrees of freedom for t tests and
   95% intervals. The native two-way command above uses a common CR1 factor and the
   scaled coefficient basis described in its own section.

The warning and table layout come from the [HNPXO1 replication deposit](https://doi.org/10.7910/DVN/HNPXO1),
Table 5, log file 14443909 at lines 27, 110, 193 and 276. The wrapper refuses an already
positive semidefinite covariance and cases with at least 42 clusters in both dimensions.
The observed wrapper uses the internal cluster label `__000006`. Omitted coefficients
are zero, with t equal to zero and p equal to one. Their SE and interval cells show the
engine's own eigen-reconstruction residue in scientific notation when nonzero.
Matching rules §7 describes the headline comparison for those cells.

An independent fit using a sparse fixed-effect dummy matrix and SciPy LSMR established
the component rule against these four blocks. Every fit uses the same observation count (the `Number of obs` line of each block) and
component K values of 594, 5,545 and 5,545. The tests also compare the wrapper's full
covariance to an explicit dummy fit and pairwise scores on a synthetic panel.

| Model | Clusters A / B / A×B | t df | Estimable printed cells reproduced |
|---|---:|---:|---:|
| reg1 | 4,956 / 11 / 6,317 | 10 | 42 / 42 |
| reg2 | 4,956 / 11 / 6,317 | 10 | 42 / 42 |
| reg3 | 4,956 / 6 / 5,780 | 5 | 42 / 42 |
| reg4 | 4,956 / 6 / 5,780 | 5 | 41 / 42 |

In reg4, the State-owned upper 95% bound at log line 319 prints one unit lower in its
last digit in the engine than in the deposit (the values are in
`tests/unit/logderived/test_clus_nway_logs.py`). Holding the estimated coefficient fixed,
the published bound requires an SE at least `6.2e-10` above the independent fit's
SE, about `7e-9` relative. The cause is unestablished. The exact comparison test
marks that cell as a strict expected failure. The open scorer records a one-unit
last-digit approximation under §2.
