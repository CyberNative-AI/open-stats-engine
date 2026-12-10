# logit (binary logistic regression, maximum likelihood; default, robust and one-way clustered covariance)

Engine: `engine/ose/commands/logit.py`; z variant of the table in `engine/ose/table.py` (`print_table(..., stat="z")`).
Tests: `tests/unit/test_logit.py`. Real-data evidence: open-list package 5T2U2K, authors' `Replication.log`
(file 7240176, linesize 99; 8 `logit` blocks, 8 distinct models) and `Replication_Appendix.log` (file 7240177;
28 `logit` blocks, 26 distinct models, plus 2 blocks from another command that fits a logit inside it).
Counts of what was replayed and what matched are under "Checks and differences".

## What is built (2026-11-25)

`logit y x1 x2 i.f c.a#c.b [if] [in]` with factor variables through `fvars.py` (a lone product of two continuous variables adds one column): iteration log, header, z table,
stored `e(N) e(ll) e(ll_0) e(r2_p) e(chi2) e(p) e(df_m) e(rank) e(converged) e(ic) e(b) e(V)` and `e(sample)`
(1 on the rows the fit used after applying `if` and `in`, excluding missing values and removing rows identified by
perfect-prediction notes, 0 elsewhere,
Unsupported once rows are dropped, added or reordered, or another dataset is loaded).
`logit y x ..., cl(v)` (also `cluster(v)`, `vce(cluster v)`, `robust cl(v)`) and `nolog`: see "Clustered covariance" below.
`logit y x ..., robust` and `vce(robust)` without a cluster variable: see "Robust without a cluster variable" below.
Everything else raises Unsupported, exit 2: other `vce()` types, weights, `or`, `offset()`, `constraints()`, `noconstant`, `level()`, collinear regressors,
an outcome other than 0 and 1, perfect predictors outside the forms supported below, coefficients above 20 in
absolute value, fitted probabilities within 1e-5 of 0 or 1, non-convergence, and a log likelihood of 1e5 or more
in absolute value.

## Algorithm and sources

- Model: P(y=1|x) = 1/(1+exp(-xb)); log likelihood Σ y·xb − log(1+exp(xb)) (Greene, *Econometric Analysis*,
  ch. 17; Cameron & Trivedi, *Microeconometrics*, ch. 14). Constant is the last column.
- Starting values: slopes 0 and constant log(ȳ/(1−ȳ)). Iteration 0 is that log likelihood, which is also
  `e(ll_0)` (the authors' `LR chi2` and `Pseudo R2` agree with it to the digits printed).
- Direction: d = (X'WX)⁻¹X'(y−p), W = diag(p(1−p)), i.e. Newton–Raphson, the same step as IRLS.
- Convergence (shared with `xtpoisson`, `engine/ose/ml.py`, since 2026-11-25): stop after the first iteration where
  the log likelihood moved by less than 1e-7 of its previous value (relative) **and** g′H⁻¹g at the new point, with
  H the information, is below 1e-5. That iteration is printed. A move that small usually does not reach the
  printed digits, so in most blocks the last two iteration lines show the same value. When the final move is close
  to the limit it shows in the last printed digit: in the authors' logs the last value changes in 1 of the 8
  primary blocks and 2 of the 28 appendix `logit` blocks, with final moves of 1.9e-8 to 3.5e-8 relative. All three
  are among the blocks the engine reproduces line for line. In every one of the 36 blocks, the printed values put
  the last move below 1e-7 and the move before it at or above 1e-7. The gradient test was added from 51WMNS
  (`xtpoisson, fe`): in five of its 41 traces iteration 11 moves 8.8e-8 relative with g′H⁻¹g = 1.3e-5,
  and the authors print one more iteration, where g′H⁻¹g = 3.9e-6. The logs bracket the threshold in
  (3.9e-6, 1.3e-5]; 1e-5 is a round value in that bracket, not pinned more finely.
- Covariance: V = (X'WX)⁻¹ at the final b. z = b/se, P>|z| from the normal tail, interval b ± 1.959964·se.
- LR chi2(k) = 2(ll − ll_0), k = number of non-constant columns; Prob > chi2 from the χ² tail with k df;
  Pseudo R2 = 1 − ll/ll_0. Distributions from SciPy (`stats.norm`, `stats.chi2`).

### Step rule: three were tried

| Rule | What it does | Authors' iteration logs reproduced |
|---|---|---|
| 1. Plain Newton | full step s = 1; halve s if the log likelihood falls | 4 of 8 in `Replication.log` |
| 2. Newton with 1/8 expansion (built until 2026-11-25) | s = 1; if the log likelihood falls, halve; otherwise keep adding 1/8 to s while it still rises | 8 of 8 in `Replication.log`; 20 of the 20 replayed appendix blocks; 33 of 41 51WMNS `xtpoisson, fe` traces |
| 3. Newton with doubling expansion (built, `engine/ose/ml.py`) | s = 1; if the log likelihood falls, halve; otherwise try s + 1/8, then + 1/4, + 1/2, …, keeping each while it still rises | 8 of 8 in `Replication.log`; 41 of 41 51WMNS traces with the gradient stop above; AIZHJO 54 printed blocks identical, 0 different (the two that differed under rule 2 now match); the EX9SDT robust replay unchanged. The 20 appendix blocks were not replayed again alone (NOT RUN); the open rescore covers the ones a scored run reaches |

Rule 1 misses 4 of the 8 iteration logs, in the third to fifth significant digit of iterations 1 to 3, with
coefficients and tables identical under both rules. The authors' first step on the one-regressor model of the
first outcome lies on the Newton direction at 1.375 times its length (found by solving for the step that gives
their iteration 1; continuing Newton from there reproduces their iteration 2 to all printed digits), and on the
second outcome at 1.125 (their value equals the maximum along the direction). Rules 2 and 3 agree on every
5T2U2K step. They part on 51WMNS (solved 2026-11-25 by the same step-length scan): the authors' steps
there are 1.125, 1.375 and 1.875 only, never 1.25, 1.5 or 1.625. On one block the value at 1.25 is higher than at
1.125, and the authors take 1.125. The reachable lengths 1 + (2ᵏ − 1)/8 are exactly the doubling increments. This
is an empirical rule fitted to logs from three packages: the decimal digits are identical, the vendor's search is
not known beyond what the digits show, and a log with a different step pattern may need a fourth rule. The digits
per model are not reprinted here: they are compared against the fetched log (authors' log text is not
redistributed).

## Layout learned from the logs

- `Iteration k:   log likelihood = ` then the value right-aligned in 10 columns in the automatic 9-significant-digit
  form (`-123.45678`, `  -123.456` when trailing zeros drop), two trailing spaces; a blank line before and after the block.
- Header: `Logistic regression` in a 56-column left block; `Number of obs =` with a 6-wide value (thousands separators);
  `LR chi2(k)` 2 decimals, `Prob > chi2` 4, `Pseudo R2` 4; `Log likelihood = ` (same format as the iterations) in
  the left block of the fourth line.
- Table: `Coefficient  Std. err.      z    P>|z|     [95% conf. interval]`, capital-S `Std. err.`, no VCE row, same widths
  as the t table (shared `table.py`).
- The name column widens for a 13-character dependent variable when every row label is shorter
  (79-column table in 5T2U2K). A 28-character dependent variable in the same package does not widen it: it is
  abbreviated to the row width. Only 13 is witnessed.
  `name_width` got a `depvar` argument; `regress` passes it too, so its clustered note stays aligned with the table.

## Checks and differences

| Check | Result |
|---|---|
| Authors' 8 blocks of `Replication.log` on `Data_Officers_replication.dta`, line by line | 8 of 8 identical (replay script; `tests/unit/test_logit.py::test_authors_eight_logit_blocks_are_identical` repeats it when the cache is present) |
| `Replication_Appendix.log`, 28 `logit` blocks (26 distinct models), each replayed alone on the same file (2026-11-25) | 20 identical. The other 8 do not run alone: 4 are restricted to a marker variable the do-file generates from `e(sample)` of an earlier fit, and 4 use samples narrowed by earlier recodes in the do-file. Traced 2026-11-25: with the do-file's earlier steps applied to our own parse of the data file, all 28 samples have the authors' printed N. For 5 of the 8 (the 4 marker blocks and 1 recode block), the engine, given the same earlier steps as our own commands, prints output that matches the authors' when blank lines and trailing spaces are ignored, and the rows it used, active and stored, equal the parser's rows one for one. For the other 3 recode blocks only N was compared. The authors' logs print counts, not rows, so their row sets are inferred from the do-file. The scored run of the appendix do-file stops earlier, at an unsupported command, so a full scored run that reaches these blocks is NOT RUN. The 2 blocks from another command that fits a logit inside it were not replayed |
| IRLS written independently (weighted `lstsq` per iteration, 200 iterations) on the 8 real models | largest difference: b 4.4e-7 (the engine stops at the 1e-7 relative tolerance, as the authors' log does; IRLS is run to machine precision), V 1.9e-8, ll 2.7e-12. On the synthetic unit-test data b agrees to 1e-8, V to 1e-9 |
| Closed form ll_0 = N(ȳ ln ȳ + (1−ȳ) ln(1−ȳ)) | agrees to 1e-9 in the unit test |
| Separately coded R `stats` 4.6.1 fit (`glm`, binomial, epsilon 1e-12), one generated 2,000-row frame (seed 26665), 2026-11-25: three continuous regressors; one regressor scaled ×100 and one centred at 50, with a rare outcome (ȳ ≈ 0.1); N = 120; continuous regressors plus a 3-level factor | 4 of 4 pass at the check's tolerances (b 1e-4 of its se, se 1e-5 relative, V 2e-5 of se_i·se_j, ll 1e-10 relative). Largest differences: b 9.8e-10 of its se, se 1.3e-10 relative, V 2.6e-10 of se_i·se_j, ll 1.2e-16 relative. N, df_m, names and order, ll_0 and convergence agree. Under the rule as first written, 1 model passed and 3 were inconclusive: the check that R's covariance equals (X'WX)⁻¹ at R's final b failed its 1e-10 bound, because `glm` computes its covariance from weights one iteration behind its final b. The bound was never derived for that, and no engine value was involved. The rule was amended to refit R from its own converged b, and the same frame was rerun; both runs are kept. Not tested: clustered covariance (checked by the hand-written sandwich and the AIZHJO digits, below), robust without a cluster variable, perfect prediction, non-convergence (the last three Unsupported here). One generated frame only; only R `stats` ran |
| statsmodels `Logit` | **NOT RUN**: statsmodels is not in the engine environment yet. R `glm` (row above) is the second implementation |
| Open set (`harness/run.py --set open`), rules 2026-11-24.5, wording table `37892d2eb156`, 21 cases in 5 packages, 1,551 commands | 519 → 521 matched (0.3346 → 0.3359): open-set runs generated 2026-11-25 04:32:06 UTC (before `logit`) and 05:06:13 UTC (after). The only case that changed is 5T2U2K (its first `logit` now matches; it then stops at `margins`, Unsupported). Both runs also counted the same 3 `WRONG` tempfile `save` blocks in two other cases; those are fixed separately (matching rules .6 and the `save` notes) |

What the checks cannot catch: the IRLS, R `glm` and the engine all fit one model (the logit likelihood), so a
misreading of Stata's header definitions or of its iteration log would pass both. R `glm` checks the arithmetic
on continuous regressors, other scales, a small N and a factor term, beyond the one data file. The header and the
iteration-log digits are checked only against the authors' logs of that one file: 28 blocks replayed identically
(8 primary, 20 appendix), and 5 more appendix blocks that match when blank lines and trailing spaces are ignored,
once the do-file's earlier steps have run.

## Clustered covariance

Evidence: open-list package AIZHJO, the authors' `under-god-replication-output.log` (file 6477795: 156 `logit`
commands with `cluster()` (124 print a table, 32 are `quietly`), all on one 1,378- or 1,440-row dataset, file 6477806) and the do-file it ran (file 6477797).
The do-file does not load its data and wraps most logits in a third-party command (`asdoc`), so the open case
(`dv-AIZHJO-under-god-replication-codes`, `initial_dataset`) stops at its first line and scores 0 commands until a
wrapper for `asdoc` exists; the blocks are replayed one by one instead (private test in `tests/unit/logderived/`).

- Covariance: V = c · A⁻¹ (Σ_g s_g s_g') A⁻¹ with A = X'WX at the converged b, W = diag(p(1−p)), s_g = Σ_{i in g}
  x_i(y_i − p_i) (the sum of the scores of the cluster), c = G/(G−1), G = number of clusters in the estimation
  sample. The cluster variable is part of the sample: a row with it missing is dropped. Sources: Cameron & Trivedi,
  *Microeconometrics*, ch. 5 and 14; Greene ch. 14 and 17.
- Small-sample factor: three candidates (G/(G−1), N/(N−1), none) were run on the first block (1,378 obs, 106
  clusters, 23 slopes). G/(G−1) reproduces every printed digit of the block (standard errors, z, intervals, Wald
  chi2, p); N/(N−1) and none move the standard errors in the third significant digit and the Wald chi2 by about
  0.9%. All 38 printed blocks agree with G/(G−1). The stop rule (no factor of the three reproduces two models) was
  not triggered. The three candidates' digits and the authors' are in the private
  `tests/unit/logderived/logit_cluster_factor.md` (never exported). Not G/(G−1)·(N−1)/(N−k), the regress factor.
  `robust` without `cluster()` is not in this package: see the next section.
- Header: `Wald chi2(k)` with k = number of slopes; the statistic is b'V⁻¹b over the slopes with the clustered V;
  `Prob > chi2` from the χ² tail; `Log pseudolikelihood =` (and `log pseudolikelihood =` in the iteration lines);
  `Pseudo R2` = 1 − ll/ll₀ with the ordinary likelihood. The statistic needs at least as many clusters as
  parameters; fewer raises Unsupported (the log has no such block).
- Cluster note: `(Std. err. adjusted for G clusters in <var>)`, right-aligned to the table width, as `regress`.
- Table: the z table with the title row `Robust` and lower-case `std. err.` (same widths).
- `nolog`: no iteration lines and no blank line after them.
- Iteration label: `Iteration 10:  log ...` (label left-justified in 14, one space): the unit test pins it. One-digit
  iterations are unchanged.
- Stored: `e(V)` the sandwich, `e(N_clust)`, `e(clustvar)`, `e(vcetype)` = Robust, `e(chi2type)` = Wald, `e(vce)` = cluster.

### Release wording (the engine prints the newest wording the open set has seen)

The authors' Stata is older than the one that printed 5T2U2K: `Coef.`, `Std. Err.`, `[95% Conf. Interval]`,
`(Std. Err. adjusted for …)` and a wider header (`Number of obs     =      1,378`). The headline comparison (token match)
ignores the spacing; the wording needs two rewrites in the shared wording table that the held-out owner keeps
(this builder may not edit it): a z-table title row like the existing `coef-table-titles-t`, and a label-only entry
for the cluster note. Proposed entries and their evidence (AIZHJO against 5T2U2K and 9N6PBH, equal numeric tokens)
are in the hand-back. Until they are in the table, every AIZHJO block scores `WRONG` on those two lines and strict
layout counts the header spacing as a miss.

### Completely determined observations (refused)

Many AIZHJO blocks (rare-outcome models) end with `Note: N failures and 0 successes completely determined.`
The engine cannot print that count: the count follows from Stata's own rule, which a threshold on the fitted
probability does not reproduce exactly (the expected count lies between the counts at 1e-7 and 1e-8 on the first
such model), and the last printed digits of those models also differ (b and the standard errors in the seventh
digit, the Wald statistic by about 1% when a coefficient is far along a flat direction): the engine's step rule
stops expanding at a different point from the authors' on these models (in iteration 2 of one, the authors' step is
1.875 times the Newton direction and ours 2.125; digits in the private note). So the command is refused when any fitted probability is within 1e-5 of
0 or 1: of the 156 replayed commands, every one with the note has at least 33 such observations and
every one without it has none (the largest count without it, at 1e-4, is 2). Applies to the default covariance too.

## Robust without a cluster variable

Evidence: open-list package EX9SDT, the authors' two logs (34 `logit` commands, all `, robust`: 12 in the main log,
22 in the appendix log), one dataset (Data_Clean), CC0 1.0. The do-files stop at `vioplot` long before the
first `logit`, so each command is replayed alone on the dataset with the do-file's `glo` lines defined (private test
`tests/unit/logderived/test_logit_robust_logs.py`; the digits are in `logit_robust_factor.md`, never exported).

- Covariance: the clustered sandwich above with every row its own cluster (code = row index, G = N):
  V = N/(N−1) · A⁻¹(Σᵢ sᵢsᵢ′)A⁻¹ with sᵢ = xᵢ(yᵢ−pᵢ). Code path: `sandwich()` with `codes = arange(N)`.
- Small-sample factor, from the authors' digits: three candidates were run (N/(N−1); G/(G−1) with G = N, which is the
  same number; none), plus N/(N−k) for reference. N/(N−1) reproduces every printed standard error, z, interval and
  Wald chi2 of the 26 blocks the engine prints, on all four models checked digit by digit; none and N/(N−k) move the
  first coefficient's standard error in the fourth significant digit. The stop rule (no candidate reproduces two models)
  was not triggered.
- Header, table and the iteration lines: as for clustered covariance (`Wald chi2(k)`, `Log pseudolikelihood`,
  title row `Robust`), with no cluster note. Stored: `e(V)`, `e(vce)` = robust, `e(vcetype)` = Robust,
  `e(chi2type)` = Wald; no `e(N_clust)` and no `e(clustvar)` (no later `use` in the log shows them).
- Release wording: the authors' release prints the iteration lines as `Iteration 0:  Log pseudolikelihood = …`
  (capital L, two spaces); the engine prints the older `log` of 5T2U2K and AIZHJO. A wording-table entry is proposed
  in the hand-back; the engine is not changed for it. The table title row and the table header are already
  the newest wording (`std. err.`).
- New refusal found by the replay: `i.v` where the estimation sample holds one level of `v`, or does not hold the
  level that is the lowest in the data (`if Democrat==1`). Stata keeps the data's base level, omits the other level and
  prints `note: … omitted because of collinearity`; the engine's lowest-in-sample rule would have fitted a different
  model and printed it. Four blocks of the appendix log have this shape (two of them also print perfect-prediction notes);
  they were refused with Unsupported until the omitted-level layout was built (see "Factor levels and a sole level").
  Other estimators still refuse a sole level (`fvars.refuse_one_level`).

## Checks and differences, clustered covariance

| Check | Result |
|---|---|
| Hand-written sandwich (dict of row lists, loops, no code shared) on synthetic data, 5 spellings | V to 1e-5 relative, Wald chi2 to 1e-4, `e(N_clust)`, `e(vce)` |
| AIZHJO log, 156 `logit` commands with `cluster()`, each replayed alone on the dataset (2026-11-25, before `c.a#c.b`) | 124 print a table: 38 identical to the authors' block (headline comparison; 0 printed block differs), 86 refused with Unsupported (44 interaction without its main effects, 36 completely determined, 4 perfect predictor, 2 `i.f##(…)` grouping). 32 `quietly`: 10 run clean, 22 refused (10 completely determined, 10 two-continuous interaction, 2 grouping) |
| Open set (`harness/run.py --set open`, rules 2026-11-24.13) | no existing case changed (26 cases, per-case summaries equal before and after). The new case adds 229 commands and 0 matches, so the pooled score moves 636/2020 = 0.3149 → 636/2249 = 0.2828: a denominator effect (the case stops at `asdoc`) |
| Same replay after standalone continuous products `c.a#c.b` (2026-11-25) | 124 print a table: 51 identical, **2 printed with different last digits** (below), 71 refused. The 44 product commands: 13 identical, 2 differ, 29 refused for the reasons already listed (most: completely determined). Each product fit gives the same b, V and sample as the same model with a generated product column (unit test, 1e-12) |

What the checks cannot catch: the hand-written sandwich and the engine share the formula, so a misreading of what
Stata calls a cluster-robust Wald test would pass the unit test; the authors' digits catch it, but all on one
dataset and all with one cluster variable. A different cluster structure with very few clusters is not witnessed.

### Last-digit differences closed (2 blocks, 2026-11-25)

Two AIZHJO blocks (35 and 32 coefficients, 1,378 obs, 106 clusters; the private replay names them) printed numbers
that differed from the authors' in the 6th–7th significant digit under step rule 2. Replacing every `c.a#c.b` with
a generated double column gave the same numbers, so the cause was the iteration path. A cut on the scaled
gradient had been ruled out on 11-25 because it separated the 32-coefficient block only at a threshold fitted to
that block. The shared rule (doubling expansion and the g′H⁻¹g < 1e-5 stop) was fitted on another package,
51WMNS, without reference to these two blocks. Under it both blocks are identical to the authors', and every
other AIZHJO block printed before is still identical (54 identical, `tests/unit/logderived/test_logit_cluster_logs.py`).

## Perfect prediction

A binary regressor coded 0 and 1 can perfectly predict failure or success when its 1 rows all share
one outcome. A standalone `c.a#c.b` term with a binary component can do the same on its nonzero rows.
The engine checks these terms in varlist order. It counts the affected rows in the current estimation
sample, removes them, and prints the older-release `dropped` note without punctuation. Later notes
count only rows still available. A product made entirely zero by the cuts gets a collinearity note
after the prediction notes.

The notes come straight after the command; the usual output follows with its leading blank line, so
under `nolog` the last note is followed by two blank lines, or by the collinearity notes and one blank line
(AIZHJO, the one-note and three-note blocks). With the iteration log shown, the same order is inferred, not
witnessed in an older-release log.

The fit and its covariance use the retained rows. Omitted coefficients and their covariance rows and
columns are zero in the stored estimates. The header, `e(N)`, and `e(sample)` use the reduced sample.
Clusters are counted on the retained rows too: in the three-note AIZHJO block the cuts empty 19 clusters
and the authors' header prints the reduced count, and all eight clustered AIZHJO blocks with notes print
the retained count (checked in the private replay). The cluster factor G/(G−1) uses that count.

**Replay (2026-11-25, rules .14, wording table with the collinearity-note entry).** Of the nine AIZHJO `logit` blocks with a
perfect-prediction note, one (a lone `c.a#c.b` product) is identical to the authors'
log. The others stay refused for reasons outside this section: four at the completely determined guard
(two of those logs print the note), two at the table width (the two three-note blocks, whose 36-character product label is wider than the
32 the table rule widens to), one at non-convergence after the notes, and one three-term product. A diagnostic run with the
completely determined guard switched off (not in the tree) printed the repeated block without a note
identical to the log, and both blocks whose log prints the note differed in the last digit; the guard stays.

Regressor shape is a proxy for release wording. A newer-release author log for a plain perfect
predictor can score `WRONG` even when all numbers match. The open AIZHJO log witnesses the older wording
in `logit`, and CJUWRL witnesses the same wording for a plain predictor of success in `probit`.
### Factor levels and a sole level (newer release, EX9SDT)

Built from the six EX9SDT blocks with a perfect-prediction note, and two more whose sample holds one level of `Democrat`.
The layout is the newer release's, so the verb and punctuation differ from the plain form above:

- A plain `i.v` (no explicit base, not in an interaction) with two levels in the sample, whose non-base level's rows all
  share one outcome, prints `note: <base>.v != 1 predicts failure perfectly;` and `      <base>.v omitted and N obs not
  used.` Stata names the base indicator; the rows removed are those at the other level. Counts and order follow the same
  rule as the plain form (each count on the rows left by earlier notes).
- The non-base column then has no rows: its table row reads `0  (empty)` and a `note: <level>.v omitted because of
  collinearity` follows the prediction notes. The wording table credits the period the authors' release adds to that note;
  the engine prints none.
- A factor with one level in the sample (`fvars.refuse_one_level` raises for it; `logit` catches that and builds the
  layout) gets the same collinearity note, naming its level (`0.Democrat`, `1.Democrat`), and a row reading `0  (omitted)`.
- Layout: a blank line, then each prediction note pair followed by a blank line, then the collinearity notes in design order,
  then `Iteration 0` with no blank line before it. With no prediction notes: blank line, collinearity notes, `Iteration 0`.

Replay of the two EX9SDT logs (Main 12, Appendix 22 `logit` commands): 34 of 34 identical to the authors' text. The eight with
these notes differ from it only by the period above (a count of 8), the iteration label's `Log` and spacing, which the table also credits;
before this section 8 of the 34 were refused. Fits use the retained rows, as for the plain form; stored `e(sample)`, `e(N)` and the
zero coefficient rows are the same.

Refused: a prediction note for a factor with three or more levels or an explicit base (`ib#.`), a factor level together
with a plain-variable or product note in one command (the two layouts are never seen together), `nolog` with these notes
(unseen), a sole level in an interaction or in a second term, and a fit left with no regressor. `Success` with a factor
level is printed by the same template; only `failure` is in an EX9SDT log, so that wording is inferred.
`margins` after such a `logit` stays refused (`fvars.full_names` raises for a sole level).

## Not built

- Other `vce()` types, `or`, weights, `offset()`, `constraints()`, `margins` after `logit`
  (the 5T2U2K case now stops there).
- Factor-variable shapes that the authors' log uses and `fvars.py` refuses: an interaction without its main effects
  other than one product of two continuous variables (`c.a#c.b` alone is built; `c.a##c.b`, `c.a#i.f`,
  `i.f#i.g` and three-way products stay refused), two continuous variables with `##`, `i.f##(c.x c.y …)` grouping. Counts in the check table above: 44 + 10 + 2 + 2 commands.
- Perfect predictors outside the binary and product forms above, including standalone continuous predictors and
  factor levels other than the two-level shape above. Fits that leave no outcome variation or no estimable regressor, or need a separate
  collinearity rule are refused. Non-convergence after dropping rows and the `completely determined` note are
  also refused.
- `e(sample)` after rows are dropped, added or reordered, or after another dataset is loaded: Unsupported, because the
  recorded rows would no longer be the rows of the fit.
