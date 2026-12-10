# regress: ordinary least squares, clustered analytic weights, testparm and lincom

Engine: `engine/ose/commands/regress.py`. Tests: `tests/unit/test_regress.py`. Real-data cases:
`tests/cases/open/dv-3EDO2Y-DietrichEtAl_JEPS_BrandedAid.json` (authors' log 3333327, linesize 105; robust) and
`tests/cases/open/dv-9N6PBH-conjointanalysis.json` (authors' log 13891995, linesize 90; clustered) and
`tests/cases/open/dv-5T2U2K-Replication.json` (authors' log 7240176, linesize 99; unadjusted).

## What is built (2026-11-25)

`regress y xvars [if] [in]` (unadjusted), `, vce(robust)` (also `robust`, `vce(r)`) and `, cl(var)` (also `cluster(var)`,
`vce(cluster var)`, `vce(cl var)`, `robust cluster(var)`), factor variables through `fvars.py`;
`testparm` with plain names or `i.a` / `i.a#i.b` terms after it; `lincom` of coefficient names joined by
`+` and `-`, with parentheses (YVFD9A `Covidrisk_appendix.do`: `lincom (a + aXb) - (c + cXb)`). The unweighted path refuses `noconstant`, `level()`, two cluster variables, more slopes than clusters
minus one, and collinear regressors outside the robust omission rule below. `testparm` with options, `c.` terms or 10 or more constraints
and `lincom` with multipliers (typed, or a name whose terms net to anything but 1 or -1), constants, `_b[]` or options
also raise Unsupported.

## Algorithm and sources

- Unadjusted covariance: V = s²(X'X)⁻¹ with s² = RSS/(N−k). The model F printed in the ANOVA block is
  (MSS/(k−1)) / (RSS/(N−k)); the engine computes the Wald form b₁'V₁₁⁻¹b₁/(k−1), which is the same number
  under this V (unit test checks the two to 1e-9).
- Coefficients: b = (X'X)⁻¹X'y with a constant as the last column (any linear-models textbook,
  e.g. Greene, *Econometric Analysis*, ch. 3–4).
- Robust covariance: HC1, V = N/(N−k) · (X'X)⁻¹ (Σ eᵢ² xᵢxᵢ') (X'X)⁻¹, k counting the constant
  (White 1980, *Econometrica* 48:817; the N/(N−k) scaling is MacKinnon & White 1985, *J. Econometrics* 29:305).
- Clustered covariance (CR1): V = G/(G−1) · (N−1)/(N−k) · (X'X)⁻¹ (Σ_g u_g u_g') (X'X)⁻¹ with
  u_g = Σ_{i∈g} xᵢeᵢ (Liang & Zeger 1986, *Biometrika* 73:13; Arellano 1987, *Oxford Bull. Econ. Stat.* 49:431;
  the small-sample factor as in Cameron & Miller 2015, *J. Human Resources* 50:317, section IIC). Observations
  with a missing cluster value leave the sample. t, p, intervals and the model F use df_r = G − 1, which the
  header shows as `F(k−1, G−1)` (9N6PBH: the second df is the cluster count minus one).
- t statistics and intervals otherwise use df_r = N − k; model F = b₁'V₁₁⁻¹b₁ / (k−1) over the slopes (Wald form).
  R² = 1 − RSS/TSS (centred); Root MSE = √(RSS/(N−k)) under every VCE; adjusted R² = 1 − (1−R²)(N−1)/(N−k).
- `testparm`: F = b_q'V_qq⁻¹b_q / q with F(q, df_r) from the last `regress`.
- `lincom`: estimate c'b, standard error √(c'Vc), t on e(df_r), 95% interval.
- Distributions from SciPy (`stats.t`, `stats.f`).

## Layout learned from open-list logs

- Header: a 48-column left block, an 18-wide label, `=`, an 11-wide value (3EDO2Y). Numbers of 1,000 or more
  carry thousands separators (9N6PBH). Root MSE shows 5 significant digits without a leading zero.
- Unadjusted (5T2U2K, 12 tables): a 12-wide `Source` column; SS and MS in the 11-wide general format
  (9 significant digits, so a value of ours such as `347.2918064` shows as `347.291806`), df 10 wide with separators; on the right a 16-wide label,
  `=`, a 10-wide value. No title row over the coefficient table, and `Std. err.` is capitalised.
  SS outside [1e-4, 1e8) is refused until a log shows its format.
- Clustered: `(Std. err. adjusted for` *G* `clusters in` *clustvar*`)` right-aligned to the table's width, then the table
  with `Robust` over the std. err. column (9N6PBH, 30 tables, widths 82, 84 and 89).
- Coefficient table: shared `table.py`. The column titles print the newest witnessed wording
  (`Coefficient  std. err. ... conf. interval`, HNPXO1, 9N6PBH). 3EDO2Y and 27102 print the older wording;
  the wording-table entry `coef-table-titles-t` (rules .5, `harness/wording-table.tsv`) scores those lines.
- The name column depends on the session width and on whether the long rows are variable names or value
  labels: see the `table.py` docstring. Value labels cut to `first20..` when the table would reach the line.
- Interaction rows with value labels take one line per factor: the first factor's label and ` #|`, then
  the second factor's label with the numbers (9N6PBH, two-factor interactions only).
- A factor group of 2+ rows is closed by a separator row; a one-row group is not (HNPXO1 a02 vs a13; 3EDO2Y).
- `lincom`: constraint line ` ( 1)  a - b = 0` listing the non-zero terms in e(b) order, not as typed, a first
  negative term as `- a` (`(a + ab) - (c + cb)` with e(b) order c, a, … prints `- c + a - …`, witnessed in the YVFD9A appendix log; in the 11-27 census the
  shown order follows the coefficient table in 201 of 210 readable echoes), then a 12-wide table with `Std. err.` capitalised and row `(1)`.
- `lincom` names (2026-12-05): a name that is a coefficient is that coefficient. Otherwise a name that begins exactly one
  plain coefficient name stands for it, even when the data hold a variable of that very name: in the YVFD9A appendix
  log (three blocks), after a fit on a longer variant of an interaction's name (as if `aXk_sub`) while the data also
  hold the short one (`aXk`), `lincom (a + aXk) - ...` prints the longer name in its constraint. `margins dydx()` resolves names the same way (H0TT9U). A name that
  begins two or more coefficient names, a factor or interaction name, or only `_cons` is refused; with `set varabbrev
  off` no prefix is taken. When no coefficient name begins with it, the name is read as a data variable (exact or a
  unique abbreviation), as before. `test` still takes exact names only: no log shows it resolving an abbreviation.
- Constraint lines of `lincom`, `test` and `testparm` longer than the line wrap at word boundaries onto lines indented
  seven spaces, never with `> `: a greedy fill in which a kept line may reach the printed width exactly. Census of the
  Dataverse logs (counts only, 2026-12-05): 1,721 wrapped constraint lines in 20 logs, all with the 7-space indent; in
  14 logs (widths 56 to 178, about 1,690 lines) every break is the greedy one (199 kept lines end at the width, and
  the next word would pass it by at least 1). The other 7 logs break narrower than their header width, which a
  mid-run `set linesize` would explain; the engine fills to its current width. A single word wider than the line is
  refused.
- `display` of a number with no format: the 10-wide general format, so 8 significant digits for a value below 1 (9N6PBH); this
  corrected an earlier unpinned 7-digit guess in `core.py`.

## Checks and differences

| Check | Result |
|---|---|
| Independent: numpy `lstsq` + HC1 sandwich summed one observation at a time (unit test, 300 obs, heteroskedastic) | b to rel 1e-10, V to rel 1e-9, F, R², Root MSE, testparm F and p to 1e-9 |
| Independent: numpy `lstsq` + CR1 sandwich summed cluster by cluster in a Python loop (unit test, 400 obs, 40 clusters, cluster-correlated x and errors) | b to 1e-10, V to rel 1e-9, F to rel 1e-9; lincom estimate and s.e. to 1e-10 |
| Authors' Stata output, 3EDO2Y real data (`reg ... , vce(robust)` + `testparm`) | every printed digit and line identical |
| Authors' Stata output, 9N6PBH real data: 30 `reg ..., cl(id)` (N from about 3,000 to 32,000; about 900 to 2,000 clusters; factor main effects, `##` interactions, value labels), 8 `lincom`, 4 factor `testparm`, 4 `di r(p)` | 77 of 77 blocks identical, strict layout. Run as a replay of the authors' own lines because the scored case first stops at `des` (then `codebook`, `conjoint`) |
| Authors' Stata output, 5T2U2K real data: 12 plain `reg` (N about 1,500 to 1,800; up to 11 slopes with a labelled factor; name column 25 at linesize 99) | 81 of 81 replayed blocks identical, strict layout. The scored case first stops at `logit` (line 22) |
| Separately coded R `stats` 4.6.1 fit (`lm` QR; HC1 and CR1 sandwiches built from per-observation influence rows), one generated 480-row frame (seed 26631), 2026-11-24: plain OLS, HC1, CR1 with 12 clusters | all three pass at this record's tolerances. Largest differences: b 1.0e-15 relative; covariance entries 7.8e-15 (plain), 2.4e-14 (HC1) and 5.1e-15 (CR1) relative; N, df and Root MSE agree. One generated frame only; only R `stats` ran. |
| statsmodels OLS HC1 / cluster | **NOT RUN**: statsmodels is not in the engine environment yet |

Largest difference seen: none at printed precision against the authors' output (215 tables: 173 robust,
30 clustered, 12 unadjusted). Against the
independent implementations: 1e-9 relative on V (floating-point order of summation).

## Still open

Other weights, `noconstant` beyond the unweighted OLS table (below), `level()`, `beta`, general collinearity notes and two-way clusters: refused until an open log shows
them. statsmodels comparison once it is installed.

Factor variables in a restricted sample: an `i.v` whose estimation sample holds one level is refused (Stata prints
`note: <level>.v omitted because of collinearity` for it, witnessed in logit logs; the table here would lack the note).
With two or more levels in the sample the base is the lowest level of the sample. No open-list log pins that rule when
the sample lacks the data's lowest level, so those tables are unwitnessed, not refused.

## Analytic weights with one-way clustering

The open R7RYIV cases pin `regress y xvars i.cohort i.group i.group#c.time [aw=w], cluster(group)`
with every cohort-by-group cell present and time fixed within cohort. The sum of the group-specific
slopes equals time, already represented by the cohort indicators and constant. The design keeps the
earlier levels, omits the last group slope in factor order, and checks that the retained columns have
full numerical rank. The omitted coefficient and its covariance row and column are zero in stored
results. An incomplete grid, a different dependency or ambiguous rank returns Unsupported.

On complete cases with positive weights, divide weights by their sample mean. Fit the design and
outcome scaled by the square roots of these weights using QR. Sum the weighted score vectors within
each cluster and apply the same CR1 adjustment as in the unweighted fit, using the number of retained
parameters including the constant. Root MSE divides the normalized weighted residual sum of squares by
the number of observations minus that parameter count. R-squared uses the normalized weighted
deviations from the weighted outcome mean. The weight line reports the original weight sum.

For this witnessed singular covariance, the displayed F numerator degrees of freedom equal the stable
covariance rank minus one. Rank is computed after scaling each coefficient to unit variance, and a
rank that changes across the tolerance check is refused. The omnibus F and its p-value are missing.
Individual t tests and confidence intervals use the number of clusters minus one. Analytic-weight
postestimation `testparm` and `lincom` remain unsupported.

The [Stata regress reference](https://www.stata.com/manuals/rregress.pdf) describes analytic weights
and clustered covariance. The two pinned R7RYIV manifests supply the author output. The generated
unit fixture checks coefficients and covariance against NumPy least squares and a separate
cluster-by-cluster sandwich calculation, including weight rescaling and saved estimates. Set
`OSE_CHECK_PUBLISHED_ANALYTIC_REGRESS=1` to compare the nine complete region tables against the author
logs. The comparison includes the omission notes and the displayed degrees of freedom.

### Incomplete cohort-by-cluster grids

A missing cell still allows the same slope dependency when time is fixed within cohort.
In a diagnostic replay of the nine birthplace fits, the last slope was the sole omission.
The coefficient tables matched at printed precision. The F numerator
was the only differing field in six fits when the replay used the complete-grid rule.
Taking the rank of the non-constant covariance block returned the same rank as the full
block in every region and birthplace fit. A separate weighted least-squares and sandwich
calculation gave the same ranks across the tolerance check and after reversing the rows.

Each cluster score is zero in the constant, group-effect and group-slope directions by
the weighted normal equations. The omitted slope is supported in one cluster and lies
in the span of the retained columns, so its score is also zero in that cluster. With q
ordinary regressors and C distinct cohorts, this leaves q ordinary score components and
C − 1 cohort components. Their time-weighted sum over cohort components is zero within
each cluster, giving at most q + C − 2 independent score directions. The scores also sum
to zero across clusters, giving a second bound of G − 1. Some logged numerators exceed the resulting covariance rank
bound. Within one sample, where the design, weights and clusters are identical and only the
outcome changes, the logged numerator moves by one or two. We read it as set by rounding
detail in the reference program's rank test, not by the data, so no exact rule can reproduce
it. The engine returns Unsupported before printing a birthplace table until a
reproducible rule for the header is established.

## Regression through the origin (`noconstant`)

`regress depvar indepvars [if] [in], noconstant` (abbreviated down to `noc`) fits least squares with no
intercept and the conventional covariance s²(X'X)⁻¹, s² = RSS/(N − k). Without a constant the sums of
squares are uncentered:

| Cell | Value |
|---|---|
| Total SS, df | Σy², N |
| Model SS, df | Σy² − RSS, k |
| Residual df | N − k |
| R-squared | 1 − RSS/Σy² |
| Adj R-squared | 1 − (1 − R²)·N/(N − k) |
| F(k, N − k) | Wald test of all k coefficients (equal to (Model SS/k)/s²) |

There is no `_cons` row in the table, e(b) or e(V), so `_b[_cons]` is r(111). e(df_m) = k, e(mss) and
e(rss) are the uncentered parts, e(ll) is the Gaussian log likelihood at the fit. e(ll_0) is refused: no
log pins its value without a constant.

Source: the open-list package A6Y1NS, log 13804140 l.7728–7864, has four unadjusted no-constant tables
(two fits, each printed twice: N 191 with k 7 and N 171 with k 27). They show Total df = N, Model df = k, and an Adj R-squared that matches N/(N − k).
The open case ILPFS3 (log 8952346) fits month dummies through the origin quietly and uses the coefficients
in a seasonal adjustment. Its later rows check the coefficients.

Independent check (`tests/unit/test_regress_noconstant.py`): numpy `lstsq`, a pseudo-inverse covariance and
the uncentered sums by hand on an integer design and a noisy design with a true intercept the model leaves
out. Coefficients, standard errors, F, R², Adj R², Root MSE and the SS agree within 1e-10 relative.

Refused with `Unsupported` (no guessed numbers): `noconstant` with any weight or any `vce()`/`robust`/`cluster()`,
`hascons`, `tsscons`, factor variables or interactions (A6Y1NS shows the base level still left out without a
constant, but no scored case needs it yet), collinear regressors, and an exact fit (RSS at most 1e-20 of Σy², which includes an all-zero outcome).
`predict` and predictive `margins` after such a fit refuse: both rebuild the design with a constant.
`test`, `testparm`, `lincom` and `_b[]`/`_se[]` look coefficients up by name and work unchanged.

Census (counts only, 3,332 census logs): 34 logs echo 218 `regress` commands with a `noconstant` form,
spelled `noconst` 95, `noconstant` 47, `nocons` 38, `nocon` 32, `noc` 5, `noco` 1. Used together with:
no other option 116, `robust` or `r` 88, `cluster()`/`cl()` 7, `vce()` 5, `vce(bootstrap)` with a cluster 2. 58 echoes are followed by the
unadjusted table and 97 by the robust header. The rest are quiet or inside loops. 35 have factor variables. The
count misses commands inside loop bodies (ILPFS3's own fit is one of those).

## Zero or one throughout the robust estimation sample

For unweighted robust fits with an intercept, a plain numeric predictor that is zero or one on
every estimation-sample row is omitted. The intercept stays in the design. The retained column
count determines the HC1 correction and the residual degrees of freedom. The note precedes the
header, and the omitted row stays in predictor order with zeros in the stored coefficient and
covariance. The open case `dv-EX9SDT-Appendix` pins the note and row at log lines 5304/5332 and
5391/5419. Invented-data unit tests compare the retained estimates with NumPy least squares and an
independently summed HC1 sandwich. Fits with no retained slope or residual rank deficiency still refuse.

## All-zero predictor under cluster()

Open case 4YXPHO (CC0 1.0; log 3178525, do-file 3178576, data 3178523 and 3178522). Its log holds 22 `reg` fits with
`cluster()`, 19 of them with at least one omitted regressor: the regressors are indicator variables written from all
rows of the data, and a restricted sample (`if`) leaves some of them with no row. Line numbers are the log's.

| Omitted in the block | Blocks (echo line) | Built here |
| ---: | --- | --- |
| 0 | 14, 1702, 1921 | yes, ordinary clustered fit |
| 1 | 35, 155, 1723, 1843, 1942, 2062 | yes |
| 3 | 94, 1782, 2001 | yes, with collinear indicators (next section) |
| 8 | 2218, 2269, 2321, 2374, 2427, 2488 | yes, same |
| 11 | 2560, 2638, 2717, 2795 | yes, same |

Rules (the first four are read from the 6 one-omission blocks; each of the 6 prints the same note, row and header
numbers as this engine, every digit of every coefficient row included):

1. **Which predictor.** A plain numeric predictor with no nonzero value on any row of the estimation sample is omitted
   (witness: the indicator that has 53 rows in the data and none in the sample of l.35; note l.40, row l.72). The
   intercept stays. A predictor that is one on every row is not shown under `cluster()` by any log, so it keeps
   refusing, as does a predictor that is zero or one throughout under any weight.
2. **The note.** One line per omitted predictor, in predictor order, before the header and after the `xi:` map lines
   (l.40; l.99-101). The 4YXPHO log ends it `omitted because of collinearity` with no full stop; the engine prints the
   newer form, with a full stop, for every fit, as the robust path does. The full stop does not follow the fit: it follows
   the release that wrote the log. Across the 14 cached logs that hold the note, 21 notes without one sit under `robust`
   with no cluster line (logs 7161797 and 3015998) and 29 with one sit under `cluster()` (log 12089717). Rule 8.2's
   wording entry joins the two forms, so the line scores the same.
3. **The row.** The predictor keeps its place in the table with a coefficient of `0` and the word `(omitted)` where the
   standard error would be (l.72 sits between two retained indicators; l.133, 144, 147 and the rest likewise).
4. **What the omitted column does not count in.** The header's F numerator is the number of retained slopes (l.35 prints 31
   with 32 predictors typed), and the cluster small-sample factor G/(G-1) times (N-1)/(N-k) uses the retained count
   including the intercept. The evidence is in the printed standard errors: with the typed count in k they would all be
   too small by one constant ratio, (N-k)/(N-k-1); in the 6 blocks every printed digit matches the retained count.
   Degrees of freedom of t and F are G - 1 as for any clustered fit.
5. **F printed as a dot.** Three of the six (l.35, 1723, 1942) print `F` and `Prob > F` as `.` with the numerator unchanged
   by the omission; this is the singular-covariance rule below, which the engine already applies to a clustered fit.

**What is not built.** An all-one predictor, a duplicate of or a sum of non-indicator regressors, and every other rank
deficiency that the next section does not cover still refuse with
`regress with collinear regressors outside the supported omission rule`, with or without an all-zero predictor beside
them. A fit with no retained slope refuses (`regress with no retained regressors`).

**Header layout.** The same log prints an older layout than the one this engine writes: no thousands separators in the
observation and cluster counts, the numerator and denominator of `F` padded inside the parentheses, `Std. Err.` and
`Coef.` in the clustered heading, `Conf. Interval`, and for the unclustered blocks (l.234, 1041, 1302) the Source/SS/df/MS
table without Adj R-squared and without an F row. It is the same release difference for all three kinds of block: every
numeric value in the header agrees, and the unclustered fits and the clustered ones differ from the engine's text in the
same way. It is not part of the omission rule and is not built.

## Collinear indicators under cluster()

The same log, the 13 clustered blocks that print 3, 8 or 11 notes (echo lines in the table above). Each block omits the
all-zero indicators of the section above and then one more indicator for every remaining dependency: one in each of
the blocks with 3 or 8 notes, two in each of the four with 11. In every one of them the retained columns, once the
all-zero ones are gone, still have a rank one (or two) below their count, and every column that takes part in the
dependency is a 0/1 indicator written from all rows of the data, or the intercept. Two shapes occur, both read from the
deposited data:

* l.94, 1782, 2001: the rows of two indicators of one factor, taken together, are exactly the rows of three indicators
  of the other (11 + 36 rows against 9 + 33 + 5 at l.94 and l.1782; 16 + 36 against 9 + 35 + 8 at l.2001).
* l.2218-2488 (one factor only): the indicators of that factor that occur in the sample add up to the intercept, since
  every row of the sample has one of those levels. l.2560-2795 have two dependencies, among the indicators of both factors
  and the intercept.

The omitted columns are chosen among those that take part; the fitted values, the residuals, R-squared, Root MSE, the
header's F and its degrees of freedom do not depend on the choice, because every choice leaves the same column space.
What depends on it is which indicators print `(omitted)` and the coefficient rows of the members of the dependency.

**Rule built (the greedy order).** For a cluster() fit without weights, after the all-zero omission of the section
above, when the retained columns are rank-deficient and every column in the dependency is a plain 0/1 predictor that is
not constant in the sample (or the intercept):

1. Keep the intercept first.
2. Take the retained predictors one at a time. At each step take the one whose sum of squares is largest after removing
   what the columns already taken explain; remove its explained part from the others and continue.
3. When the two columns left are exactly tied (they always are for 0/1 dependencies of this kind: their remainders are
   equal and opposite), the **later column in the command is taken and the earlier one is omitted**. The engine breaks a
   tie at any earlier step the same way (for example, indicators with equal row counts after the intercept); the logs
   witness only the tie between the last two.
4. The columns never taken are omitted. Their notes, `(omitted)` rows and the retained counts follow the all-zero rules
   1-5 above: one note per column in predictor order before the header, the row keeps its place, and the retained count
   feeds the F numerator and the small-sample factor.

**What the logs say about the rule.** Written down first, before the 8- and 11-note blocks were read: "omit the last
member of the dependent set in table order". It reproduces l.94 and l.1782 and fails the 11 other blocks: at l.2001 the
log drops an indicator with 36 rows (note l.2006) where the last member has 8, and in each of the 10 larger blocks it names
at least one wrong member, while the number of omissions and the all-zero part come out right in every block. The greedy order above was found afterwards, from all 13 blocks, so the
13 blocks are not a test of it. It reproduces 9 of them whole (l.2001, 2218, 2269, 2321, 2374, 2427, 2488, 2638, 2795:
notes, header numbers and every row equal the log below the header layout) and, in the other four (l.94, 1782, 2560,
2717), the same header numbers and the same number of omissions with one tied pair resolved the other way: the log keeps
the earlier member and omits the later one, so one note and the rows of that dependency's members differ (5 rows at l.94
and l.1782, 10 at l.2560 and l.2717). Across the 10 distinct tied decisions in the 13 blocks, 8 keep the later column and 2
keep the earlier one (the l.94 and l.1782 design; the second dependency of l.2560 and l.2717). No feature of the data tried
(row counts, first row, residual size, outcome variable) separates the two kinds of tie, so the later-column convention is
a convention that fits most, not a derived rule.

**Limits.** The order uses raw sums of squares, so it follows the units of the other predictors; no log rescales one,
and a rescaling is not tested. A duplicate 0/1 column, or a dependency among fewer indicators than the logs show, takes
the same path and is not separately witnessed. The rule is built for `cluster()` (with or without `robust`) and no
weights; the same dependency among indicators under a plain or `robust` fit without `cluster()`, under any weight, or one
that reaches a column that is not 0/1 (a continuous sum, a duplicate of a continuous column, a weighted sum of
indicators) keeps refusing with the name in the paragraph above, except the one shape of the next section. Unit tests on invented data: `tests/unit/test_regress_collinear.py`;
the 13 blocks are replayed in `tests/unit/logderived/test_xi_logs.py`.

## A numeric predictor spanned by indicators

The J0ALHI log, 14 unweighted `reg` blocks; the engine reaches 12 of them (echo lines l.94, 632, 1333, 1900, 4729, 5209,
10043, 10494, 11121, 11270, 12608, 13151; l.1333 and l.1900 under `cluster()`), and l.12239 and l.13970 stop earlier on an
interaction of two continuous variables, which this section does not touch. Each prints one note, `note: <name> omitted because of collinearity.`, before
the header, the usual `0  (omitted)` row in that regressor's place, and a model df of one less than the regressors
listed. The omitted regressor is the same calendar column in all twelve. In the estimation sample (read from the
deposited data) that column takes two values, and the month indicators and the intercept determine it exactly: it equals
its first value plus the sum of the indicators of the months that fall in the later year. It is a numeric predictor
that is not 0/1; it stands after the month indicators in the command; nothing else in the log's design is
collinear. The `robust`-only form does not occur in this log, and its 10 probability-weight blocks (which print the same
note) are outside this section.

**Prediction before the rule (recorded, not tuned).** The greedy order of the section above, with its 0/1 restriction
lifted so that it would run, was applied to the design of l.94 and of the next four unweighted blocks with a note (l.632,
1333, 1900, 4729) before the engine was changed (the prediction was recorded in an empty commit on the working branch, ahead of the code). It
predicts one omission in each, which is the right count, and names the first month indicator listed in each, which is
the wrong column (the log omits the numeric one): **0 of 5 names held**, 5 of 5 counts. The greedy order works on raw sums
of squares, so which column is left over depends on the unit of the numeric column; here it is never that one. The rule
below was therefore written afterwards from the 12 blocks; they all repeat one design, so they are one witness, not
twelve.

**Rule built.** For a plain or `cluster()` fit without weights, after the all-zero omission of the sections above, when
the retained columns are rank-deficient by exactly one and:

1. the intercept is part of the dependency;
2. exactly one column of the dependency is not a 0/1 predictor, it is a plain predictor (not a factor term, an
   interaction or a time-series operator) that is not constant in the sample, and every other column of the dependency
   (apart from the intercept) is a 0/1 predictor, whether written as a variable or as a factor level;
3. that numeric column stands after every other column of the dependency in the command;
4. its residual on all the other retained columns is zero to a relative 1e-9 of its sum of squares (measured at 1e-23 to
   1e-28 in the 12 blocks);

then the numeric column is omitted. The note, the `(omitted)` row and the header counts follow the all-zero rules above
(the note before the header, the row in place, the retained count feeding F and the degrees of freedom). The fitted
values and every header number are the same whichever column is dropped from a dependency; what the rule fixes is which
row prints `(omitted)`.

**Three readings the witness cannot separate** ("omit the numeric column", "omit the last column of the dependency in
the command", "take the columns in a unit-free greedy order") give the same answer in all 12 blocks. Condition 3 keeps
the engine to designs on which the first two agree, and the third is not built: it would change the omissions of the 13
indicator blocks of the section above. A numeric column that stands before some of the indicators it depends on refuses.

**Everything else keeps refusing by name** ("regress with collinear regressors outside the supported omission rule"):
`robust` without `cluster()`, any weight, a rank deficiency of two or more, a dependency without the intercept (a numeric
column that is a combination of indicators alone), a dependency among numeric columns (a continuous sum, a duplicate), a
constant predictor, and a numeric column spanned by interaction or factor terms. Near-collinearity is not a case of its
own: the rank decision is the one `numpy.linalg.matrix_rank` makes (largest singular value times the larger design
dimension times machine epsilon), so a design above that tolerance is fitted as it always was, with no omission, and
condition 4 is a guard that only fires if the column found does not account for the dependency.

**What the plain fit now prints.** Until this section a plain fit could not omit anything. It prints the note before the
header, the header with the model df and F on the retained columns, and the coefficient table with the omitted row at its
place; `e(b)` and `e(V)` keep a zero entry for the omitted column, as under `cluster()`.

**Independent comparison.** `tests/unit/test_regress_spanned_column.py` (invented data: six months of a survey in two
years, 180 rows, a numeric year column equal to its first value plus the indicators of months 4-6) computes the expected
coefficients from `numpy.linalg.lstsq` on the reduced design and the covariance from its QR factor, and the clustered
sandwich one cluster at a time: coefficients, standard errors and the conventional covariance agree with the engine to a
relative 1e-10 (the test asserts rtol 1e-10 on `e(b)`, `e(V)` and the square roots of its diagonal). On the J0ALHI
designs themselves, `numpy.linalg.lstsq` on the reduced design reproduces every printed coefficient of the 12 blocks
(700 rows) to the log's printed digits, with no row off. The engine does **not** meet 1e-10 there: its
coefficients differ from `lstsq` by up to 1e-5 relative (3e-5 of a standard error at l.11270). The engine solves the
normal equations and the l.94 design has a condition number of 6.4e7, which fits a loss of this size; the solver was not
changed. (The `lstsq` rows were measured with a scratch script on the dumped designs, not in a test.) Its standard errors match the log's printed digits (7e-7 relative at l.11270). The effect is in the
last digit of some printed coefficients, so it will show as a row difference once the wide table prints; it is outside
this section and is left as it is.

**Replay.** `tests/unit/logderived/test_j0alhi_reg_logs.py`: in the 12 blocks the engine prints the log's note and header
character for character and the table's numbers within the tolerances above (the table printer is replaced by a recorder
in that test, because the log's coefficient table, 107 columns wide with value labels of up to 40 characters, is a layout
the engine refuses: "coefficient table 107 columns wide"). That refusal is the first stop of the do-file run whole, at
l.94, after the omission is built.

## Singular robust or clustered covariance

A regressor that is nonzero on a single row of the sample fits that row exactly, so the row's residual is
zero and the regressor's column of the score sum is zero. The sandwich covariance then has rank k − 1
while every coefficient keeps a positive standard error. The open case `dv-EX9SDT-Appendix` (log l.3936,
a robust fit with one such indicator) prints a numerator one below the regressor count, with F and its p-value
missing. The engine computes the covariance rank after scaling each coefficient to unit variance (the
rule used for the analytic-weight clustered fits above). When that rank is below k, it prints
`F(rank − 1, df_r) = .` and `Prob > F = .`, stores e(F) as missing, e(df_m) as rank − 1 and e(rank).
The coefficient table is unchanged. A rank that changes across a 32-fold tolerance band, a zero
variance, or a rank below two is refused. The unit test builds the single-row case on invented data,
checks that the row's residual is zero and that an independent HC1 sandwich has the same rank.

## Probability weights with robust errors

`regress y xvars [pweight=w], robust` (also `pw`, `vce(robust)`). Engine: `regress.py`, function
`ols_robust_pweight`. `pweight` with no option runs the same robust fit: the K9JONG author log shows eight such
calls, each printing the `Robust` table and storing `e(vce)` as robust. Refused: `pweight` with `cluster()`, and
`fweight` / `iweight` with `robust`.
Observations with a missing, zero or negative weight leave the sample (negative weights stop with r(402)). After the
command `testparm`, `lincom` and `margins` refuse, as they do after the analytic-weight fit, because they do not
carry the weights.

- Coefficients: weighted least squares, b = (X'WX)⁻¹X'Wy.
- Covariance: HC1 sandwich on the weighted scores,
  V = N/(N−k) · (X'WX)⁻¹ (Σ wᵢ² eᵢ² xᵢxᵢ') (X'WX)⁻¹, with N the number of observations used and k counting the constant.
  The result does not change when all weights are multiplied by one constant.
- t, p and the interval use df_r = N − k. The model F is the Wald form b₁'V₁₁⁻¹b₁/(k−1) with the same df_r.
- R² = 1 − Σwe² / Σw(y − ȳ_w)², where ȳ_w is the weighted mean.
- `e(rss)` and `e(mss)` use the weights scaled to sum to N: RSS = Σw̃e² with w̃ = w·N/Σw. In all 12 weighted
  `ereturn list` blocks of the K9JONG author log, `e(rmse)² · e(df_r)` equals the stored `e(rss)`, while the printed sum
  of weights differs from N by 0.8% (the block ending at log l.15344). Before 11-26 the engine stored the unscaled sums.
- Root MSE = √( RSS / (N − k) ) with that scaled RSS: the weights scaled to sum to N. This is the one place the scale of the
  weights matters. The scaling is read off the author logs: unscaled weights give a Root MSE 0.7% above the logged one,
  and the ratio matches √(Σw/N) within the rounding of the printed digits in both models that were checked.
- The line `(sum of wgt is …)` prints Σw in `%12.4e` before the table.
- Header and table text in the newest layout (the logs of the older release pad the F line and title the
  coefficient column differently; those lines are release layout, like the rest of the file).

Check against an independent implementation: statsmodels `WLS(...).fit(cov_type="HC1")`, run in a contained container
on the three weighted models of one open case (two weights in the first experiment, one in the second; N = 1025,
1025 and 822). Largest relative difference over all coefficients 1.7e-12, over standard errors 5.4e-14, over R² 1.1e-16,
over F 5.4e-14. Root MSE was compared only against the author logs, not against statsmodels (it has no such statistic).
Unit tests compare against the textbook formulas written out in the test file.

## Model log likelihood

Unweighted fits with a positive, finite residual sum of squares store the
maximized Gaussian log likelihood as `e(ll)`. Let N be the estimation
sample size and RSS the residual sum of squares. The Gaussian maximum
likelihood estimate of the residual variance is RSS/N. Substitution gives
`-N/2 * (1 + log(2*pi) + log(RSS/N))`. The covariance estimator does
not change the fitted residuals or the likelihood. [Belzile, Statistical
Modelling, Proposition 4.2](https://lbelzile.github.io/math60604a/linearmodels.html#parameter-estimation).

`e(ll_0)` is the same expression for the constant-only fit, with the
total sum of squares about the mean in place of RSS.

**Probability weights.** `e(ll)` and `e(ll_0)` use the same two
expressions with the stored N (the number of observations) and the
scaled sums of squares above. Witness: the K9JONG author log (CC0 1.0)
lists `e(N)`, `e(rss)`, `e(mss)`, `e(ll)` and `e(ll_0)` after 8 `pweight`
fits and 4 `iweight` fits. Applied to the listed `e(N)`, `e(rss)` and
`e(rss) + e(mss)`, the expressions give every listed `e(ll)` and
`e(ll_0)` to a largest relative difference of 4.4e-16 (a separate
script read the listed values from the log, 2026-11-26). The engine does
not fit `iweight`, so those 4 blocks only confirm that the expression
does not depend on the weight type once N and RSS are stored.

**Analytic weights** (one-way clusters) leave `e(ll)` and `e(ll_0)`
unpinned and report that reason on a read: no author log lists them.
The same mechanism reports the absence of a finite Gaussian likelihood
when a sum of squares is zero or nonfinite.

## Long names in the name column (every coefficient table)

Engine: `coef_abbrev` in `engine/ose/table.py`, used by the shared coefficient table (`print_table`, `display_rows`)
and by the tables that draw their own header or rows (`lincom`, `areg`'s absorbed line, `teffects`, `reg3`, the
multi-way clustered rows). Tests: `tests/unit/test_coef_abbrev.py`; replays on two packages' own data in
`tests/unit/logderived/test_coef_abbrev_logs.py`.

A name longer than the name column (w characters) prints as `prefix~suffix`, where the prefix is the name's first
w-1-len(suffix) characters. The suffix:

1. A name that ends in a numeric tail of two to four characters starts from the whole tail. A numeric tail is the
   final run of two or more digits, with at most one letter after it (`06`, `206`, `2006`, `06b`, `206b`). Any other
   name starts from its last character.
2. From there, it takes the fewest trailing characters whose pattern `prefix~suffix` matches no other variable in
   memory. Every variable in memory counts: one outside the estimation does, and so does one short enough to print
   whole. A match needs at least one character between prefix and suffix.

With names of ours, w = 12:

| Variables in memory | Label of the first |
|---|---|
| `harvestsample2006` | `harvest~2006` |
| `harvestsample206` | `harvests~206` |
| `harvestsample06b` | `harvests~06b` |
| `cropyieldarea2006`, `cropyieldtotal2006` | `cropyi~a2006` |
| `turnoverrate_A_base`, `turnoverrate_B_base` | `turno~A_base` |
| `netgainrxmaxmin`, `netgainrxmin` | `netgai~axmin` |
| `indexpanel_2_q1`, `indexpanel_2_1` | `indexpane~q1` |
| `outcomevariable` and nothing else that starts with `outcomevar` and ends in `e` | `outcomevar~e` |

Where nothing else matches the first ten characters and the last one, this is the one-character rule the engine
printed before (unit-tested as a property on random names).

Witnesses, open-list packages with their own data:

- SIFZXK, log 2411906 against data 2411908: all 92 coefficient-table rows whose full name can be resolved from the
  data and the log's `gen` lines agree. The one-character rule gets 51 of them wrong; the fewest characters without
  step 1 gets 34 wrong. In the 15-regressor `regress` at l.702-733, two interaction variables share their first ten
  characters and last letter. They keep five and three characters, and the variables that rule out the shorter
  suffixes are not in that regression. At l.236-252 and l.985-1000 two names with 4-digit tails keep them (the
  dependent variable and a regressor). Three `regress` tables are replayed end to end: their name columns equal the
  log's.
- NNRVNC, log 3015998 against data 3015986, 3015991 and 3015992: 28 of 28 rows agree (`regress`, `areg`, `logit`).
  At l.1588-1598 a 15-character dependent variable keeps five characters. The variable that matches its 1- to
  4-character patterns has 12 characters, prints whole, and is not in the regression. The 17 `areg` blocks
  (2- and 4-digit tails) are replayed character for character in `test_areg_logs.py`.
- K9JONG log 4877006 l.15053 and l.15168 (2-digit tails, `regress`), and MTF8BY, 8RHZR1 and HNPXO1 `psmatch2`
  (suffixes of 2 to 9 characters): same shapes, not scored against data.
- ILPFS3, log 8952346 against data 8952348 and 8952330: l.286-3014, 26 `regress` tables (a balancing regression and
  25 horizons). In each, a 15-character regressor ending in a 3-digit tail keeps the tail; the fewest characters
  without step 1 would keep one. The 52 abbreviated cells of these tables (26 rows, 26 dependent-variable headers
  with 1-character and 2-digit tails) are checked against the variables in memory at each table, rebuilt from the
  package's data and the log's data steps. The tables are not replayed end to end: the engine does not run the
  package's `ym()`, `dofm()` or `import delimited, delimiters()` yet.
- J0ALHI, log 12089717 against data 12089713: the dependent-variable header at l.9558 keeps a tail of three digits
  and a letter (four characters). Keeping three characters or one would name that variable alone as well, so this
  header decides between the three candidate rules. It is one name; a tail of two digits and a letter follows from
  the same length rule (`summarize` keeps those whole too) and has no coefficient-table witness of its own.

Census, counts only (3,332 Dataverse logs): coefficient-table rows with `~` in a 12-wide column keep one character
in 8,123 rows (168 packages). They keep letters then digits in 4,780 (11), other suffixes of several characters
that are not all digits in 4,836 (47), a digit run of 2 in 2,399 (22), of 3 in 5,240 (6), of 4 in 8,845 (10), of 5
or more in 441 (2), and digits closed by a letter in 224 (3).

Refused, because no open-list coefficient table shows them: a numeric tail of five or more characters (five or more
digits, or four digits and a letter). Also refused: a suffix of two or more characters in a column other than 12
wide (widths 13, 16 and 20 are witnessed with one character), a variable that fits the pattern with nothing between
prefix and suffix, and non-ASCII names.

Unchanged: `tabstat` headings (`headings.py`), `summarize`, `list` and `ranksum` (`summary_name`), the `psmatch2`
covariate table (`logit.py`, which separates names among the table's own rows), `margins` labels, matrix listings,
`esttab` and header lines keep their own rules. `summary_name` still refuses a colliding variable short enough to
print whole; NNRVNC shows a coefficient table counting one.
