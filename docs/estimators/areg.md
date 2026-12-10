# areg: least squares with one absorbed variable

`areg y x1 x2 i.f, absorb(g) robust` fits the linear model with one indicator variable per category of `g`

```text
y_i = x_i' b + a_g(i) + e_i          g = 1..G categories, K regressors
```

without printing the G indicator coefficients. The coefficients, standard errors, `F` test, R-squared values and
root MSE are those of the model that holds one indicator per category; the engine gets them from the within
transformation (the helpers `xtreg, fe` uses) and checks them against a fit with explicit indicators written
separately (below).

Built: `robust`, `vce(robust)`, `cluster(c)`, `vce(cluster c)` (and the short forms `vce(r)`, `cl()`, `clus()`),
`absorb()` (`a()`), `if`, `in`, factor variables, and stored results. Every other form is refused with
`Unsupported`, by name:

| Refused | Why |
| --- | --- |
| no variance option (`areg y x, absorb(g)`) | no open-list log prints one |
| weights (`[aw=]`, `[pw=]`, `[fw=]`, `[iw=]`) | not built; YL87YD shows weighted fits and has no data here |
| a `by` prefix | `by` is built for a short list of commands; `areg` is not on it |
| several absorbed variables, no `absorb()` | no log shows either |
| `vce()` other than robust and one-way cluster, two different cluster variables | |
| every other option (`level()`, `noconstant`, `small`, `hascons`, ...) | each is refused under its own name |
| every absorbed category inside a cluster that holds several categories | see "Small-sample factors"; `absorb(g) cluster(g)` (one category per cluster) is built |
| a clustered fit with more regressors than clusters minus one | GQOYSS prints `F` and its P-value as missing there, with an F numerator degree of freedom the logs do not explain |
| fewer than 10 or more than 9,999 absorbed categories in a printed fit | the footer row is witnessed for 22 and 23 (NNRVNC) and for 166 to 1,282 (4YXPHO, 3- and 4-digit counts, with data); no log with data prints a 1- or 5-digit count in this layout (a quiet fit prints nothing and is built for any count) |
| time-series operators, no regressors, every regressor omitted | not witnessed |
| an omitted column that is collinear only together with other regressors after absorbing (quiet fits too) | which member of such a set is omitted sets the other members' coefficients, which shift by a constant and can change sign; 4YXPHO omits another member than the engine's last-member choice in 13 of its 16 such blocks, by a rule not derived (see "Omitted columns") |

## Layouts the open logs show

The census of 1,214 packages holds 50 packages whose logs print an `areg` block (counts only). Their header blocks
fall in three release layouts. The numbers inside are the same in all three; the layout differs.

| Layout | Packages | Open witness | Header | After the table |
| --- | ---: | --- | --- | --- |
| A | 27 | NNRVNC (17 blocks, with data) | no `Absorbed variable:` line; `Number of obs   =` (three spaces); `F(` followed by padded degrees of freedom; no thousands separators | a second rule, then a row labelled `absorbed` (variable name, a bar, the count) and `(G categories)`, and no closing rule |
| B | 10 | GQOYSS (36 blocks in one log, no data) | an `Absorbed variable: g` line beside `No. of categories = G`; padded `F`; thousands separators; `Coef.`, `Std. Err.` | none |
| C | 13 | YL87YD (7 blocks, no data) | as B with a compact `F(k, d)`; `Coefficient`, `std. err.` | none |

(Packages with a printed block, by the layout of the header's first lines. Blocks in loops count once per package.)

**Only layout A is printed.** It is the plurality of the packages, and the only layout with data in the open list, so
the only one whose every digit can be checked. NNRVNC's blocks, 17 of them (4 robust and 13 clustered), reproduce
character for character (`tests/unit/logderived/test_areg_logs.py`). A log in layout B or C matches the engine in
every number and fails the headline comparison on the header lines (one more line, and `F(` followed by a space).
Choosing the layout by release is a separate change: `--release` accepts only 13 today.

An invented example of what the engine prints (values are the engine's output for invented data, 240 rows):

```text
note: inv omitted because of collinearity

Linear regression, absorbing indicators           Number of obs   =        240
                                                  F(   4,     16) =      17.14
                                                  Prob > F        =     0.0000
                                                  R-squared       =     0.6301
                                                  Adj R-squared   =     0.6053
                                                  Root MSE        =     1.0027

                                     (Std. Err. adjusted for 17 clusters in c)
------------------------------------------------------------------------------
             |               Robust
     outcome |      Coef.   Std. Err.      t    P>|t|     [95% Conf. Interval]
-------------+----------------------------------------------------------------
          x1 |    .550641   .0667337     8.25   0.000      .409172    .6921101
          x2 |  -.7081892    .167432    -4.23   0.001    -1.063129   -.3532491
         inv |          0  (omitted)
             |
           f |
          2  |   .5358681   .1604326     3.34   0.004     .1957663      .87597
          3  |  -.1765988   .1684767    -1.05   0.310    -.5337534    .1805558
             |
       _cons |   1.252848   .1360336     9.21   0.000     .9644697    1.541226
-------------+----------------------------------------------------------------
           g |   absorbed                                      (12 categories)
```

Layout facts, each from NNRVNC:

- The header's right block starts in column 51: label field of 16 characters, `=`, value right-aligned in 11.
  `F(` takes the numerator degrees of freedom in 4 characters and the denominator in 7, `Prob > F` 4 decimals,
  the three fit statistics `R-squared`, `Adj R-squared` and `Root MSE` 4 decimals (`Root MSE` is `%.4f` even
  when it is in the thousands).
- The coefficient table is the shared one in its older form (`legacy`: `Coef.   Std. Err.`), name column 12 wide,
  a factor's levels under the factor's name with no base-level row, a lone level on a plain row.
- A level of a factor is named by its number, whatever value label the variable has (two value-labelled factors
  print as `2.name`). The engine sets the labels aside while it draws the table.
- A name needing abbreviation follows the coefficient-table rule of every estimator (regress.md, "Long names in the
  name column"): a name ending in two or four digits keeps them (`harvest~2006`, `district_~08` for invented names of
  the same shape), and a suffix grows until no other variable in memory matches. In an `areg` table, a table exactly
  as wide as the line (13-character names, 79 columns at `linesize 80`) abbreviates instead of widening; that is a
  switch of `ose/table.py` (`exact_fit_abbreviates`) that only `areg` sets, and other estimators still refuse that
  width.
- The omission notes (`note: x omitted because of collinearity`, no final period) come before the blank line that
  opens the block, one per omitted column in varlist order. The wording table covers the newer period.
- The cluster note `(Std. Err. adjusted for G clusters in c)` is right-aligned to the table's width. The number of
  clusters prints with no thousands separator (4YXPHO: 1144 to 1282 clusters print as four digits in a row).
- The footer row is the absorbed variable's name right-aligned in the name column, a bar, three spaces and the word
  `absorbed`; the count in brackets, `(G categories)`, is right-aligned to the table's right edge. So the row is as wide
  as the rule above it for every count, and only the opening bracket moves with the number of digits. One rule covers
  every footer the logs show: 22 and 23 (NNRVNC, 2 digits), 166 to 852 (4YXPHO, 3 digits) and 1,222 to 1,282 (4YXPHO,
  4 digits), with name columns of 22, 26 and 27 characters (`footer_row`; `test_4yxpho_footer_rows_equal_the_log`
  rebuilds all 26 rows of that log, and the 17 of NNRVNC were already character-for-character).

### 4YXPHO: what its 26 blocks show and what they still need

4YXPHO (CC0 1.0; log 3178525; do-file 3178576; data 3178523 and 3178522) prints 26 `areg` blocks in this layout, every
one as `xi: areg ... i.v ..., robust cluster(c) absorb(v)` with the same cluster variable `c`. Counted by their printed text: 5 absorb
a district variable (166 or 183 categories) and 21 absorb the cluster variable itself (293 to 1,282 categories); the
cluster counts are 293 to 1282. Run whole on the deposited files, the do-file now stops at its first estimation: `xi:` builds
(`xi.md`), and the first `reg` (do-file l.25) refuses in `regress` (an all-zero indicator in a clustered fit). Nothing
after it is reached, so the `areg` blocks are replayed one by one on their own `use` (do-file lines 17 to 691), each through its
own `xi:` line.

What stops each block today, and what the replay shows:

| Element | Blocks | State |
| --- | ---: | --- |
| `xi:` prefix on `areg` | 26 | built: the replay runs each block's own `xi:` line; its map lines equal the log's; see `xi.md` |
| every absorbed category inside a cluster (`absorb(c) cluster(c)`, the cluster variable itself) | 21 | built (see "Small-sample factors"): the two 4-digit blocks without omission notes (l.2143, l.2175) equal the log in every character, and the other 19 differ only in the elements named in the other rows |
| `F` and `Prob > F` printed as missing (`.`) | 18 | built (see "Singular covariance"): the cluster covariance of the slopes is singular, and the log prints `F(r, df) = .` with r its rank. The 6 blocks that are not joint-omission blocks (l.341, 2891, 3043, 3399, 3684, 4508) equal the log from the title through the footer row but for `(empty)`; the other 12 stop earlier, on the joint omission |
| omission notes in two batches, and a plain indicator with no row printing `(omitted)` | 5 district blocks and most others | not built; see the first rows below |
| which of several exactly collinear indicators is omitted | 16 blocks, 3 of them district blocks | refused. In 13 of the 16 the log omits a lower-numbered one of the collinear state indicators where the engine would omit the highest-numbered; the other 3 agree. Rule not derived |

Beyond the footer, a block with none of those elements has not been found: the only blocks whose every table row and
header line equal the log are the 4-digit 1,282-category pair above, which print now that the limit is 9,999 and
`absorb(c) cluster(c)` is built. The two
district blocks l.2968 and l.3794 equal the log in every header line, coefficient row, cluster note and the footer row;
what differs is the two things named: the log prints its omission notes in two batches (the indicators with no row,
then the columns collinear after absorbing) where the engine prints one list in varlist order, and a plain indicator
with no row in the fit is `(omitted)` there where the engine prints `(empty)` (the engine's `(empty)` is the
factor-level rule of NNRVNC). The other three district blocks differ in the kept set, so every number differs.

## Method

N rows, G absorbed categories (distinct non-missing values of `g` in the fit sample), K kept regressors, `xbar_g`,
`ybar_g` the category means.

```text
slopes           b = argmin sum (y - ybar_g - (x - xbar_g) b)^2          within transformation, no constant
constant         _cons = mean(y) - mean(x) b                              grand means
residuals        e = (y - ybar_g) - (x - xbar_g) b ;  RSS = sum e^2
TSS              sum (y - mean(y))^2
R-squared        1 - RSS / TSS                                           the model with one indicator per category
residual df      df_a = N - K - G                                        the categories count
Adj R-squared    1 - (1 - R-squared) (N - 1) / df_a
Root MSE         sqrt( RSS / df_a )
```

Columns the within transformation leaves with no variation, or that the earlier kept columns (after the
transformation) explain, are omitted: the rule `xtreg, fe` uses (`omit_collinear`), applied in varlist order. A
regressor constant within every category (a category-level variable) is omitted with the note, as are
indicators of empty levels.

**Omitted columns: only determined choices print.** Two kinds of omission leave no choice: a column with no
variation inside the categories (its own within part is zero), and a column that earlier columns explain before
absorbing (the varlist-order rule `regress` uses). A third kind does: several columns, each varying inside some
categories, that are collinear only together with the categories. Invented example: categories that hold either
`v == 1` only or a mix of `v = 2, 3, 4`, so `2.v + 3.v + 4.v` is constant within every category. Omitting `4.v` gives
`3.v` the coefficient `b3 - b4`, omitting `2.v` gives it `b3 - b2`, and on the test data those differ in sign. In
4YXPHO's 16 blocks with such a set, the log omits another member than the engine's varlist-order rule would in 13
(always a lower-numbered state indicator). The rule is not derived, so a fit with this kind of omission is refused,
printed or quiet; the other two kinds print as before. In 4YXPHO this leaves the two district blocks that equal the
log in every table row printed, and refuses the three that differed in the omitted indicator.

**Standard errors.** Write `phi_i` for row i's influence on the coefficients `(b, _cons)`:

```text
slopes     (xw_i' A^-1) e_i            xw = x - xbar_g, A = sum xw xw'
_cons      e_i ( 1/N - xbar' A^-1 xw_i )      xbar = grand mean of x
```

(the constant is `mean(y) - xbar' b`, so its error is the mean residual less the slopes' error carried through the
means). Then

```text
robust     V = N / df_a  *  sum_i phi_i phi_i'                      df_t = df_a
cluster    V = C/(C-1) * (N-1)/df_a  *  sum_c ( sum_{i in c} phi_i )( sum_{i in c} phi_i )'      df_t = C - 1
```

`C` is the number of clusters. `t` and the confidence intervals use `df_t`; the table's `F(K, df_t)` is
`b' V_slopes^-1 b / K`.

### Small-sample factors: the two conventions, and which one the logs print

The brief for this estimator asked for both conventions of the absorbed categories, with the logs deciding:

| | counted (built) | uncounted |
| --- | --- | --- |
| residual df, adjusted R-squared, root MSE | N - K - G | N - K - 1 |
| robust factor | N / (N - K - G) | N / (N - K - 1) |
| cluster factor | C/(C-1) (N-1)/(N-K-G) | C/(C-1) (N-1)/(N-K-1) |

NNRVNC settles it (`test_the_uncounted_convention_does_not_give_the_printed_digits` and the 17 character-for-character
blocks): with the categories counted every standard error of the robust fit with 790 observations and 22 categories
rounds to its printed cell, the uncounted factor gives different printed digits for
most rows (it is smaller by sqrt(732/788), about 3.6 percent), and the printed `Adj R-squared` and `Root MSE` follow
N - K - G (the uncounted adjusted R-squared differs in the fourth decimal). The 13 clustered fits (72 clusters in 9 of
them, 56 in 2, 17 in 2; 21 to 40 absorbed categories) agree with the counted factor in every printed digit. The first
of them is partly nested: of its 23 absorbed categories 3 hold a single cluster and the others hold several, and a
cluster holds one category or, for a few, two.

Absorbing the cluster variable itself (`absorb(g) cluster(g)`, one category per cluster) uses the same factor: 4YXPHO
prints it in 21 blocks (293 to 1,282 categories and clusters), and the two of them that print a number for `F` and have
no omission notes (l.2143 and l.2175, 3,310 and 3,309 rows) equal the log in every printed digit with the counted
categories, with residual degrees of freedom C - 1 for the t and F tests. (The earlier refusal of this form said no log
with data separated the factor; YL87YD printed it without data.) What stays refused: every absorbed category inside a
cluster that holds several categories (clusters coarser than the categories), which no log with data shows. Partial
nesting is allowed: NNRVNC prints it.

### Singular covariance

A clustered fit can have a slope covariance of rank r below K while every standard error stays positive: for example a
regressor whose within part lies inside a single cluster, whose score that cluster's normal equation sets to zero
(`one_cluster_data` in `tests/unit/test_areg.py`). The engine takes r with the shared rank rule (`covariance_rank`, unit
scale, a rank that changes across a 32-fold tolerance band refuses). Then:

```text
header        F(r, df_t) = .        Prob > F = .           e(F) missing, e(df_m) = r
Root MSE      sqrt( RSS / (N - r - G) )
unchanged     coefficients, standard errors, t, P, intervals, R-squared, Adj R-squared (N - K - G)
```

Evidence: 4YXPHO, six `absorb(c) cluster(c)` blocks (382 and 1,222 to 1,233 categories, from about two thousand to about forty thousand rows). The
printed numerator is the engine's rank in all six: K - 1 in five and K - 2 in l.4508. Root MSE on N - r - G equals the
printed digits in all six, and on N - K - G it does not in any (l.4508, rank K - 2, separates the two most).
Adj R-squared on N - r - G would differ in the fourth decimal in four of the six, and the
log prints the N - K - G value. This mix was found by comparing with the log, not predicted. Before this the engine
printed `b' V^-1 b / K` from the singular matrix, and refused only because that number was wider than the header
cell (about 1e11 to 1e15 here). A narrower one would have printed.

A robust (unclustered) fit with a singular covariance refuses: no open log prints one.

### Factor variables

`i.v` terms take their levels from the rows that `if` and `in` keep and that have a value of `v`, **before** rows with a
missing value in another variable are dropped. The lowest of those levels is the base. A level that then has no row in
the fit appears as `(empty)` (with the note), and a level the `if` itself removes does not appear. A factor with a single
such level has no base: its one column is all ones, collinear with the constant, and prints as a plain `L.name` row `(omitted)`
with the note. Terms other than a plain `i.v` (interactions, `ib#.v`, `c.`) use the levels of the fit rows, and the engine
refuses them when a factor in them has a level with no row in the fit. NNRVNC shows the rule for a plain `i.v` in 2
blocks with empty levels and 7 blocks with a lone level omitted.

## Stored results

`e(cmd)` is `areg`, `e(absvar)` the absorbed variable. Also stored: `e(N)`, `e(df_m)` (K), `e(df_r)` (`df_t`),
`e(df_a)` (N - K - G), `e(k_absorb)` (G), `e(F)`, `e(r2)`, `e(r2_a)`, `e(rmse)`, `e(rss)`, `e(mss)`, `e(vce)`,
`e(vcetype)`, `e(N_clust)` and `e(clustvar)` for a clustered fit, `_b[]` and `_se[]`.
Whether Stata stores the same names is not witnessed for `df_a`, `k_absorb`, `absvar` and `mss`: no open log reads
them. `e(df_a)`, `e(k_absorb)` and `e(mss)` therefore refuse when a do-file reads them (`e(df_a)` here holds
N - K - G, which a reader could take for the absorbed degrees of freedom); `e(absvar)` is readable.

Readers that no log witnesses refuse by name, each with a test (`tests/unit/test_areg.py`):

| Reader | Refusal |
| --- | --- |
| `predict` with any statistic, including `d` and `xbd` | `predict after areg` |
| `test`, `testparm`, `lincom` | `... after areg` |
| `margins` | refuses (only regress and logit) |
| `esttab` on screen, to `.tex`, to `.rtf`; `estout` | `esttab model m from areg` |
| `coefplot` | `coefplot after areg` |
| `outreg2`, `outreg` | refuse (stored regression required) |

`estimates store` and `eststo` keep the fit.

## Independent check

`tests/unit/areg_reference.py` shares no code with `engine/ose/`. It fits `y = X b + D a` on the full matrix with one
0/1 column per category by `np.linalg.lstsq` (not the within transformation), drops columns by its own pivoted rank
test, takes the constant as the share-weighted mean of the category effects (weight zero on the slopes, N_g / N on
category g) with its variance read from the full-model covariance, and writes its own robust and cluster sandwiches
with both small-sample conventions.

Largest relative difference between the engine and the reference, per statistic (coefficients and standard errors
over every row of the table, including the constant):

| Statistic | 8 invented fits (robust and cluster; one single-row category; a category inside one cluster; clusters inside categories) | 17 blocks on NNRVNC's samples |
| --- | ---: | ---: |
| coefficients | 2.1e-15 | 5.8e-12 |
| standard errors | 2.8e-15 | 2.2e-12 |
| F | 3.6e-15 | 1.4e-13 |
| R-squared | 0 | 5.3e-16 |
| adjusted R-squared | 0 | 5.6e-16 |
| root MSE | 0 | 2.6e-16 |
| residual degrees of freedom | 0 | 0 |

The tests require every difference below 1e-9 (invented data) and 1e-8 (author data).

4YXPHO's blocks, checked the same way (first in a scratch run with two refusals lifted that are now gone: more than
999 categories, and the cluster variable absorbed; the fit is unchanged by them). 12 blocks, 166 to 1,282 categories, N from 1,357 to
8,496 (the five 30,000-row blocks were not run: one indicator column per category is too large): the kept columns equal
the reference's in all 12, and the largest relative differences are

| Statistic | 12 blocks on 4YXPHO's samples |
| --- | ---: |
| coefficients | 3.3e-10 |
| standard errors | 5.4e-12 |
| F (the 7 blocks where the log prints a number) | 1.0e-11 |
| R-squared | 1.2e-15 |
| adjusted R-squared | 1.4e-15 |
| root MSE | 2.6e-16 |
| residual degrees of freedom | 0 |

Of the five blocks of the 12 whose log prints `F` as a dot, four have a numerically singular slope covariance and the
engine's F differs from the reference's by a relative 2.2 to 15 (l.4917, 528, 746, 4695), which is why those F values are
left out of the row; the fifth (l.4172, 852 categories) agrees to 3.0e-10. Blocks by category count: 166 (1), 183 (4),
293, 327, 345, 387 (one each), 852 (1), 1,282 (2).



What this check cannot catch: it uses the same sample, the same omission decision (it makes its own, by rank, and the
tests require the same kept columns), and the same two small-sample conventions as the engine's documentation. If both
conventions were wrong in the same way the check would not show it. What decides the convention is the authors' log,
not the reference. It also shares its reading of `if`/`in` and of factor levels with the engine (both receive the same
design columns from the test).

## Not built, and why

- Layouts B and C of the header (see above), and `F` shown as missing with its degrees of freedom (GQOYSS).
- Plain `areg` (no variance option): no open log prints it. The same formulas would give `s^2 (X'X)^-1` with
  `df_a`; the printed layout (a plain table, perhaps an ANOVA block) is not witnessed.
- Weights, `by` and several absorbed variables (see the refusal table). A string absorbed variable and a string
  cluster variable are accepted: their categories are the distinct values.

Sources: open-list package NNRVNC (doi:10.7910/DVN/NNRVNC, CC0 1.0), the log and the package's data; GQOYSS
(doi:10.7910/DVN/GQOYSS) and YL87YD (doi:10.7910/DVN/YL87YD) for the layouts, the refusals above and the count of
categories and clusters; census counts from the 1,214-package census of 2026-12-04 (counts only).
