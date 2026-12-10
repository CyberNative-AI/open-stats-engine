# esttab tables

Source of the layout: the authors' published CSV files and logs, HNPXO1
(doi:10.7910/DVN/HNPXO1, version 1.0). The reference files are pinned in
`tests/esttab_expected.json` (Dataverse file id, sha256, the path the do-file
writes). The CSV layout comes from these artifacts. The tab-text export
uses the research description of the package's layout documented below.

## Screen tables from posted marginal effects

    esttab model1 model2, se

Each named model must be a stored `margins, dydx() post` result with the
same single, unqualified coefficient. The model number appears above its
estimate and standard error. The table displays three significant digits
and each model's estimation sample count, `e(N)`. It wraps to the session's
line width with `> ` on continuation lines.

Dataverse log 3823737, lines 75–96, supplies the layout. The saved
covariance supplies the standard error. Stars use two-sided normal
probabilities at the default cuts of 0.05, 0.01 and 0.001.

## Screen interval table from one posted contrast

`esttab` with the one option `ci`, no model names and nothing else prints the active
result of one `xlincom ..., post` contrast. The table is 38 characters
wide: the label column is 12, the model column 23 and the star slot 3.
The model heading is `(1)` over `.`, the coefficient has three
significant digits with stars from the t distribution on the fit's
residual degrees of freedom (`*` below 0.05, `**` below 0.01, `***`
below 0.001), and the 95% interval prints below it as `[lower,upper]`
with the same three-digit format, then `N` and the note
`95% confidence intervals in brackets`.

It returns the matrix `r(coefs)`, one row named after the coefficient
(`lc_1`) with columns `b`, `ci_l`, `ci_u` and `p` at full precision. The
matrix carries the column equation name `active`, which `matrix list` prints
above the columns. The QQGCLX author log witnesses the table and the matrix
16 times (topics 1-8, two arms, log lines 1489-3340).

Every printed value must have a magnitude from 0.001 up to 0.9995; larger or
smaller values, other options and other active results refuse.

`esttab, se` with no model names after the same kind of posted contrast prints
the standard-error form of that table, 28 wide: label 12, cell 13, star slot 3.
The heading is `(1)` over `.`; the coefficient has three significant digits
with trailing zeros kept (`0.0300`, `-0.00667`) and the stars above; the
standard error follows in parentheses; then `N`, the note `Standard errors in
parentheses` and the star legend. It returns `r(coefs)` with one row named after
the coefficient and the columns `b`, `se` and `p`, again under equation
`active`. The QQGCLX author log witnesses it 8 times (topics 1-8, log lines
1425-3300); its `b`, `se` and `p` are the columns of the 8 x 3 matrix the log lists.
The coefficient and the standard error must have a magnitude from 0.001 up to
0.9995; everything else refuses.

## Screen tables from titled logit estimates

    eststo, title("Baseline"): quietly logit purchase income
    eststo, title("Adjusted"): quietly logit purchase income age
    estout, cells(b(star fmt(%9.3f)) se(par fmt(2))) label ///
        varlabels(_cons Intercept) title(Purchase models) ///
        stats(N ll aic bic, label(Sample "Log likelihood" AIC BIC)) ///
        starlevels(* 0.10 ** 0.05 *** 0.01)

`estout` uses titled logit models for the same outcome in the order
`eststo` stored them. The stored titles head the columns. Variable labels
and explicit `varlabels()` entries replace coefficient names. Each standard
error follows its coefficient in parentheses. Stars use two-sided normal
probabilities, and coefficients absent from a model leave blanks.

The four statistics use three decimals. AIC and BIC use the fitted
log likelihood and rank, with each model's sample size used for BIC.
The layout comes from Dataverse log 6152077, lines 45–94 (3ZVRIQ).
The output fits on screen at the current line width. Other option sets,
file output, and models with omitted or base coefficients refuse.

## CSV from stored fixed-effects estimates

One call shape, from the replication do-files:

    esttab m1 m2 ... using FILE.csv, replace mtitle(m1 m2 ...) se b(%12.4f)
        star(* 0.1 ** 0.05 *** 0.01) s(N r2_a, fmt(%9.0f %9.4f %9.4f)) compress nogaps

All of `mtitle se b star s compress nogaps` must be present with
these values (`compress` and `nogaps` affect screen layout). The CSV accepts
stored `reghdfe` and `clus_nway` estimates; a `clus_nway` model without a
settled `e(r2_a)` refuses (see reghdfe.md, component CR1).

## CSV file format

- Every cell is written `="text"`, cells joined by `,`, lines end in `\n`
  (no `\r`), the file ends with a newline.
- Line 1: empty cell, `(1)` ... `(k)`. Line 2: empty cell, the mtitle words.
- Per coefficient two lines: the coefficient and, on the next line with an
  empty first cell, `(standard error)`. Both `%.4f`. A negative value that
  rounds to zero keeps its sign (`-0.0000`).
- Stars follow the coefficient: two-sided p of t = b/se with that model's own
  `e(df_r)` (clusters - 1); p < 0.01 `***`, < 0.05 `**`, < 0.1 `*`.
- **Base levels and omitted columns** (absorbed by the fixed effects) are
  rows too: `0.0000` over `(.)`, no stars. Every level of a factor shows,
  including the base (`0.zone`, `1.tier`); an interaction shows every level
  combination (`0.zone#0.after` ... `1.zone#1.after`, `0.after#c.span`).
- For the wrapped Table 5 estimates, a positive standard error from covariance repair
  rounds normally, including to `(0.0000)`. An exact zero standard error prints `(.)`.
- A name a model does not have is `=""` over `=""`.
- Row order: each model's names in its own order; a name first seen in a
  later model goes after all names seen so far, `_cons` stays last.
  (Pinned by the authors' tables 2 and 3, where regressors that first appear
  in model 2 land after every row of model 1 and before `_cons`. In our own
  example: if model 1 has `zone` and model 2 adds `span`, the rows are `zone`,
  `span`, `_cons`.)
- Footer: `N` (`%9.0f`, no padding), `r2_a` (`%9.4f`), then
  `Standard errors in parentheses` and `* p<0.1, ** p<0.05, *** p<0.01`.

## Tab-delimited text from stored regress estimates

    esttab short full using results.txt, tab b(3) se(3) label nobaselevels ///
        nomtitles nonumbers eqlabels(none) interaction(" × ") ///
        r2 scalars(N) title("Results") star(* 0.10 ** 0.05 *** 0.01) replace

Name the stored single-equation `regress` models in column order.
`nobaselevels` drops base-level coefficients, including interactions
containing a base level. The remaining coefficient lists must be
identical and retain their stored order. `label` uses available variable
labels, requires value labels for displayed factor levels and prints
`Constant` for the intercept. `interaction()` joins interaction parts
with its text and defaults to ` # `. `eqlabels(none)` suppresses equation
labels. A `.txt` destination requires `tab`. Fixed-width text, other
options and missing output directories produce a refusal.

`title()` adds the opening line. `nonumbers` suppresses the numbered
header row and `nomtitles` suppresses the outcome names. Each coefficient
gets one row for the estimate and stars and a second row with an empty
label and the standard error in parentheses. A blank line separates
coefficient pairs and precedes the statistics. `Observations` always
reports the stored count, so `scalars(N)` adds no second count.
`r2` adds `R-squared` at three decimals. A blank line precedes the
standard-error note and star legend. `replace` permits overwriting
an existing file and prints the file-not-found note for a new destination.

`b()` and `se()` independently take decimal counts from 0 to 15 or a fixed
`%w.df` format with the padding stripped. Omitted formats use three
decimals in this engine. The standard error is the square root of the
stored variance. Exact rounding ties, nonfinite values and a nonzero
coefficient with zero standard error refuse. An omitted or base row
with zero estimate and zero standard error prints zero over `(.)`.
`star()` takes symbol and cutoff pairs in descending order. The default
cutoffs are 0.05, 0.01 and 0.001. Stars are glued to the estimate, and
a row refuses if the two-sided t test using stored residual degrees of
freedom and the normal test give different symbols.

The 9N6PBH author log (Dataverse file 13891995) supplies the regression
numbers and the file-written messages for both exports. The layout
follows a research reading of Ben Jann's estout 3.34 / esttab 2.1.4,
retrieved on 2026-11-27 under the MIT licence. The two blank lines after
a headerless title, preservation
of `-0.000` for a small negative, and LF line endings are our file-format
choices. [Replication package](https://doi.org/10.7910/DVN/9N6PBH),
[estout source](https://github.com/benjann/estout),
[package licence](https://github.com/benjann/estout/blob/master/LICENSE).

## LaTeX from stored estimates

    esttab using FILE.tex, label title("Results") replace se

Without model names, this exports the models saved by `eststo` in storage order.
Explicit model names use the order given. Stored `logit`, `regress`,
`reghdfe` and `margins, dydx() post` results supply the rows. Logit and
posted marginal effects use two-sided normal probabilities for stars.
Linear estimators use their residual degrees of freedom for t tests.

Without `star()`, the stars mark p < 0.05, 0.01 and 0.001. That is the legend
the published logs print after an `esttab` call with no `star()` option: 38
tables in 11 census logs, for example Dataverse log 7077429 line 1035. Every
other legend after such a call traced to a `star()` option wrapped onto the
next log line. The pinned `star(* 0.1 ** 0.05 *** 0.01)` keeps its own cuts.
The digits are this engine's four decimals, not a claim about esttab's default
format.

The file is a LaTeX fragment for `\input` in an article or report. It contains
model numbers and outcome names, coefficients, standard errors in
parentheses on the following row, N, and the two footer lines
`Standard errors in parentheses` and the star legend. `label` substitutes available
variable labels, and `title()` adds a caption. Special LaTeX characters
in text are escaped. Longer tables use a compact type size. `se` is required. The pinned CSV options also work
when their statistics are available. For example, `s()` with adjusted
R-squared requires that each model provide it.

The TeX path also accepts `b(%12.3f)` and `se(%12.3f)` for three decimal
places, the explicit cuts `starlevels(* 0.10 ** 0.05 *** 0.01)`, and
`stats(N r2_a, fmt(0 2) labels(...))` with two row labels. This explicit
footer keeps any stored adjusted R-squared and leaves the cell blank
for a margins post that supplies only `N`.

`order()` puts the listed coefficient names first. A name absent from all
models produces a row with empty model cells. The remaining rows keep
the default order, with the constant last. Use exact names such as `1.treatment` for factor
levels. Wildcards and equation-qualified names refuse.

Use the `nomtitles` flag to omit the outcome-name row and retain model numbers.
An argument to `nomtitles` or a combination with `mtitle()` refuses.
The EX9SDT Main Paper log (Dataverse file 10871674, lines 245–256)
witnesses this flag, a repeated name in `order()`, and the two export notes.
The engine emits each repeated name once, at its first listed position.
The archive supplies the log and leaves the raw LaTeX layout unverified.

`varlabels()` reads alternating coefficient names and labels. Quote a
label with spaces to keep it together. Pairs can label rows inserted by
`order()`. A final name without a label is ignored only if no output row
matches it. To add text under the table, use
`addnotes("First line" "Second line")`. The TeX fragment escapes the note
text like the caption and cell text. An empty `coeflabels()` leaves the
labels as they are. [Ben Jann's estout help](https://repec.sowi.unibe.ch/stata/estout/help-estout.html),
[Ben Jann's esttab help](https://repec.sowi.unibe.ch/stata/estout/help-esttab.html).

Dataverse log 10871675, lines 708–717, witnesses an export over six
posted marginal effects with these options. The log shows the call and
file notes. The file uses the engine's own LaTeX layout.

The archive-backed test uses the existing open 5T2U2K appendix case.
Dataverse log 7240177, lines 408–411, 546–548, 693–696 and 837–840,
witnesses the commands and file notes. The archive log scores the notes.

## RTF from posted statistics

RTF export uses the active results from `estpost summarize` or
`estpost tabulate`. Its log form is witnessed by Dataverse log 2753813,
lines 774–775, 803–804 and 835–836.

## RTF from stored models

    esttab using results.rtf, replace b(2) se label onecell nogap title("Results")

Use explicit model names to select their columns and order. With no names,
the export uses `eststo` storage order. An unnamed call with active
`estpost` results follows the posted-statistics path above. The stored-model
table has a wider label column, centered model columns, and rules above
and below the headings and below the last row.

`b(2) se` displays the stored coefficient and the square root of its stored
variance to two decimal places. Significance stars use each model's
residual degrees of freedom when available and the normal reference
otherwise. `star(* 0.10 ** 0.05 *** 0.01)` sets explicit thresholds.
The standard-error note and star legend appear below the table by default.
`legend` is accepted. `onecell` puts each coefficient and its standard
error on separate lines in the same cell. A coefficient absent from a
model leaves both lines empty. Blank rows separate coefficient groups
unless `nogap` is set. `compress` reduces cell padding.

    esttab full lean using results.rtf, replace label onecell order(group) ///
        b(%8.2f) se(%8.2f) obs r2(%8.2f) star(+ 0.10 * 0.05 ** 0.01)

The stored-model RTF path accepts `%w.df` in `b()`, `se()`, and `r2()`.
Each option sets its own decimal precision. Bare `se` inherits the
coefficient format. Cell text drops the field's alignment padding. A
format outside the supported form or a value that exceeds its specified
field width stops the export and identifies the format. `obs` labels the
stored count `Observations`. The R-squared row is labeled `R2`.

`star()` takes symbol and probability pairs in descending probability
order. It applies the symbol for the smallest cutoff the two-sided
probability falls below. All supported number formats share the same
table layout.

The open YVFD9A appendix case supplies the fixed-format example at
do-file line 123. The published RTF (Dataverse file 6385752) also provides
the cell sequence and text for that example. [Harvard Dataverse replication
package](https://doi.org/10.7910/DVN/YVFD9A), [Ben Jann's esttab help](https://repec.sowi.unibe.ch/stata/estout/help-esttab.html),
[Jann (2007)](https://doi.org/10.1177/1536867X0700700207).

With `label`, available variable labels fill the row labels and model
headings, and `_cons` appears as `Constant`. Use `varlabels()` pairs to
override individual row labels, and `title()` for a caption. Set explicit
model headings with `mtitles("Survey weights" "Equal weights")`.
`collabels(none)` leaves only the model headings. `keep()` selects exact coefficient names and
`order()` puts the named rows first in the given order. Those options
require each name to appear in at least one model. A model with no stored
value for a row leaves its cell empty. `unstack` is accepted for
single-equation models. Multi-equation models and models with unpinned
coefficient results are refused.

The footer always includes the stored observation count. `r2` adds stored
R-squared to three decimal places. A model that stores only a pseudo
R-squared (`logit`) gets an empty `R2` cell. Our reading of the estout
help (the `star()` suboption of `stats()`, which mentions results cells
left empty when a model lacks the statistic;
https://repec.org/bocode/e/estout/estout.html) is that a missing statistic
is left blank. Any other model without a stored
R-squared refuses, because the engine may simply not store it yet. `scalars(ll)` adds a finite, stored
log likelihood using the coefficient format. A fit without a usable log likelihood
refuses that request. Probability-weighted `regress` stores its log
likelihood (see the `regress` record). After analytic weights with
clusters the error names the unpinned log likelihood; coefficients and
standard errors can still be exported without `scalars(ll)`.

`se(a)` (or `se(a3)`) displays standard errors in the automatic format
`a3`, following the rule published in the esttab help under "Numerical
formats". Below 1 in absolute value a number keeps three significant
decimals, so 0.0429371 shows as 0.0429. Above 1 it keeps at least one
decimal place and at least four digits, so 1.23456 shows as 1.235, 12.3456
as 12.35 and 1234.56 as 1234.6. An exact integer shows with no decimals.
Rounding works on the exact decimal value of the stored double.

The help also says that very large or very small numbers switch to
exponential notation, but it gives no cutoffs. It also does not say what
happens when rounding carries into the next power of ten, as 9.99996 does,
or when a value falls exactly halfway. The engine applies the rule only
from 0.001 up to, but not including, 10000, the range its worked examples
cover (0.00123456 and 1234.56). Nonzero magnitudes below the lower bound,
magnitudes at or above the upper bound, a rounding carry or an exact tie
stop the export with an explanation. Bare `se` without `b()` uses that
same `a3` rule for coefficients and standard errors.

`t(fmt)` can accompany `se` and has no effect on the output. We read the
help's main options as assigning `t(fmt)` to t statistics, with `se`
selecting standard errors for those cells. [Ben Jann's esttab help](https://repec.sowi.unibe.ch/stata/estout/help-esttab.html), [Jann (2007)](https://doi.org/10.1177/1536867X0700700207).

The November 26, 2026 corpus census counted 237 RTF export echoes across
34 packages. Eleven followed `estpost` and 226 followed stored models.
These counts measure observed use of the export format.

## File replacement

A successful file write with `replace` to an absent destination prints
`(file NAME not found)` followed by `(output written to NAME)`.
A successful replacement or a first write without `replace` prints only
the output note. An existing file without `replace` returns r(602).
A replay in a fresh directory can therefore print an extra line.

## Unsupported forms

The CSV path refuses `order()`. Only the LaTeX path supports
`addnotes()`. The engine refuses nonempty `coeflabels()`, append,
unsupported formats and missing models. Adjusted R-squared in `s()`
requires a stored value in each model. LaTeX export without model names
requires at least one `eststo` result.

## Needs `e()` from the estimator

`reghdfe` stores `_fullnames` (every coefficient name including base levels,
in varlist order, from `fvars.full_names`) next to `_colnames`/`_b`/`V`.
