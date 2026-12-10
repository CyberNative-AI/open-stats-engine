# ttest, two groups: `ttest v [if] [in], by(g)`

**Status (2026-11-25):** implemented in `engine/ose/commands/ttest.py`. Source: the open case
`dv-5T2U2K-Replication_Appendix` (doi:10.7910/DVN/5T2U2K, CC0 1.0): four `ttest v, by(g)` tables, g a 0/1
variable without value labels, groups of 230 to 1,513 observations.

## Algorithm

Rows with v or g missing are dropped, then `if`/`in`. The two levels of g, ascending, are groups 1 and 2.

| Row | Mean | Std. err. | Interval |
|---|---|---|---|
| each group, and Combined | x̄ | s/√n, s with n−1 | x̄ ± t(0.975, n−1)·se |
| diff = mean(1) − mean(2) | x̄₁ − x̄₂ | s_p·√(1/n₁ + 1/n₂) | diff ± t(0.975, n₁+n₂−2)·se |

s_p² = ((n₁−1)s₁² + (n₂−1)s₂²)/(n₁+n₂−2), the pooled (equal-variance) estimate. t = diff/se on n₁+n₂−2 degrees
of freedom; Pr(T < t), Pr(|T| > |t|) and Pr(T > t) from Student's t (scipy `t.cdf`/`t.sf`). This is the textbook
pooled two-sample t test (for example Snedecor and Cochran, *Statistical Methods*, ch. 6).

`r()`: N_1, N_2, mu_1, mu_2, sd_1, sd_2, sd (combined), se (of diff), t, df_t, p_l, p, p_u, level.

### The Combined row is the two groups merged

Each group gives (n_g, x̄_g, SS_g), its own plain double mean and sum of squared deviations from that mean. The
Combined row uses n = Σ n_g, x̄ = Σ n_g x̄_g / n and SS = Σ (SS_g + n_g (x̄_g − x̄)²), then s = √(SS/(n−1)) and the
same se and interval as a group. It is not a second pass over the pooled rows. The two agree up to rounding, so on
ordinary data nothing printed moves: the engine's transcripts of the open cases 5T2U2K, AZEOHU and EX9SDT (22
two-sample blocks) are byte for byte the same before and after, and on generated samples (37/52, 5/400, 230/1513 and
2/2 observations) the Combined sd agrees with exact rational arithmetic to 1e-13 relative. They part
only when every value agrees to the last bits. The open case NNRVNC has two such blocks, where the printed Combined
sd is a few units of 1e-16 or 1e-15 of rounding dust: the merge reproduces both blocks' se and sd cells, and a pass
over the pooled rows prints an sd about twice the logged one in the first block (in every one of 100,000 shuffled row
orders, tried before this change).
Limit: two data points of one package. The merge is the general rule; no other source separates it from other
summation orders on such data.

### Group labels

If the `by()` variable has value labels, the first column prints each group's label, right-aligned in the same
8 characters as an integer, and the `diff = mean(a) - mean(b)` line uses the same text (the two NNRVNC blocks print
short word labels for the levels 0 and 1). A label is only used as text. The command refuses, and never cuts,
when an observed level has no label (or an empty one), when a label is wider than 8 characters, contains non-ASCII
or control characters, or when the variable names a label set that is not in the file. No open log shows any of
those cases. Labels of levels that are not in the sample are not read.

## Layout (pinned by the four blocks)

Title `Two-sample t test with equal variances`, 78-character rules, group column 8 wide, Obs `%8,`-style with
thousands commas, five number columns 12 wide in automatic `%9.0g`. The `diff =` line has `t = ` and `%8.4f` ending
at column 78; `Degrees of freedom = ` and `%8.0f` likewise; p-values `%6.4f`. Column headers in the newer
lower-case form (`Std. err.`, `conf. interval`).

## Refused (Unsupported, not guessed)

One-sample forms (`v==#`), `unequal`, `welch`, `level()`, `reverse`, weights, `by:` prefix, several
variables, string variables, a `by()` variable whose value labels do not all fit (see "Group labels"), a group value
that is not an integer of at most 8 digits (unlabelled), other than exactly two groups, a group with fewer than two
observations. Each has its layout or error text unwitnessed.

## Checks

- `tests/unit/test_ttest.py`: (1) exact `Decimal` arithmetic for diff, pooled se and t on three generated samples
  (n = 37 and 52), agreeing to 1e-12. (2) On 2 degrees of freedom, the closed-form Student-t distribution
  F(t) = ½ + t/(2√(2+t²)) gives all three p-values with no scipy: agreement to 1e-12. (3) The authors' data and log:
  all four blocks reproduce the log text byte for byte. (4) Every refused form raises Unsupported.
- `tests/unit/test_ttest_by.py`: invented data. The label column and the `diff =` line, a label of exactly 8
  characters, the label refusals, and the Combined sd on ordinary data against exact rational arithmetic, with a
  plain-Python merge reference written apart from the engine.
- A private log-derived test replays the two NNRVNC blocks from the package's own values (group rows, Combined row,
  diff row and label column). A Combined row computed over the pooled rows fails it.
- Harness: `dv-5T2U2K-Replication_Appendix` goes from 57 to 63 matched commands; its next stop is `esttab, label`.

## Differences from an independent implementation

No second statistics package is installed on the host (no R, no statsmodels). The independent checks are the exact
Decimal arithmetic and the closed-form 2-df distribution above, and the authors' printed tables (seven significant
digits, four decimals for t and p): no difference at printed precision.

## Paired t test with `ttest a==b [if]`

The open case `dv-EX9SDT-Appendix` supplies 15 paired tables, ten with filters. Its case manifest pins the
authors' data and log. [Replication package](https://doi.org/10.7910/DVN/EX9SDT)

Use the same observations in all three rows. Keep rows that satisfy the filter and have values for both numeric
variables, and form `d = a − b` within each row. For each of `a`, `b`, and `d`, the table reports the mean,
sample standard deviation `s` (denominator `n − 1`), standard error `s/√n`, and the interval
`mean ± t(0.975, n − 1)·SE`. The test uses `t = mean(d)/SE(d)` with `n − 1` degrees of freedom. The reported
p-values are the lower tail at `t`, twice the upper tail at `|t|`, and the upper tail at `t`.
[NIST, Analysis of paired observations](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm)

The variable column is eight characters wide. When a name needs shortening, try a prefix, `~`, and the shortest
suffix that distinguishes the name from all dataset columns. If no such abbreviation fits, print the first six
characters and `..`. The equation below the table allows up to 16 characters for each name, keeping
the first 14 characters and the final character with `~` between them when shortened.

The paired command reports the two sample sizes, means and standard deviations in `r()`, plus `sd` and `se`
for the differences, `t`, `df_t`, `p_l`, `p`, `p_u` and `level`. It refuses options, weights, `by:` prefixes,
string variables, fewer than two complete pairs, and a zero standard error. The one-sample form is unsupported.

On three invented samples of 47 pairs, the largest absolute difference from SciPy 1.18.1 was zero for `t`,
degrees of freedom and all three p-values. The largest difference between a printed interval bound and the
unrounded reference was `4.29e-8`. All 15 witness tables match byte for byte after line-ending normalization.
[SciPy `ttest_rel`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html)
