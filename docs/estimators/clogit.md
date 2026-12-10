# Printed conditional logit

`clogit y x1 x2 i.period [if] [in], group(panel)` fits a conditional
binary logit and prints its iteration log and coefficient table. It
accepts plain numeric regressors and one optional `i.` factor. The row
qualifiers and complete-case selection run before dropping groups whose
remaining outcomes are all zero or all one. The drop note counts those
groups and their rows. The multiple-positive note signals more than one positive outcome within
a retained group. A counts-only census pass (12-03) found 97 drop notes
in 16 logs. All 97 break after the word "or", with first lines from 56 to
68 characters, and one uses the singular "group". The break is
therefore fixed text, not a width wrap. When every group is dropped the
command refuses, because no open log shows that message.

## Getting the printed iterate

A pooled logit with an intercept on the retained rows provides the initial
slopes. The conditional fit discards that intercept and evaluates the
[shared conditional likelihood](xtlogit-fe.md) at those slopes for
iteration zero. The shared maximum-likelihood step and stopping rules in
`ose/ml.py` then give the printed sequence. A zero start followed by the
same step rule gives different iteration counts and coefficients in the
last printed digits.

The coefficient table uses the final displayed iterate and the inverse
of its observed information. It prints two-sided normal tests and 95%
normal intervals. The likelihood-ratio statistic is `2 * (ll - ll0)`,
where `ll0` is the conditional likelihood with all slopes zero. The
pseudo-R-squared is `1 - ll / ll0`. Both evaluations use the same retained
rows and group event totals.

One witness has a separation direction. Its likelihood improves as a
slope goes to negative infinity. The finite printed coefficient and
standard error describe the optimizer at its stopping point. The
quiet panel estimator retains its tighter finite-solution check.

## Checks

The private log-derived fixture reads the pinned data, script and log,
runs the two authored fits and compares the transcript after normalizing
CRLF to LF. Its independent calculation builds the retained sample from
the published filter, enumerates each group's possible outcome subsets
and starts from a pooled score root computed with SciPy. It applies the
shared step and stopping rules to the enumerated likelihood with a
separate Newton solve. Both paths stop on the same iteration. [Published replication deposit](https://doi.org/10.7910/DVN/H0TT9U)

| Retained design rank | Largest absolute coefficient difference | Largest absolute standard error difference |
| --- | ---: | ---: |
| 7 | < 8.8e-14 | < 6.4e-15 |
| 16 | < 9.7e-11 | < 7.0e-8 |

The independent null likelihood is the negative sum of the logs of the
numbers of allowed subsets. The exact transcript comparison covers the
likelihood-ratio and pseudo-R-squared headers in both fits.

Weights, odds ratios, alternate covariance, offsets, alternate group
syntax and other factor forms raise `Unsupported`. Incomplete numerical
fits also raise `Unsupported` before emitting a table. The witnessed
surface is the printed command and its coefficient record.
