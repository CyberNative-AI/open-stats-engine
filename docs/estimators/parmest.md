# Parameter dataset from `parmest`

With `level()` and `norestore`, `parmest` replaces the current dataset with
the parameters of one fitted equation and writes no output. It follows the full
coefficient order, including factor reference levels. Fitted rows take the
estimate from the coefficient vector and the standard error from the square
root of the matching covariance diagonal. Reference rows carry the `b.`
marker, zero estimates and errors, and missing test statistics and p-values.

The columns are `parm`, `estimate`, `stderr`, `dof`, `t`, `p`, and a lower
and upper bound for each requested level in ascending order. Every row gets the
fit's residual degrees of freedom. For a positive standard error, the t
statistic is the estimate divided by its standard error, and the two-sided
p-value uses the t tail at the absolute statistic. Each bound is the estimate
plus or minus the standard error times the t critical value for that level.
The reference rows have zero-width intervals.

This follows Roger Newson's [PARMEST and PARMCIP modules](https://ideas.repec.org/c/boc/bocode/s352601.html)
(SSC S352601, revised 11 July 2022). PARMEST supplies the fit's residual degrees
of freedom and PARMCIP uses them for the intervals. The 95% caps in Figure 4a
of the [HNPXO1 replication package](https://doi.org/10.7910/DVN/HNPXO1) distinguish
the t rule from a normal approximation. The 90% bounds follow the same package
rule and are unplotted in that figure.

The supported form requires explicit integer confidence levels from 0 to 99 and
`norestore`. It refuses other options, fits without residual degrees of
freedom, equation-qualified coefficients, and omitted coefficients.

`insobs N, after(k)` inserts blank rows after the existing observation at
position `k`. Strings become empty and numeric fields become system missing.
See the [command reference](https://www.stata.com/manuals/dinsobs.pdf).
