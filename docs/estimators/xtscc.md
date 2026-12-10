# Panel fixed effects with Driscoll–Kraay standard errors

`[eststo:] xtscc y x … i.year [if …], fe` uses the declared panel and time
variables. A DTA file can supply a saved declaration, or `xtset` can set it
in the session. The last regressor must be the declared time variable with
an `i.` prefix. The estimator uses complete cases, unit time steps, and
consecutive periods across the sample. Individual panels may be unbalanced.
The scope is the unweighted within fit with the default lag. Pooled fits,
explicit lag options, weights, and other options raise `Unsupported`.

## Estimate and covariance

For each column and the outcome, subtract its panel mean and add its
grand mean over observations. The regression design includes all sample
year indicators and an intercept before omission. Determine rank by SVD
of the transformed design. On its **unscaled** Gram matrix, sweep the
largest remaining diagonal first. Among diagonal entries within a relative
\(10^{-10}\) of the largest, take the first in varlist order, with years
in ascending order and the intercept last. This keeps near ties from
changing the chosen basis with roundoff. Solve the retained regression
by QR. The table displays the full year support, including the years
omitted from the fit.

The within \(R^2\) is one minus the ratio of the residual sum of squares
to the outcome's sum of squares after removing panel means. The Driscoll–Kraay covariance
uses the sum of residual scores at each period. With \(T\) distinct sample
periods, the default lag is
\(L = \lfloor 4(T/100)^{2/9} \rfloor\), capped at \(T - 1\).
For separation \(j\) through lag \(L\), use the Bartlett weight
\(1 - j/(L+1)\). More distant pairs have weight zero. Multiply the resulting
sandwich covariance by \(T/(T-1) \cdot (N-1)/(N-K)\), where \(N\) is the
number of observations and \(K\) is the rank of the fitted design, including
the intercept if retained. Coefficient tests and 95% intervals use the
Student \(t\) distribution with \(T-1\) degrees of freedom.

[Driscoll and Kraay (1998)](https://doi.org/10.1162/003465398557825) ·
[Hoechle (2007), section 4.4](https://doi.org/10.1177/1536867X0700700301) ·
[Newey and West, technical working paper](https://www.nber.org/papers/t0055)

## Model F and display precision

Select the independent slope restrictions by sweeping the largest remaining
diagonal of their unscaled covariance. Determine rank from the Bartlett-weighted
score factor, bounded by \(T-1\) because the regression score sums to zero.
Solve the Wald quadratic on the retained block using a QR decomposition of
that factor. The F statistic divides by retained rank. The header uses the
older layout's count of fitted slopes and \(T-1\). The printed probability
uses the retained rank and \(T-1\).

The F display uses two decimal places, switching to scientific notation with
two mantissa decimal places when the fixed form exceeds the field's ten
characters. Estimate the condition \(\kappa\) of the retained covariance as the
squared two-norm condition of its score factor. Refuse the entire command
when \(100 \kappa \, 2^{-52}|F|\) is at least half the unit of the last displayed
digit. The factor of 100 is a judgment for a conservative precision screen.
An unresolved F produces an error and leaves no table or newly stored fit.

## Checks on published and invented data

The [UYWSDC replication package](https://doi.org/10.7910/DVN/UYWSDC) includes
two calls, on do-file lines 113 and 378. Each uses 1,069 observations in
57 groups over 42 periods and takes the default lag of 3. The first basis
retains the intercept and omits 1977. The second retains 1977 and omits the
intercept. Both bases reproduce all 306 coefficient-table numbers per call.
An independent dense projection agrees with the engine covariance within \(3.01\times 10^{-12}\) and \(3.69\times 10^{-11}\), respectively. An
invented-panel
dense observation-pair calculation agrees within \(1.55\times 10^{-15}\).

Both joint slope covariance matrices have rank 41. The first F computes to
28,454,316.26 with a retained covariance condition near \(2.71\times 10^9\).
Its scientific-notation field agrees with the author table. For the second
fit, a score QR and an extended-precision covariance calculation agree within
0.001 points. The result exceeds the author's by 10.36 points, or 4.7 parts
per million. The retained covariance condition
is about \(1.55\times 10^{11}\). Even \(\kappa 2^{-52}\), before applying the safety
factor, gives a relative noise estimate of \(3.4\times 10^{-5}\). The command
refuses because the fixed-point field calls for hundredths.

The census has 62 fixed-effects tables with the older `Std. Err.` heading
and zero with the newer `Std. err.` heading. Each has five header lines, a
covariance heading, a coefficient heading and three rules. There are zero
post-table notes. The renderer uses the older layout. Both plain-text
witnesses have 87-column tables.
