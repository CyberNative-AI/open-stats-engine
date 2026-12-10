# Romano–Wolf adjusted p-values after robust OLS

`rwolf2` takes parenthesized `regress` models with `robust` or `vce(robust)`.
List one tested variable per model, in the same order, in `indepvars()`.
`reps()` selects the number of pairs bootstrap draws and defaults to 100.

The default tests both tails. The sign in `onesided()` describes the null
hypothesis. `onesided("positive")` tests a nonnegative coefficient using the
lower tail, and `onesided("negative")` tests a nonpositive coefficient using the
upper tail. The Model p-value uses the original regression's HC1 standard error
and residual degrees of freedom. [Author's command help](https://raw.githubusercontent.com/damiancclarke/rwolf2/main/rwolf2.sthlp).

For each replication, the engine draws rows with replacement from the union of
the estimation samples. Each model takes the first draws eligible for its sample
until it has its original number of rows. This gives each model a pairs bootstrap
of its own estimation sample. The shared draws preserve dependence across
overlapping samples and give models with identical samples identical draws.
Each replicate uses the difference between the resampled and original
coefficients, divided by the resample's HC1 standard error. Two-sided tests
compare absolute statistics, and lower-tail tests reverse the sign before
comparison. [Clarke, Romano, and Wolf (2020), §2.2](https://doi.org/10.1177/1536867X20976314).

A resample can lose a control, for example a rare dummy drawn as all zeros. The
replicate then keeps the tested variable and a linearly independent subset of the
other columns in design order. The tested coefficient and its HC1 error do not
depend on that choice, and the degrees-of-freedom factor uses the rank. A
replicate in which the tested variable itself is collinear stops the command.

The Resample p-value counts individual bootstrap statistics at least as large as
the observed statistic, adds one, and divides by the number of draws plus one.
The adjusted calculation orders the oriented observed statistics from largest
to smallest and compares each against the bootstrap maximum over that hypothesis
and those remaining. It takes the running maximum of the resulting probabilities
to enforce monotonicity. [Romano and Wolf (2005)](https://doi.org/10.1198/016214504000000539) ·
[Romano and Wolf (2016), §4](https://econ.uzh.ch/apps/workingpapers/wp/econwp219.pdf).

The two resampling columns use the engine's NumPy generator. They vary by draw
and are expected to differ from Stata's draws. The engine initializes the
generator for each invocation using a recorded `set seed` value when supplied,
and from the fixed value 20261126 otherwise, so the same do-file prints the same
resample columns on every run. A dependent variable name longer than 15
characters refuses, because no log shows how its row is printed.
The independent test uses a second generator and separate OLS fits and checks
both columns at 5,000 draws within Monte Carlo error.

The command saves `e(RW)` with one row per model in input order and three columns
in display order. Models with undefined p-values and draws with undefined
statistics stop the command. Weights and additional model or resampling options
are outside the supported form. [Author's command help](https://raw.githubusercontent.com/damiancclarke/rwolf2/main/rwolf2.sthlp).
