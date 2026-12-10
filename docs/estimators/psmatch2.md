# Estimator record for `psmatch2` with logit scores

The algorithm is based on the supported matching modes in
[Leuven and Sianesi's psmatch2](https://ideas.repec.org/c/boc/bocode/s432001.html),
version 4.0.12 as pinned by the
[HNPXO1 replication package](https://doi.org/10.7910/DVN/HNPXO1).
The engine implements the algorithms independently.

The command accepts a binary treatment and plain numeric covariates. The
supported option sets all include `common logit`.

| Additional options | Weight rule |
|---|---|
| `radius`, `caliper(c)`, `ties`, and `noreplacement` | Each treated observation distributes its unit weight equally over all controls in its radius. Controls can receive shares from multiple treated observations. |
| `caliper(c)` and `ties`, with one or two neighbors | Choose the nearest controls by absolute score difference within the strict caliper. Each chosen control receives an equal share for that treated observation. A one-neighbor match shares its weight across tied nearest controls. |
| `kernel` | Epanechnikov weights with bandwidth 0.06. A control at distance \(d\) receives a share proportional to \(1-(d/0.06)^2\) inside the bandwidth. Each treated observation with a match allocates a total of one. |

The existing logistic fit and coefficient table supply the score and output.
The matching fit keeps the first independent covariates in varlist order,
testing rank in scaled coordinates to account for roundoff in stored
covariates. It omits the iteration trace. The fitted probabilities in
`_pscore` and the accumulated matching weights in `_weight` use double
precision. `_treated` records treatment, and `_support` records common
support, defined by the control score range. A treated observation without
a positive kernel or radius share loses support. Matched treated observations
have unit weight. Observations with no matching weight have missing
`_weight`.

The caliper is any literal between 0 and 1; HNPXO1 uses 0.05. Nearest-neighbor
matching refuses when the caliper binds (a chosen neighbor lies outside it),
because what the community command then records for support and weight is not
witnessed. Any control exactly at the caliper or bandwidth refuses.

The community command also leaves `_id`, `_n1`, `_nn` and `_pdif`, and its
effect on row order is not witnessed. We do not build those four. Naming one,
creating a variable with one of those names, reading the whole variable list
(`describe`, `summarize` with no varlist, wildcards, `_all`, `save`) or reading
row order then refuses, until an explicit `keep` list or a new dataset
replaces them.

Two-neighbor matching refuses equal nearest distances that could make the
community command count the same control twice. It also refuses ties for the
second slot when more than one control could fill it. Other option sets,
alternative scores and outcome estimation through this command are unsupported.
The supported data outputs are the four matching columns above.

The tests use invented scores to check reuse, the unmatched and off-support
cases, nearest-neighbor ties and normalized kernel shares. On the open
replication case the first matching table agrees with the deposited transcript.
Balance display has its own command boundary. The outcome estimator and its
analytic-weight validation are in [the reghdfe record](reghdfe.md).
