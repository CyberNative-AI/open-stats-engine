# teffects (propensity-score matching, IPW and AIPW with a logit treatment model)

Engine: `engine/ose/commands/teffects.py`. Tests: `tests/unit/test_teffects.py`.
Real-data evidence: open-list packages 5T2U2K (matching and weighting forms in its Appendix) and GCQXOQ
(AIPW with outcome covariates and `if`, doi:10.7910/DVN/GCQXOQ v1.0, CC0).

## What is built (2026-12-05)

`teffects psmatch|ipw|aipw (y [z1 z2 ...]) (t [x1 x2 ...]) [if] [in] [, nn(1)|nn(2)]`

- Treatment: binary, coded 0 and 1. Treatment model: logit on the listed covariates plus a constant. Factor
  variables are accepted there through `fvars.py`.
- Outcome covariates: `aipw` only, plain variable names (abbreviations resolve as usual).
- `nn(1)` / `nn(2)`: `psmatch` only.
- Sample: rows inside the `if`/`in` qualifier, then complete cases on y, t, the treatment covariates and the
  outcome covariates.
- Stored results: none readable. `e()` holds only the coefplot ATE (`_b`, `V`). Every other read refuses.

Refused by name (Unsupported, none occurs in a witnessed log):
- a rank-deficient outcome design in either arm, including an arm with fewer rows than outcome parameters
  (no witnessed fit omits a column, so none is dropped)
- factor or interaction terms in the outcome equation
- outcome covariates with `psmatch` or `ipw`
- any option inside an equation: a non-linear outcome model (`probit`, `logit`, `poisson`, ...),
  `noconstant`, a probit treatment model
- `vce()` of any kind, weights, a treatment with more than two levels
- the options `atet`, `pomeans`, `pstolerance()`, `osample()`, `nls`, `wnls`, `aequations` and any other option
- `aipw` with min(p, 1 − p) below 7e-5 (the smallest in the GCQXOQ fits is 7.04e-5)
- other `teffects` subcommands (`ra`, `ipwra`, `nnmatch`, ...)

## Algorithm and sources

Treatment model: logit by Newton steps from slopes 0 and the logit of the treated share. It stops when the
largest change in the linear predictor falls below 1e-13. It also stops once the change is below 1e-9 and no
longer shrinking. Newton contracts quadratically, so that only happens at the rounding floor of the score sum.
One GCQXOQ fit (about twenty thousand rows, 14 treatment parameters) settles between 3e-13 and 3e-12. Before 2026-12-05 the engine
refused that fit as non-convergent.

AIPW (GCQXOQ witness: rule frozen on one fit before any held-out output was read, then 59 of 59 held-out fits
matched all 16 printed fields; constant outcome, a dropped covariate, normalised weights, a known propensity and
n/(n−1) each miss in every fit):

- m_t(x): OLS of y on the outcome covariates plus a constant inside arm t. Predicted for all N.
- POmean_t = (1/N) Σ m_t(x_i) + 1{T_i = t}(y_i − m_t(x_i)) / p_t(x_i), with p_1 = p and p_0 = 1 − p.
  The weights are not normalised. ATE = POmean_1 − POmean_0.
- Variance: one exactly identified stacked sandwich, A⁻¹BA⁻ᵀ, with no small-sample factor. It stacks the logit
  scores x(T − p), each arm's OLS scores z·1{T = t}(y − m_t), and the two POmean equations. The engine
  eliminates the nuisance blocks instead of inverting A. Each POmean influence term adds
  (Σ_j ∂ψ_j/∂γ)(X'WX)⁻¹ x_i r_i for the logit and (Σ_j (1 − w_j) z_j)'(Z_t'Z_t)⁻¹ z_i 1{T_i = t}(y_i − m_t(x_i))
  for the arm-t OLS.
- With no outcome covariates, z is the constant. m_t is then the arm mean and the formula is the 5T2U2K one.
  `test_constant_outcome_model_reproduces_the_arm_mean_formula` keeps the earlier arm-mean code as a reference
  (agreement to 1e-13 relative).

IPW (5T2U2K): normalised weights inside each arm, the same logit elimination. Matching (5T2U2K):
Abadie–Imbens with the propensity-score adjustment and a tie tolerance of 1e-10.

Display: the 5T2U2K header and table. The outcome-model label for AIPW is `linear by ML`, with or without covariates.
The `Coefficient` / `std. err.` header is printed regardless of a `version` prefix. GCQXOQ runs at
`version 13.1` and prints that header.

## Checks and differences

GCQXOQ, against the witness's fit list, paired printed values and unrounded predictions, on the deposit's `.dta`,
2026-12-05:

- All 793 paired rows (61 fits × 13 fields: 59 held-out, 1 calibration, 1 replay) equal the authors'
  printed values character for character, N included.
- Largest relative difference between the engine's unrounded values and the witness's unrounded predictions
  (60 fits with a frozen prediction):

| statistic | ATE | POmean0 |
|---|---|---|
| b | 1.6e-13 | 6.3e-14 |
| se | 7.5e-13 | 2.8e-14 |
| CI lower | 3.1e-13 | 6.6e-14 |
| CI upper | 1.4e-13 | 6.1e-14 |

Unit tests compare against a separate numpy reference that inverts the full stacked Jacobian. Their data are
invented. Cases: covariates shared with the treatment model, a treated arm of four to six rows, `if` with `in`,
a constant-only fit, a rank-deficient arm (refused), and an ill-conditioned treatment design at the rounding floor.

Not covered: dropping collinear columns, extended missing values in `if` conditions, clustered or bootstrap
standard errors, multivalued treatments, non-linear outcome models, weights.
