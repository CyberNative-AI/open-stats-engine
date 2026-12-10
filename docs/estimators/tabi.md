# `tabi`: immediate 2x2 table with Fisher's exact test

**Form.** `tabi a b \ c d` with nonnegative integer cells and no options. The engine prints the two-way
table of a variable `row` (values 1, 2) by a variable `col` (values 1, 2) in the same layout as
`tabulate row col`, then two lines: the two-sided and the one-sided Fisher's exact p-value, to three
decimals. The data in memory are not changed. Saved: `r(N)`, `r(r)`, `r(c)`, `r(p_exact)`, `r(p1_exact)`.

**Algorithm.** With both margins fixed, the top-left cell follows the hypergeometric distribution
(Fisher 1935, *The Design of Experiments*, §2; Agresti 2013, *Categorical Data Analysis*, 3rd ed., §3.5).
The two-sided p-value adds the probabilities of every table no more likely than the observed one. The
one-sided p-value is the tail in the direction of the observed top-left cell: the upper tail when it is
above its expectation (row total x column total / N), the lower tail otherwise. The engine calls
`scipy.stats.fisher_exact`.

**Witness.** The open EX9SDT Appendix log (Dataverse file 10871675) has six `tabi` calls. All six two-sided
and one-sided values match at the printed three decimals, including two tables whose top-left cell is
below its expectation, so the lower tail is used there.

**Independent check.** `tests/unit/test_tabi.py` recomputes both p-values with exact integer
arithmetic (`math.comb` over the full support) and agrees with the engine to 1e-12 on invented tables.

**Refused (not seen in a log):** any option, a table other than 2x2, a row or column with no count, a
top-left cell exactly at its expectation (one-sided direction unknown), a total above 1,000,000.
