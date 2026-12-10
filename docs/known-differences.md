# Known differences in the open score

This page lists every command in the open set that the scorer counts as
`WRONG` on this release, and why. Each row names the case (its file under
`tests/cases/open/`), the do-file line, the command, and what differs. We
describe the differences in our own words. The authors' logs stay with their
deposits on Dataverse; nothing here copies them.

**Score on this release:** 3,838 of 6,709 commands matched (57.2%), 3,302
strict, 65 `WRONG`, across 48 open cases in 27 packages. Rules
`2026-11-24.46+45+42`, wording table `harness/wording-table.tsv`
(sha256 `8ef8315e7fdbe90591e07b6a2e70fad34bfa4b32807158b7f9e0f3a02b4337a0`).
The two opt-in R7RYIV cases are outside this score. All 65 rows below stay
counted as `WRONG`; none is excused from the number.

| Group | Rows | In one line |
|---|---:|---|
| 1. Layout or wording of another release, numbers equal | 41 | Same estimates, different labels, separators or line breaks |
| 2. One number in the seventh significant digit | 1 | One predictive margin |
| 3. The authors' session or computer | 10 | Install, memory and file messages |
| 4. The deposited do-file differs from the run that wrote the log | 4 | ILPFS3 |
| 5. Counts differ from the first import on | 9 | AZEOHU, K60W5D |

One more thing a reader of this score should know: from line 3740 of
`dv-UYWSDC-main_analyses_and_supplemental_tables` on, the engine **refuses** an `xtpcse` fit whose collinear set
includes an interaction cell, and the run stops there. In such a fit the
printed coefficient for a factor level depends on which term is dropped, and
we cannot tell from the data which one the authors' run dropped. The 20
earlier `xtpcse` fits in that do-file run and match. The commands after that
line are not run. Before the refusal, 40 of them were classed `MATCH`, and 39
of those counted toward the matched total above; the fortieth, `eststo clear`,
prints nothing and has no matched output after it, so it never earned credit.
The refusal therefore moves 40 rows from `MATCH` to `NOT_RUN` and lowers the
matched total by 39. We prefer that to printing a test whose significance
depends on a choice we cannot see.

## 1. Layout or wording of another release (41 rows)

Every number in these blocks is equal to the authors' log. The text around
the numbers comes from a different release of the language than the one the
engine prints.

| Case | Lines | Command | What differs |
|---|---|---|---|
| `dv-G1UYL0-build_data` | 147, 173, 211, 244, 310, 350, 392, 481, 508, 535 | `tab _merge` | Column title of the merge-result table |
| `dv-G1UYL0-evaluation_A1` | 156, 182, 220, 254, 339, 381, 424 | `tab _merge` | Column title of the merge-result table |
| `dv-AZEOHU-DataGenerationAndResults` | 1762, 1781, 1800, 1819 | `ttest` | Capital letter on the pooled row label |
| `dv-AZEOHU-DataGenerationAndResults` | 633, 684 | `margins` inside `eststo` | Layout of the "at" legend (abbreviated name, spacing) |
| `dv-MBPNVO-APST_replication-tables` | 551, 570, 589, 608, 627, 646 | `ttest` | Pooled row label, and a thousands separator in the count |
| `dv-MBPNVO-APST_replication-tables` | 128 | `describe` | Label of the observation count |
| `dv-9SGB7P-clean-noaa-data` | 20 | `describe` | Label of the observation count |
| `dv-9SGB7P-clean-noaa-data` | 75, 92, 169 | `summarize` | Width of the separator line |
| `dv-9SGB7P-clean-noaa-data` | 117, 224 | `codebook` | Capitalisation and header layout |
| `dv-9SGB7P-clean-noaa-data` | 273 | `compress` | One more note line in our output |
| `dv-YVFD9A-Covidrisk_appendix` | 513, 934, 1354, 1773 | regressions inside `foreach` | Line spacing before the regression header |

## 2. One number in the seventh significant digit (1 row)

| Case | Line | Command | What differs |
|---|---|---|---|
| `dv-3ZVRIQ-Daniels_ISQ_replication` | 90 | `margins, at()` | One predictive margin differs from the authors' log by one unit in its seventh significant digit (a relative difference below 4 in 10 million). The other 46 numbers in the block are equal. The legend layout also differs, as in group 1. |

This is a known limit of iterated fits, and it applies beyond this case: the
fit behind the margin is iterative, and a different path to the same optimum
can move the last printed digit.

## 3. The authors' session or computer (10 rows)

These lines report on the authors' computer, not on the data.

| Case | Lines | Command | What differs |
|---|---|---|---|
| `dv-J0ALHI-cultural_scripts` | 16, 20, 24, 28 | `ssc install` | The authors' log shows the download messages; the engine installs nothing and prints nothing |
| `dv-3KKGGB-Zeitz_Leblang_Migrants_Financial_Globalization` | 166 | `set matsize` | The authors' release printed a message; the engine ignores the setting silently |
| `dv-9SGB7P-clean-noaa-data` | 9 | `set mem` | Memory message of the authors' release; the engine says the setting is ignored |
| `dv-9SGB7P-clean-noaa-data` | 59 | `save` to a temporary file | The temporary file path differs |
| `dv-AIZHJO-under-god-replication-codes` | 44 | `asdoc logit` | The authors' folder already held the output document, and their log says so first |
| `dv-HWMZII-with-friends-like-these` | 40 | `asdoc xtreg` | Same as the row above |
| `dv-ILPFS3-US_LP` | 19 | `import delimited` | The engine prints a note about the character encoding it chose; both runs then report 731 variables and 466 observations |

## 4. The deposited do-file differs from the run that wrote the log (4 rows)

In `dv-ILPFS3-US_LP` both runs import a file of the same name and both
report 731 variables and 466 observations. That does not show the two input
files were identical byte for byte; we cannot check the authors' copy. The
deposited do-file (Dataverse file 8952337) starts the
seasonal sample in 1979; the authors' log (file 8952346) shows a run whose
sample starts in 1990. Its later regression also uses a different outcome,
instrument, controls and sample from the deposited do-file. The engine runs
the do-file as deposited, so these rows compare two different scripts.

| Case | Lines | Command | What differs |
|---|---|---|---|
| `dv-ILPFS3-US_LP` | 96 | `generate` inside `foreach` | Number of missing values generated (sample definition) |
| `dv-ILPFS3-US_LP` | 112 | `replace` | Number of values changed to missing |
| `dv-ILPFS3-US_LP` | 208 | `regress` | Number of observations and the fit (different specification and sample) |
| `dv-ILPFS3-US_LP` | 231 | `summarize` | Observations and statistics of the sample marker |

## 5. Counts differ from the first import on (9 rows)

In these two packages the first difference is at the import of the deposited
data, before any estimate. We report what we observe; we have not established
why the authors' run saw different columns.

| Case | Lines | Command | What differs |
|---|---|---|---|
| `dv-AZEOHU-DataGenerationAndResults` | 12 | `insheet` | The deposited file reads as 40 variables; the authors' log reports 51. Observations agree (1,043). |
| `dv-AZEOHU-DataGenerationAndResults` | 1236 | `insheet` | 41 variables against 52; observations agree (847) |
| `dv-AZEOHU-DataGenerationAndResults` | 1038, 1065 | `mmerge` | Variable counts after the merge are 14 lower than in the authors' log |
| `dv-K60W5D-HorowitzKahnAutomationBiasReplicationFile` | 3 | `insheet` | The deposited file reads as 162 variables; the authors' log reports 161. Observations agree (90,160). |
| `dv-K60W5D-HorowitzKahnAutomationBiasReplicationFile` | 85 | `destring` | Which variables hold non-numeric text differs, so a different set is converted |
| `dv-K60W5D-HorowitzKahnAutomationBiasReplicationFile` | 481, 514, 546 | `regress` inside `eststo` | The model F statistic, whose degrees of freedom depend on the cluster count |

## Not counted

The `rwolf2` bootstrap column in EX9SDT depends on random draws. The matching
rules already leave it out of the count, so it is not among the 65.
