# Dates: daily and period dates

Code: `engine/ose/dates.py` (calendar, functions, display), `engine/ose/expr.py` (registration and the `tm()`
literal), `engine/ose/commands/tsset.py` (calendar time variables). Tests: `tests/unit/test_period_dates.py`,
`tests/unit/test_tsset_calendar.py`, `tests/unit/test_daily_dates.py`.

## Monthly, quarterly, weekly, half-yearly and yearly dates

### Definitions

Sources: Stata's public manuals, [FN Date and time functions](https://www.stata.com/manuals/fndateandtimefunctions.pdf),
[D datetime](https://www.stata.com/manuals/ddatetime.pdf),
[D datetime display formats](https://www.stata.com/manuals/ddatetimedisplayformats.pdf) and
[TS tsset](https://www.stata.com/manuals/tstsset.pdf). The text below is our own summary.

- A **daily** date counts days from 1 January 1960 (day 0) in the proleptic Gregorian calendar.
- A **period** date counts periods from the first period of 1960 (1960m1, 1960q1, 1960w1, 1960h1 are all 0):
  `code = (year - 1960) * n + (period - 1)`, with n = 12 (monthly), 4 (quarterly), 52 (weekly), 2 (half-yearly).
- A **yearly** date is the year itself.
- **Weeks** are not ISO weeks. Week 1 of every year starts on 1 January; each week is 7 days, except week 52,
  which runs to 31 December and so has 8 days (9 in a leap year: it starts on day 358, 23 December).

### Functions

| Function | Result |
|---|---|
| `ym(Y,M)` `yq(Y,Q)` `yw(Y,W)` `yh(Y,H)` | period code from year and period |
| `dofm(m)` `dofq(q)` `dofw(w)` `dofh(h)` `dofy(y)` | daily date of the first day of the period |
| `mofd(d)` `qofd(d)` `wofd(d)` `hofd(d)` `yofd(d)` | period that holds the day |
| `year(d)` `month(d)` `day(d)` `quarter(d)` `halfyear(d)` `week(d)` `doy(d)` `dow(d)` | parts of a daily date (`dow`: Sunday 0 ... Saturday 6) |
| `tm(2013m7)` `tm(2013,7)` `tq(2000q1)` `tw(2000w52)` `th(2000h2)` | period-date literals |

### Algorithm

Day counts and civil dates convert by integer era arithmetic (400-year eras of 146,097 days, counted from
0000-03-01), from H. Hinnant, [chrono-Compatible Low-Level Date Algorithms](https://howardhinnant.github.io/date_algorithms.html),
shifted so that 1960-01-01 is day 0. It is vectorised over a column with numpy.

- first day of a period: year = 1960 + floor(code / n), k = code - (year - 1960) * n; the day is 1 January plus
  7k days for weeks, otherwise the first of month 1 + k * 12/n.
- period of a day: k = (month - 1) / (12/n) rounded down; for weeks, k = min(floor((day of year - 1) / 7), 51).

### Missing values, domain and refusals

- A missing argument (`.` or `.a`-`.z`) gives `.`. The other rows of the column still compute.
- A present argument must be a whole number, or the command refuses (`ose: not implemented`): the engine does not
  guess how a fractional month or day would be rounded.
- The engine accepts years **1000 to 9999** for the year argument of `ym()`/`yq()`/`yw()`/`yh()`/`dofy()`, for
  period codes given to `dofm()`/`dofq()`/`dofw()`/`dofh()`, and for days given to `mofd()`/`qofd()`/`wofd()`/`hofd()`;
  `year()` and the other day parts accept the days `mdy()` makes and `%td` shows (0100 to 9999). A month 13,
  a quarter 5, a week 53 or a year outside the range refuses the command rather than returning a value the
  engine has not checked. These bounds are the engine's, chosen so every year prints with four digits; where a
  manual allows more, the engine still refuses.
- A literal takes four year digits, then the unit letter (either case) or a comma, then the period. The comma form
  is in an open log (ILPFS3 log 8952346 l.246, a December literal with a comma). Any other text refuses.

### Display

`%tm` `%tq` `%tw` `%th` `%ty` print `2001m3`, `2000q1`, `2000w52`, `2000h2`, `2000`, right-aligned in the width of
the longest four-digit-year text: 7, 6, 7, 6, 4. The `%tm` width is in an open log: ILPFS3 log 8952346
l.308-314 shows `di %tm` of 494 printed as ` 2001m3`, with one leading space. A missing value prints its label.
A non-integer value, a year outside 1000-9999, a left-aligned `%-t` format and any format with a display mask
(`%tmCCYY.NN`) refuse. `list`, `tabulate` and `codebook` still refuse period formats: no open log prints them.

### Cross-check

`tests/unit/test_period_dates.py` recomputes every value with Python's `datetime` and plain month counting (no
code shared with the engine): every day from 1 January 1900 to 31 December 2100 through all day-part and
period-of-day functions, every month, quarter, week and half-year of 1900-2100 through `y?()`, `dof?()` and back,
every year through `dofy()`, plus the range edges, missing values and every refusal.

## tsset and xtset on a calendar time variable

- A time variable formatted `%td`, `%tm` or `%tq` is accepted (open logs: ILPFS3 log 8952337 l.13, `tsset`
  with `monthly` on a `%tm` variable; FJL6VW log 14433764 l.9519, l.10092 and l.11334, `tsset` and `xtset` on a `%tq`
  and a `%td` variable). The header prints the first
  and last dates in the variable's format and the unit `day`, `month` or `quarter`: `Delta: 1 month`.
- `daily`, `monthly` and `quarterly` are accepted when the variable already has that format. Any option that would
  set a format, `weekly`, `halfyearly`, `yearly`, `format()`, `delta()` on a calendar variable, and `%tw`/`%th`/`%ty`
  or masked formats refuse.
- One jump past delta, across all panels, prints `, but with a gap`; two or more print `, but with gaps`.
- `tsset` alone prints `Time variable:` at the margin and `Delta:` after 8 spaces; under a panel line both move
  one column right (86 of 86 census text logs, 12-08).
- `L.`, `F.` and `D.` step one period of the variable's unit.
- Logs written by Stata 15 and earlier print the header in lower case (`time variable:` / `delta:`) with other spacing; the engine prints only
  the current layout.
