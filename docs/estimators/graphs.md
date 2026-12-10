# Graphs: `twoway` and `graph export`

Graphs are drawn by our own renderer from the data in memory. The picture is ours: it does not copy any other
program's look and we never claim visual identity. What must be right are the plotted values: which observations
become points, bars, caps and areas, and in what order. `graph twoway` itself prints nothing.

## Plot forms

`twoway`, `graph twoway`, `tw` and `graph tw`, with `(plot …) (plot …)` or `plot … || plot …` (and a mix).
`line y x, …` and `scatter y x, …` typed alone are the one-plot `twoway` (full names; `sc` stays `scalar`).
Plot types: `scatter`, `line`, `connected`, `bar`, `rcap`, `rspike`, `rarea`. A plot's varlist is `y… x`:

| plot | variables | what is drawn |
|---|---|---|
| `scatter`, `line`, `connected` | one or more `y`, then `x` | one series per `y`; points, a line, or both |
| `bar` | `y x` | one bar per distinct `x`, from `base()` (default 0) to `y` |
| `rcap` | `y1 y2 x` | one stem from `y1` to `y2` at `x`, with a cap at each end, per distinct row |
| `rspike` | `y1 y2 x` | one uncapped segment from `y1` to `y2` at `x` for each selected row with three coordinates |
| `rarea` | `y1 y2 x` | one polygon: the `y1` edge in row order, then the `y2` edge back |

Every other plot type is `Unsupported` (`histogram` inside `twoway`, `kdensity`, `lfit`, `lpolyci`, `tsline`,
`function`, `area`, `rbar`, `spike`, …). A missing `y` or `x` drops the point. `line` and `connected` break at a
missing value unless `cmissing(n)` is given, which connects across it. Time-series operators in a varlist are
`Unsupported`.

`if` and `in` apply per plot, and after the last parenthesised plot to all plots; a row is plotted when both hold.

| command | supported form | what is drawn |
|---|---|---|
| `graph box` | `graph box y [if] [in], over(g) [ytitle("text")]` | One box per numeric group in ascending level order. Value labels appear where defined. Rows missing either variable are dropped. Five quartile rules (the `egen` percentile rule, Tukey hinges and numpy's `linear`, `inverted_cdf` and `weibull`) must agree within every group, or the command refuses and names the group. Whiskers end at the furthest observations within 1.5 IQR of the box. Outside observations are hollow rings, with coincident rings sharing one mark. The graph is stored as `Graph`. Weights, multiple variables, `by()`, repeated `over()`, other options and `graph hbox` are unsupported. The grouped form is witnessed in an open-list appendix log (doi:10.7910/DVN/YVFD9A). |

## Look options

Per plot: `color() fcolor() fintensity() lcolor() lwidth() lpattern() lstyle() lalign() mcolor() mfcolor()
mlcolor() mlwidth() msymbol() msize() mstyle() msangle() clcolor() clwidth() clpattern() clstyle() pstyle()
bcolor() blcolor() blwidth() bstyle() pcycle()` and the label-look options `mlabcolor() mlabsize()
mlabposition() mlabangle() mlabgap() mlabstyle()`. See the supported marker-label form below.

Four `bar` plot `color()` values use the published EX9SDT Figure 3 fills, rounded to 8-bit RGB.
`red*1.2` uses `#dd3333`, `red*0.8` uses `#ff5c5c`, `blue*0.8` uses `#5c5cff` and `blue*1.2` uses
`#3333dd`. Legend swatches use the same fill. Ordinary `rspike` supports the stroke options below. Other bar color values keep the default fill.

Overall: `title() subtitle() xtitle() ytitle() xlabel() ylabel() xtick() ytick() xmtick() ymtick() xmlabel()
ymlabel() xline() yline() scheme() graphregion() plotregion() legend() note() caption() name() saving() xsize()
ysize() fxsize() fysize() aspectratio() text() nodraw b1title() … r2title() play()`. `title()`, `xtitle()` and
`ytitle()` text is drawn and `name()` stores the graph under that name. The explicit tick forms below are drawn.
For plots containing only bars and caps, `legend(order(# "label" …))` draws the listed bar swatches and labels
in that order when the keys fit on the canvas. Indices are one-based plot positions, including intervening caps.
`size()` is accepted with the order and the legend uses the renderer's own type size. Other legend forms retain
the existing rendering without a key. Other legacy look options on ordinary plots keep the engine defaults. See the one-row panel options below. Inside
`xscale()` and `yscale()`: `noline off on alt noalt extend noextend fextend nofextend titlegap() outergap()
lstyle() lcolor() lwidth() lpattern() lalign()`.

A grouped `yline()` draws a reference at each requested data value. Ordinary legacy graphs keep their
reference-line behavior.

## Data options

| option | handling |
|---|---|
| `sort` | honoured: stable order by `x` before drawing. Rows that tie on `x` must agree on every plotted value, or `Unsupported` (the order is not settled) |
| `cmissing(y)`, `cmissing(n)` | honoured (`line`, `connected`) |
| `base(#)` | honoured (`bar`) |
| `barwidth(#)` | honoured (`bar`) |
| `xscale(log)`, `yscale(log)` | honoured; values `<= 0` on a log axis, and `bar` on a log `y`, are `Unsupported` |
| `xscale(reverse)`, `yscale(reverse)` | honoured |
| `xscale(range(numlist))`, `yscale(range(numlist))` | honoured: the axis is widened to include the lowest and highest value of the list, never narrowed. The list is plain numbers and `a(step)b` (spaces around the parentheses allowed, as in `-0.5 (0.5) 2`). Missing values, `a/b`, `to`, a zero step and a step that points away from `b` are `Unsupported` |
| `yaxis(1)`, `xaxis(1)`, `vertical` | accepted (they are the default) |
| `xlabel(# "label" …)` | replace the automatic x ticks with the specified labels at their positions and widen the x axis if needed. `nogrid` and `labsize()` are accepted. Other forms retain automatic ticks |
| `ylabel(numlist)` | replace the automatic y ticks with a tick and number at each listed value and widen the y axis if needed. `nogrid` and `labsize()` are accepted |
| `mlabel(stringvar)`, `mla(stringvar)` | supported for a scatter with one y variable and one x variable |
| `by()` | supported only as the graph-wide one-row form below |
| `yaxis(2)`, `xaxis(2)`, `horizontal`, `recast()`, `connect()`, weights | `Unsupported` |
| any option not listed here | `Unsupported` (it may be a data option) |

## Scatter marker labels

Each plotted row supplies its own label. The coordinate and label use the same `if`, `in` and
missing-coordinate selection. Padding spaces are removed from both ends, and empty strings produce no text.
Removing the leading spaces is our choice: we have not compared a label that begins with spaces against
the native placement, so such a label may sit further left in our drawing than in the authors' figure.
This form accepts printable ASCII labels. Numeric labels and scatter with several y variables are unsupported.

Labels sit to the right of the data position by default or with `mlabposition(3)`. `msymbol(none)` (or
`ms(none)`) hides the marker and leaves the label. `mlabcolor(black)` uses the default black. The renderer
uses its own 8 pt default and 7 pt for `mlabsize(medsmall)`, with a horizontal offset of 0.55 times the font
size and a baseline 0.35 times the font size below the marker center. Other explicit marker-label styles
are unsupported in this form. Labels are saved as positioned text through the ordinary graph writer.

## One-row numeric panels with `by()`

The supported form is a parenthesized scatter, line and spike overlay followed by the graph-wide
`by(group, rows(1))` option (`r(1)` is equivalent). Each plot applies its qualifiers to the original
observations and then draws only the rows in its panel. Panels follow ascending numeric group
codes and use printable ASCII value labels of up to 14 characters, falling back to the code.
Rows excluded by every plot do not create panels. Selected missing group values and groups
with no plottable points are unsupported.

QQGCLX Figures 5 and 6 supply the one-row layout, shared axes, left-side y labels and per-panel
headings. Numeric axes include the union of displayed data, explicit ticks and references.
The renderer supports the following grouped look options.

| option | effect |
|---|---|
| `by(…)` with `r(1)`, a blank `note()` and a blank `title()` | One row, with the blank note and title drawing no ink. A `size()` or `position()` inside the blank title draws nothing either. `legend(off)` suppresses the shared legend. |
| `subtitle()` with `size(medsmall)` | Size the value-label panel headings with the engine's 7 pt text. |
| `scheme(plotplain)` | Use the engine's white canvas and plain axes. |
| `yline(numlist)` | Draw a horizontal reference behind the data in each panel. |
| `legend()` with `pos(6)`, `col(2)`, a blank `title()`, `order()` and two `label()`s | Draw two shared bottom keys in the requested layer order. Each label uses its scatter layer's marker color. |
| `xlabel(# "label" …)`, `xtick(numlist)` | Draw the labels and ticks at their numerical values. A labelled tick at the same position serves both options. |
| `ylabel(numlist)` | Draw the requested ticks and values at the left. The grouped form accepts `format(%3.1f)`. |
| `xtitle()`, `ytitle()` | Draw one shared x title and the left y title when supplied. Blank titles draw no text. |
| `xsize(#)` | Set the full canvas width in inches within the existing canvas limit. Without this option the panels are 120 pt wide. |

Grouped `labsize()`, `labcolor()`, title `size()` and `color()` use engine text and colors.
The grouped x label's `tlength()` is in engine points. The 288 pt canvas height, panel insets, reference
stroke, marker radius and legend spacing are engine defaults. Spikes, including those in ordinary overlays,
accept solid strokes, numeric widths or the engine's named widths (1.25 pt for `medthick`), and named
or hexadecimal `lcolor()`. `graph save` stores the strokes and labels. The existing `graph combine`
reader can reopen that drawing without the data and fit it to its own page. Other grouped plot types,
arrangements, unsupported look suboptions and reversed or log axes are refused.

## Rules our figure follows where no log or documented rule fixes a number

- `bar`: rows with the same `x` and the same `y` are one bar (a plotted variable filled for every row of a group
  repeats the value on each row, as in an open replication package's appendix figure). Rows with the same `x` and different `y` are
  `Unsupported`: placement of several different bars at one `x` is not settled.
- Bars in different `bar` plots at the same `x` overlap and are drawn in plot order.
- `bar` width is `barwidth()` in `x` units, or one `x` unit by default, whatever the spacing of `x`
  ([twoway bar](https://www.stata.com/manuals/g-2graphtwowaybar.pdf)). Bars at unit-spaced `x` therefore touch, as in
  the deposited figures of an open replication package's appendix; bars of plots interleaved at a finer spacing overlap.
- `rcap` rows that repeat all three values are drawn once; every distinct row is drawn.
- Axes: data range with 5% margin (no margin under bars that rest on their base).
- Numeric y ticks accept plain numbers and `a(step)b`, up to 1,000 ticks. They use the graph's usual number
  formatting and padding. `nogrid` leaves the grid absent and `labsize()` retains the renderer's type size. Other `ylabel()` forms retain the previous automatic
  ticks. [Axis label options](https://www.stata.com/manuals/g-3axis_label_options.pdf)

## Category charts

`graph bar`, `graph hbar` and `graph dot` take one or more outcome variables,
optional `if` and `in`, and up to two `over(group)` options. Each outcome is
a series. Write a statistic in parentheses before the variables that use it.
The default is `mean`. The other supported statistics are `sum`, `count`,
`min`, `max` and `asis`. The last requires one row in each category cell.
With no `over()`, the filtered data form one cell.

Rows with a missing group are dropped. In each cell the engine calculates each
statistic twice, once on the outcome's nonmissing rows and once on rows with
all outcomes present. It refuses if any value changes and names the cell and
series. An empty sample gives a zero count or sum and leaves other marks absent.

Categories follow ascending numeric codes or ascending strings. Numeric value
labels supply the displayed text. The first `over()` defines the outer groups
and the second orders the observed cells within each outer group. With one
`over()`, `sort(#)` uses the indicated series statistic of each category.
`sort(varname)` uses a value that must be present and constant within each
category. Tied sort keys refuse. `descending` reverses the order. With two
`over()`, `sort()` on either refuses: the outer key could be the statistic
over all its rows or something built from its inner cells, and the inner
order could be set within each outer group or once for all of them. These
readings give different orders.
`relabel(# "text" ...)` changes labels by their one-based positions in the
default level order. It does not change the codes or order. `label()` accepts
text styling and retains the engine's label style.

Bars extend from zero to the cell value. `bar` arranges categories left to
right and `hbar` arranges them top to bottom. `dot` draws one row per
category with the values on the horizontal axis. All three include zero on
the value axis and use the engine's automatic ticks. `title()`, `ytitle()`
and `xtitle()` supply text. The twoway appearance options and indexed
`marker()` and `bar()` options are accepted with the engine's default style.
`graph` stores the current result as `Graph` and under a supplied `name()`.
Export, save, copy and combine use the regular graph commands.

Weights, unlisted statistics, `stack`, `asyvars`, `percentages`, `by()`,
`blabel()`, the `over()` suboption `missing` and other unlisted options
are unsupported. Axis transformations such as `yscale(log)` are unsupported.

## `graph export`

`as(pdf)`, `as(svg)`, `as(eps)`, `as(png)` and `as(tif)` (or the file's extension). EPS is vector PostScript; PNG is
an 8-bit RGB image written with `zlib`, so both run in the browser build. TIFF holds the same pixels as the PNG as a
baseline TIFF 6.0 file (Adobe, 1992): little-endian RGB, 8 bits per sample, PackBits, one strip, 72 pixels per inch.
A test reads it back with its own reader and checks every pixel against the PNG; Pillow 12.1.1 opened it with the
same pixels on 2026-11-27 (a one-off check, not a test dependency). `.tiff`, `.emf`, `.wmf`, `.jpg` and every
other format are `Unsupported`. `name(n)` exports the graph stored under `n` (a `name()` option on the drawing
command, or `Graph` for an unnamed one); an unknown name is error 111. The file is written next to its target and
renamed over it, so an existing read-only file is replaced and nothing else that shares its data changes.

Notes printed, in this order:

1. `(file NAME not found)` when `replace` is given and the file does not exist yet.
2. `file NAME saved as FORMAT format`, FORMAT being `PDF`, `SVG`, `EPS`, `PNG` or `TIFF` (all 53 TIFF write notes
   in the 11-27 census say `TIFF`). Newer logs print `(file NAME written in FORMAT format)` for the same call; the
   engine prints the first form, and the scorer's wording table decides whether the two compare equal.

The first note depends only on whether the file existed. Two open logs from one package show it: the same `graph
export … as(png) replace` prints the note for a new name and omits it for a name already on disk. A replay
workspace has to hold the file the authors' folder held, or the engine prints a note the log does not have.

## `coefplot` (decided 2026-11-26)

`coefplot` draws coefficients and their confidence intervals from stored or active estimation results. It prints
nothing, except the matrix form's missing-interval notice below. What must be right are the drawn numbers: which
results, which coefficients, each point and the two ends of its interval. The layout is ours.

**Values.** Each plot reads one result: a name given to `estimates store`, or `.`/nothing for the active result. The
point is `e(b)[j]`; the interval is `b ± q·sqrt(e(V)[j,j])` at `level()` (else `set level`, else 95). `q` is the t
quantile on `e(df_r)` when the result carries a residual df (regress, reghdfe), and the normal quantile otherwise
(logit, `margins … post`). That is the interval the estimation's own table printed. Checked: the four 5T2U2K posted
margins in each panel give the authors' printed `dy/dx` and interval ends at display precision (a separate
readback from the stored results); after `regress` the drawn ends equal the `[95% conf. interval]` regress printed
(`tests/unit/test_coefplot.py`).

**Our layout.** Coefficient k of C sits at position k on the category axis (x with `vertical`, else y with the first
coefficient on top). Plot p of P is shifted by `(p − (P+1)/2) × 0.6/P`, so four plots of one coefficient sit at
−.225, −.075, +.075, +.225 around it. A plot's `offset(#)` replaces the shift; `nooffsets` sets it to 0. `yline()`
and `xline()` numbers are drawn as reference lines. No author figure in the open list shows positions, so these are
our choice and are not claimed to match any other program.

**Honoured:** `keep()`, `drop()` (names, `*` and `?`), `vertical`/`horizontal`, `level()`, `levels()` with one
level, `noci`, `nooffsets`, plot `offset()`, `name()`. Look options (titles, labels, legend, colours, `ciopts()`,
`coeflabels()`, marker and line styles) are accepted and ignored.

**Refused (Unsupported):** no `keep()` and no `drop()` (whether the constant is drawn is unsettled); a drawn
coefficient with zero variance (omitted or base level); `by`-style options; several models in one plot; `eform`, `rescale()`, `transform()` and other unlisted options; several levels; equation-qualified names;
`xscale()`/`yscale()` with `log`, `reverse` or `range`; a name with no stored result.

**Subgraphs** (decided 2026-11-26). `coefplot a, bylabel(One) || b, bylabel(Two) || , global options` draws one panel
per segment between `||`, each built from its own plots under the global options and titled by its `bylabel()`.
The panels share the value axis (the range of every panel's points, interval ends and reference lines) and are
laid out like `graph combine`: `cols = ceil(sqrt(n))`, filled by rows. Grid and shared axis are our layout.
Refused: a last segment that has plots and options (whether those options are the subgraph's or global is not
settled by any open log; close it with `|| , options`), an empty subgraph, and any subgraph option other than
`bylabel()` and look options. Checked: the 5T2U2K replication script's two six- and five-panel calls run, and
the script matches the authors' log on all 172 commands (open set, rules .24).

### Horizontal result matrices

`coefplot matrix(M[,c])` reads a column of a named matrix as the horizontal estimates.
The supported form takes `keep(*:)`, one pair of column indices in `ci((lo hi))`,
explicit `coeflabels()`, and `eqlabels(..., asheadings)`. A single trailing
`||` before the options is accepted. The matrix must have unique coefficient names
and contiguous equation groups. Positions and headings follow matrix order, even
when the coefficient label assignments appear in a different order.

The renderer uses the stored interval ends directly. Either end missing suppresses
the entire whisker and keeps the point. A stored zero with both ends missing uses a
hollow reference marker, and a key at the top reads "Reference level". The command prints one missing-interval notice naming the
matrix if any whiskers were suppressed. Numeric `xlabel()`, `xtick()` and a
single `xline()` are drawn; `xtitle()` takes text only and refuses suboptions. The axis includes both the tick range and the full
span of the visible points and intervals. Simple bold markup supplies plain text
in the renderer. The singleton panel's appearance options do not change the data
or the layout.

The first such plot in the [open conjoint replication](https://doi.org/10.7910/DVN/9N6PBH)
witnesses the estimates, interval columns and missing-interval notice. Its figure
is absent from the deposit. The grouping layout and hollow reference marker are
renderer conventions. Row subsets and interval transformations are outside this form.

`coefplot matrix(A[,c]), bylabel(Left) || matrix(B[,d]), bylabel(Right) ||, options`
assigns one matrix to each panel in command order. The panels must have identical
ordered coefficient and equation names. The global matrix options apply to both.
`byopts(cols(2))` names the supported side-by-side arrangement, which is also the
default for this form. Both panels use the union of visible estimates, complete
intervals, ticks and reference lines. Each panel retains its row labels and heading
positions. There is one x-axis title across the figure and a missing-interval
notice for each affected panel in order. Three or more matrix panels are unsupported.

In the two-panel figure, the wider canvas, pale title strips, repeated category
labels and spacing are local layout choices. The existing matrix reference-line,
marker and whisker treatment continues in both panels. Appearance options such as
the author's scale and line pattern are accepted without mapping their styles.

On the current single- or two-panel matrix plot, `gr_edit .b2title.style.editstyle size(small) editcopy`
sets the graph-level bottom title's size, and `gr_edit .b2title.text.Arrpush TEXT`
appends a plain ASCII line there. The lines sit below the x-axis title, with room
added under the plot. The x-axis title keeps its size; a bottom-title line is 8 pt,
or 7 pt after `size(small)`. Both edits are quiet. A new plot starts with an empty bottom
title. Other editor objects, styles and plot kinds are unsupported. The rendering
uses local type sizes and spacing because the source figure is unavailable.

## Grouped `vioplot`

`vioplot value, over(group)` draws one violin per numeric group in ascending level order, at positions
1, 2 and so on. The sample omits rows with a missing value or group. The box runs from the first to the
third quartile and the circle marks the median. For a percentile at an integer rank, average the value at
that rank and the next value. For a fractional rank, use the next whole rank. The whiskers end at the
lowest and highest observations within 1.5 IQR of the box, including the fences.

The shared KDE routine uses the sample standard deviation and the same IQR to compute
`h = 0.9 × min(SD, IQR / 1.349) / n^0.2`. It evaluates the Epanechnikov kernel
`0.75 × (1 − z² / 5) / sqrt(5)` for `|z| < sqrt(5)`, where `z = (x − observation) / h`, and uses
zero elsewhere. The sum of the kernel values divided by `n × h` gives the density at `x`. The violin
uses 50 equally spaced points from `min − h` to `max + h`. It subtracts the smallest density, divides
by the density range and scales the result to a maximum half-width of 0.3 group units. Straight segments
join the mirrored points. Each group scales to its own density range.
[Package description](https://ideas.repec.org/c/boc/bocode/s456902.html) ·
[Kernel reference](https://www.stata.com/manuals/rkdensity.pdf)

The supported look options are numbered `xlabel()` entries with quoted labels and optional `nogrid`,
`ylabel(start(step)end)`, `title()`, `ytitle()`, `xscale(noline)`, `yscale(off)` and
`density(color())`, `bar(color())`, `line(color())` with black or a grayscale color. The command
prints nothing. It refuses other options, weights, `if` and `in`, string variables and groups with
zero bandwidth or a constant grid density.

The open EX9SDT data and the authors’ working-paper Figure 2 establish the geometry for all four
violins. Comparing the exported paths uses the figure’s y calibration and each panel’s group spacing.
The palette, font, page size, axis padding, guides and circular median mark follow this renderer’s
own layout conventions.
[Replication package](https://doi.org/10.7910/DVN/EX9SDT) ·
[Working paper, Figure 2](https://jonaspkaiser.github.io/files/affective-polarization.pdf)

## Grouped `vioplot`

`vioplot value, over(group)` draws one violin per numeric group in ascending level order, at positions
1, 2 and so on. The sample omits rows with a missing value or group. The box runs from the first to the
third quartile and the circle marks the median. For a percentile at an integer rank, average the value at
that rank and the next value. For a fractional rank, use the next whole rank. The whiskers end at the
lowest and highest observations within 1.5 IQR of the box, including the fences.

The shared KDE routine uses the sample standard deviation and the same IQR to compute
`h = 0.9 × min(SD, IQR / 1.349) / n^0.2`. It evaluates the Epanechnikov kernel
`0.75 × (1 − z² / 5) / sqrt(5)` for `|z| < sqrt(5)`, where `z = (x − observation) / h`, and uses
zero elsewhere. The sum of the kernel values divided by `n × h` gives the density at `x`. The violin
uses 50 equally spaced points from `min − h` to `max + h`. It subtracts the smallest density, divides
by the density range and scales the result to a maximum half-width of 0.3 group units. Straight segments
join the mirrored points. Each group scales to its own density range.
[Package description](https://ideas.repec.org/c/boc/bocode/s456902.html) ·
[Kernel reference](https://www.stata.com/manuals/rkdensity.pdf)

The supported look options are numbered `xlabel()` entries with quoted labels and optional `nogrid`,
`ylabel(start(step)end)`, `title()`, `ytitle()`, `xscale(noline)`, `yscale(off)` and
`density(color())`, `bar(color())`, `line(color())` with black or a grayscale color. The command
prints nothing. It refuses other options, weights, `if` and `in`, string variables and groups with
zero bandwidth or a constant grid density.

The open EX9SDT data and the authors’ working-paper Figure 2 establish the geometry for all four
violins. Comparing the exported paths uses the figure’s y calibration and each panel’s group spacing.
The palette, font, page size, axis padding, guides and circular median mark follow this renderer’s
own layout conventions.
[Replication package](https://doi.org/10.7910/DVN/EX9SDT) ·
[Working paper, Figure 2](https://jonaspkaiser.github.io/files/affective-polarization.pdf)

## `graph copy`, `graph combine`, `graph drop`

All three print nothing. `graph copy [old] new [, replace]` keeps a snapshot of a graph under another name: a
later plot, or a change to the source graph, does not reach the copy. Copying onto an existing name without
`replace`, or with no current graph or no such source, is refused (those messages are unwitnessed).
`graph combine a b …` takes names in memory and `.gph` files with the header written by our `graph save`.
It places them in argument order, honours `rows()`, `cols()` and `colfirst`, and defaults to
`cols = ceil(sqrt(n))`. Saved violin graphs retain data-unit geometry. When all panels are violins,
`xcommon` and `ycommon` redraw them using the union of their limits on the requested axes, including
panels with a hidden axis. Older engine saves supply static drawing primitives. `imargin(0 0)` fills
the panel cells and `note()` adds no note. For combinations that read saved files, the renderer
allows up to 2 MiB of SVG input and 25,000 drawing units in total, counting shapes, vertices and
label characters. The combined graph becomes current after validation and can be exported.
`holes()`, foreign graph files and malformed saved graphs are refused.

`graph drop names` forgets the named graphs and `_all` forgets every graph. Unstored names pass silently,
as in the authors’ log.

## `catplot`

`catplot arm response [if expression], recast(bar) percent(arm) asyvar`
draws grouped percentages. The command selects eligible rows, excludes rows
with a missing arm or response, and counts observations for each pair of
numeric levels. The height of a bar is 100 times its cell count divided by
the total eligible count for that arm. A response explicitly recoded into a
numeric level contributes to both counts. Response groups and the arm slots
inside them are sorted by numeric level. Empty cells retain their slot.

The supported styling is the grouped-bar form in the Main_analysis do-file,
lines 17–132. It includes per-series color and fill intensity, empty y title,
numeric y ticks and range, title, label styles and position-based relabeling,
legend columns and the two region margins. The command is silent.
`graph save` keeps a viewable SVG and structured `ose-catplot-1` metadata with
bar heights, axes, title, label styles and legend keys. The graph can be
drawn again with its legend hidden.

The grouped-percent chart contract recomputed the first four panels of
Figure 1 from the open data and checked 24 heights against the published
raster. Its invented fixture exercises unequal arm counts and missing
cells. The package page describes how the first variable varies fastest
within each category group. [Open data and do-file](https://doi.org/10.7910/DVN/QQGCLX) ·
[Figure 1](https://doi.org/10.1017/psrm.2024.42) ·
[Nicholas J. Cox's catplot package](https://ideas.repec.org/c/boc/bocode/s431501.html)

## `grc1leg2`

`grc1leg2 "a" "b" …, rows(#) legend("b")` reads the named panels from
files saved in the current run. `r()` also sets the row count. A quoted
basename without an extension opens the corresponding `.gph` file, as it
does in `graph combine`. An unquoted memory graph is available through
`graph combine`. The shared-legend command takes simple quoted filenames
and checks the bounded SVG and panel state through the same saved-graph
reader. It compares file content with the bytes written at that path by
`graph save` in this run.

The panels fill the grid row by row in call order. The renderer turns off
all panel legends, copies the keys and column count of the graph named in
`legend()` or `legendfrom()`, and centers that copy in a reserved band
below the grid. The first panel supplies the legend when the option is
omitted. The required space is calculated from the text and key layout.
`labsize(vsmall)` adjusts only the shared legend labels. The only supported
placement is `position(6)`. Empty legends, panels without categorical state,
duplicates, wildcards, path components and other options are refused.
The command prints `-grc1leg2- working...`. The current graph can be written
with the normal PDF exporter.

The shared-legend contract and eight-panel figure map tie the row order,
legend copy and sole visible legend to Figure 1 and its author log. The
package page describes the wrapper and the choice of legend source.
[Open do-file and log](https://doi.org/10.7910/DVN/QQGCLX) ·
[Figure 1](https://doi.org/10.1017/psrm.2024.42) ·
[Mead Over's grc1leg2 package](https://ideas.repec.org/c/boc/bocode/s459360.html)

The engine assigns `vsmall` a 6-point label size before fitting the legend
to the available width. Swatch sizes and gaps use relative measurements
from the raster and the engine's default text size. The source style base
to which the upstream eight-panel factor of 0.6 applies is unknown.
`xsize()` and `ysize()` set the finished canvas at 72 points per unit, so
5 by 5 exports as a 360-point square in this engine. The original PDF
page size is unknown. `plotplain` and `plotplainblind` select the engine's
existing graph look. Panel settings are retained when a scheme is named
for the combined canvas. The source schemes' visual effects are unknown.
