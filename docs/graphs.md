# Session drawing style

`grstyle init` snapshots the session's current base scheme. The engine's default has no grid.
`set scheme s2color` selects the base with a horizontal grid. Other scheme names use the default
rendering. Run `grstyle init` again to start from a newly selected scheme. The state lives in the
session and writes no scheme file.

`grstyle set plain` after `init` gives new graphs a white canvas (`#ffffff`), no plot-region fill
or frame, and a black heading (`#000000`). Text boxes, by-label outlines and matrix-label boxes
are set to none. Those box types currently have no separate drawing in the engine. Grid, major-grid
and minor-grid strokes use our light neutral gray `#d8d8d8` and width `0.45 pt`. The renderer
draws grid lines at major ticks when the base or a label option calls for them. For example,
`xlabel(…, grid)` shows the vertical grid and `ylabel(…, nogrid)` suppresses the horizontal grid.
`plain` preserves these choices. Axis lines and tick marks stay visible when the grid is off.

The style applies to histograms, twoway plots (`twoway`, `line`, `scatter`), `graph combine` and the
frame `grc1leg2` draws around its panels. A combined graph keeps the style in force when it was made.
Box plots, `catplot`, `vioplot`, `coefplot` and `marginsplot` keep their own drawing under `plain`.

`graph set window fontface "Family Name"` records a font family for subsequent exports. SVG
asks its viewer for that family, then Helvetica, then the viewer's sans-serif. PNG and TIFF use a
matching installed TrueType or OpenType family when Pillow with FreeType is available to the
engine. They use the built-in bitmap alphabet when the family or font library is unavailable.
The raster lookup uses the standard system and user font directories for Linux, macOS and
Windows. These fonts and drawing values belong to this renderer.

Only `init` and unoptioned `set plain` are supported under `grstyle`. Other forms, and `set plain`
before `init`, stop execution as unsupported even under `capture`.

See [graph commands and export formats](estimators/graphs.md) for plot and file support.
