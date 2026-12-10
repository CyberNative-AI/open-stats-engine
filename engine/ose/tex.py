"""LaTeX table fragments using only the standard LaTeX environments."""

_TEXT = str.maketrans({
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
    "\n": " ",
    "\r": " ",
    "\t": " ",
})


def table(rows, title, notes=()):
    """Render text cells, an optional caption and bottom notes as a table fragment."""
    lines = []
    if title is not None:
        lines.extend([r"\begin{table}", r"\centering", r"\caption{" + title.translate(_TEXT) + "}"])
    # Keep long coefficient/SE pairs visible on a standard article page.
    compact = len(rows) > 42
    if compact:
        lines.extend([r"\begingroup", r"\scriptsize"])
    columns = "l" + "r" * (len(rows[0]) - 1)
    lines.append(r"\begin{tabular}{" + columns + "}")
    lines.extend(" & ".join(cell.translate(_TEXT) for cell in row) + r" \\" for row in rows)
    lines.append(r"\end{tabular}")
    if compact:
        lines.append(r"\endgroup")
    if notes:
        lines.extend([r"\par\smallskip", r"\begingroup\footnotesize"])
        lines.extend(note.translate(_TEXT) + r"\par" for note in notes)
        lines.append(r"\endgroup")
    if title is not None:
        lines.append(r"\end{table}")
    return ("\n".join(lines) + "\n").encode("utf-8", "surrogateescape")
