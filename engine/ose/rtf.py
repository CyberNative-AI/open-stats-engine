"""Text encoding and table rendering for RTF outputs."""


def one_column_table(title, rows, note):
    """A text stub and one decimal-aligned value column."""
    char = 168  # twips per character of the displayed text
    stub = char * max(len(label) for label, _ in rows)
    value_width = max(len(title), *(len(value) for _, value in rows))
    end = stub + char * value_width
    before_decimal = max(value.index(".") for _, value in rows)
    from_decimal = max(len(value) - value.index(".") for _, value in rows)
    decimal = char * (value_width + before_decimal - from_decimal) // 2
    document = [r"{\rtf1\ansi\uc1\deff0{\fonttbl{\f0 Arial;}}\f0"]
    for i, (label, value) in enumerate((("", title), *rows)):
        border = r"\clbrdrt\brdrs" if i <= 1 else ""
        if i == len(rows):
            border += r"\clbrdrb\brdrs"
        layout = rf"\trowd\trgaph144\trqc{border}\cellx{stub}{border}\cellx{end}"
        alignment = r"\qc" if i == 0 else rf"\tqdec\tx{decimal}\tab"
        left_cell = r"\pard\intbl\ql " + escape(label) + r"\cell "
        right_cell = r"\pard\intbl" + alignment + " " + escape(value) + r"\cell\row"
        document.append(layout + left_cell + right_cell)
    document.append(r"\pard\qc " + escape(note) + r"\par")
    return ("\n".join(document) + "\n}\n").encode("ascii")


def escape(text):
    result = []
    for char in text:
        if char in "\\{}":
            result.append("\\" + char)
        elif char == "\n":
            result.append("\\par\n")
        elif char == "\t":
            result.append("\\tab ")
        elif " " <= char <= "~":
            result.append(char)
        elif "\udc80" <= char <= "\udcff":
            # A kept byte that is not valid UTF-8 (a surrogate escape from `use`): write that byte itself as an
            # RTF hex escape, as a raw byte in an \ansi document would read. It has no UTF-16 unit.
            result.append(f"\\'{ord(char) - 0xDC00:02x}")
        else:
            # RTF Unicode control words carry signed UTF-16 units.
            units = char.encode("utf-16-le")
            for i in range(0, len(units), 2):
                unit = int.from_bytes(units[i:i + 2], "little", signed=True)
                result.append(f"\\u{unit}?")
    return "".join(result)


def render_table(lines, *, title=None, compact=False, notes=(), heading_rows=0, first_row_pairs=(),
                 stats_from=None, font_size=None):
    document = [r"{\rtf1\ansi\uc1\deff0{\fonttbl{\f0 Arial;}}\f0"]
    if font_size is not None:
        document[0] += rf"\fs{2 * font_size}"
    if title is not None:
        document.append(r"\pard " + escape(title) + r"\par")
    gap = 54 if compact else 108
    # A headed table gives the label column two shares and each model one.
    label_extra = int(heading_rows > 0)
    merges = {}
    for column in first_row_pairs:
        merges[column] = r"\clmgf"
        merges[column + 1] = r"\clmrg"
    for index, row in enumerate(lines):
        # The 6.5-inch text area is measured in twentieths of a point.
        border = ""
        if heading_rows:
            # Rules: 1 pt above the headings, 0.5 pt below them, 1 pt below the last row.
            if index == 0:
                border += r"\clbrdrt\brdrs\brdrw20"
            if index == heading_rows - 1:
                border += r"\clbrdrb\brdrs\brdrw10"
            # 0.5 pt between the last coefficient row and the first statistics row, written on both
            # sides of the boundary so each half keeps it when a page break falls there.
            if stats_from is not None and heading_rows < stats_from < len(lines):
                if index == stats_from - 1:
                    border += r"\clbrdrb\brdrs\brdrw10"
                if index == stats_from:
                    border += r"\clbrdrt\brdrs\brdrw10"
            if index == len(lines) - 1:
                border += r"\clbrdrb\brdrs\brdrw20"
        edges = "".join(
            border + (merges.get(i, "") if index == 0 else "")
            + rf"\cellx{9360 * (i + 1 + label_extra) // (len(row) + label_extra)}"
            for i in range(len(row))
        )
        contents = [] if heading_rows else [r"\intbl "]
        for column, cell in enumerate(row):
            if heading_rows:
                contents.append(r"\pard\intbl\qc " if column else r"\pard\intbl\ql ")
            contents.append(r"\line ".join(map(escape, cell)) if isinstance(cell, tuple) else escape(cell))
            contents.append(r"\cell ")
        document.append(rf"\trowd\trgaph{gap}" + edges + "".join(contents) + r"\row")
    for index, note in enumerate(notes):
        # 6 pt above the first note keeps it clear of the closing rule.
        space = r"\sb120" if index == 0 and heading_rows else ""
        document.append(r"\pard" + space + " " + escape(note) + r"\par")
    return ("\n".join(document) + "\n}\n").encode("ascii")
