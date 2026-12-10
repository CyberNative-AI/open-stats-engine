"""Variable-name headings in a narrow table column.

A name longer than the column prints as `prefix~suffix`: Stata keeps the fewest trailing characters for which the
pattern `prefix*suffix` names one variable in memory (R4), and keeps a whole 2-digit numeric tail when nothing else
matches its pattern. Evidence: grouped `tabstat, by()` at width 8 in the open MBPNVO log (19 headings, one `tabstat`
command).
"""

import re

from .errors import Unsupported

# The digits and the one optional letter that close a name. The maximal run is taken, so `x12345` is a 5-digit tail,
# not a 4-digit one that starts one character in.
_TAIL = re.compile(r"([0-9]+)[A-Za-z]?$")
_TAIL_WIDTH = 8


def _matches(name, prefix, suffix, pool):
    """Variables other than `name` that the pattern `prefix~suffix` (one or more characters between) names."""
    found = [other for other in pool
             if other != name and other.startswith(prefix) and other.endswith(suffix)
             and len(other) >= len(prefix) + len(suffix) + 1]
    if not found and prefix + suffix != name and prefix + suffix in pool:
        # Only a name with nothing between prefix and suffix matches. Whether `~` may stand for no characters
        # decides the heading, and no open log shows such a pair.
        raise Unsupported(f"heading of {name!r}: only {prefix + suffix!r} shares its pattern, and no witness shows "
                          "whether that counts as a match")
    return found


def abbrev_heading(name, names_in_memory, width):
    """The heading of `name` in a column `width` characters wide, or Unsupported where no witness settles it.

    1. A name that fits prints whole.
    2. A numeric tail of two digits, `[0-9]{2}`, stays whole when `prefix~tail` names no other variable.
    3. Otherwise the fewest trailing characters whose `prefix~suffix` names no other variable; two or more only
       when they are all digits.
    A tail of three or four characters (digits with an optional last letter) that nothing else matches is refused,
    as is any tail of five characters or more: the open logs do not separate the rules that keep it whole from the
    rules that do not. A tail that another variable matches goes to step 3 from one trailing character.
    """
    if len(name) <= width:
        return name
    pool = set(names_in_memory) | {name}
    tail = _TAIL.search(name)
    if tail and len(tail[1]) >= 2:
        size = len(tail[0])
        if size >= 5:
            raise Unsupported(f"heading of {name!r}: numeric tail of {size} characters has no witnessed form")
        prefix, suffix = name[:width - 1 - size], name[-size:]
        if not _matches(name, prefix, suffix, pool):
            if size == 2 and width == _TAIL_WIDTH:
                return f"{prefix}~{suffix}"
            raise Unsupported(f"heading of {name!r}: a numeric tail of {size} characters that no other variable "
                              f"matches, in a column {width} wide, has no witnessed form")
    for kept in range(1, width - 1):
        prefix, suffix = name[:width - 1 - kept], name[-kept:]
        if kept >= 2 and not suffix.isdigit():
            # Two or more kept characters are witnessed only inside a numeric tail (`pay_s~10`).
            raise Unsupported(f"heading of {name!r}: its pattern needs {kept} trailing characters that are not all "
                              "digits, which has no witnessed form")
        if not _matches(name, prefix, suffix, pool):
            return f"{prefix}~{suffix}"
    raise Unsupported(f"heading of {name!r}: no trailing characters make the abbreviation name one variable")
