"""Extended macro functions (`: ...') and c() values."""
import os
import re
import time
from fractions import Fraction
from math import copysign

from .. import missing as M
from ..errors import StataError, Unsupported


_DI_FIXED = re.compile(r"(?:di|dis|disp|displ|displa|display)\s+(%([1-9][0-9]?)\.([0-9]{1,2})f)\s+(\S.*)", re.S)


def _display_fixed(it, spec, width, places, expr):
    """`local x : di %W.Df exp`: one number printed with a fixed format, padding kept.

    Witnessed: QQGCLX Figure 6 builds its coefficient and standard-error labels
    this way with `%9.3f r(mean)` (the author log echoes the numeric `di` of the
    stored text as .063 and .03). Refused instead of guessed: a missing value, an
    expression that is not one number, a value that does not fit the width, a
    value that would print as negative zero, and a tie at the cut in the evaluated number.
    """
    from ..fmt import fmt_num

    width, places = int(width), int(places)
    if places > 12 or width > 30:
        raise Unsupported(f"extended macro function : di {spec} outside the witnessed range")
    if "%" in expr or re.search(r"\b(?:as|in)\s+\w+|_\w+\(", expr):
        raise Unsupported("extended macro function : di with more than one number or a display directive")
    value = it.eval_scalar_expr(expr)
    if isinstance(value, str):
        raise Unsupported("extended macro function : di with a string")
    value = float(value)
    if value >= M.SYSMISS:
        raise Unsupported("extended macro function : di with a missing value")
    scaled = Fraction(value) * 10 ** places
    if (scaled * 2) % 2 == 1:
        raise Unsupported(f"extended macro function : di {spec} on an exact decimal tie")
    if copysign(1, value) < 0 and abs(scaled) < Fraction(1, 2):
        raise Unsupported(f"extended macro function : di {spec} would print negative zero")
    text = fmt_num(value, spec)
    if len(text) > width:
        raise Unsupported(f"extended macro function : di {spec} on a value wider than the format")
    return text


def extended(it, text, *, local_assignment=False):
    if local_assignment and (m := _DI_FIXED.fullmatch(text)):
        return _display_fixed(it, m.group(1), m.group(2), m.group(3), m.group(4))
    m = re.match(r"^word\s+count\s+(.*)$", text, re.S)
    if m:
        from .control import _split_items
        return str(len(_split_items(m.group(1))))
    m = re.match(r"^word\s+(\d+)\s+of\s+(.*)$", text, re.S)
    if m:
        from .control import _split_items
        items = _split_items(m.group(2))
        k = int(m.group(1))
        return items[k - 1] if 1 <= k <= len(items) else ""
    m = re.match(r"^(variable\s+label|var\s+label|var\s+l|variable\s+l)\s+(\S+)$", text)
    if m:
        return it.ds.find(m.group(2)).label
    m = re.match(r"^type\s+(\S+)$", text)
    if m:
        return it.ds.find(m.group(1)).type
    m = re.match(r"^format\s+(\S+)$", text)
    if m:
        return it.ds.find(m.group(1)).format
    m = re.match(r"^value\s+label\s+(\S+)$", text)
    if m:
        return it.ds.find(m.group(1)).vlabel
    m = re.match(r"^list\s+sizeof\s+(\S+)$", text)
    if m:
        return str(len(it.locals.get(m.group(1), "").split()))
    m = re.match(r"^length\s+local\s+(\S+)$", text)
    if m:
        return str(len(it.locals.get(m.group(1), "")))
    raise Unsupported(f"extended macro function : {text.split()[0] if text.split() else ''}")


def cvalue(it, name):
    if name == "rc":
        return float(it.rc)
    t = time.localtime()
    vals = {
        "N": float(it.ds.N), "k": float(len(it.ds.vars)), "pwd": it.cwd,
        "current_date": time.strftime("%e %b %Y", t).strip(), "current_time": time.strftime("%H:%M:%S", t),
        "pi": 3.141592653589793, "maxdouble": M.MAXDOUBLE, "dirsep": "/", "os": "Unix",
        "level": 95.0, "linesize": float(it.width()), "more": "off", "varabbrev": it.settings.get("varabbrev", "on"),
        "filename": it.ds.filename, "type": it.settings.get("type", "float"),
        "alpha": "a b c d e f g h i j k l m n o p q r s t u v w x y z",
        "ALPHA": "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z",
        "Mons": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec",
    }
    if name in vals:
        return vals[name]
    raise Unsupported(f"c({name})")
