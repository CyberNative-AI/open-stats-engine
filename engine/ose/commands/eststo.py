"""eststo: store estimates under est1, est2, ... for a later esttab.

Learned from the authors' published logs (7MYOFM, LJXGBB and 5T2U2K, all on corpus/open-list.tsv;
docs/estimators/eststo.md). What the logs show, and all that is built:

    eststo clear                         prints nothing; forgets the models eststo stored
    eststo: [quietly|qui] <estimator>    runs it, stores the result, prints "(estN stored)"
    eststo name: <estimator>             same, stored as name, prints nothing
    eststo [name], title("text"): ...    also stores the title for estout (3ZVRIQ)
    eststo                               stores the active estimates the same way
    eststo name                          stores the active estimates as name, prints nothing
                                         (672 echoes in 53 census logs, none followed by output)
    eststo name: <estimator>, name taken replaces the model eststo stored under that name, silently
                                         (YVFD9A Covidrisk_appendix: m1a and m1b stored for Table E2,
                                         stored again for Table F1, then read by name in esttab)

N counts up from 1 after a clear. The prefix command runs under its own output rules, so a quiet estimator
still prints the "stored" line, as the logs do. A named store prints no line: across public logs, 2,911 of
3,069 unnamed prefixes print "(estN stored)" and none of 1,538 named prefixes prints "(name stored)". Storage goes through `estimates store`, so esttab sees the
same results as for a model stored by hand. `eststo drop`, options other than title() and a prefix command that
stores nothing are not witnessed by any log and raise Unsupported.

Replacing: the public eststo help says a named set of the same name is always overwritten, and the YVFD9A log
shows it with no option and no output. No log shows where a replaced name then sits in eststo's own list, which
esttab and estout read when they are given no model names. So after a replacement that list refuses on read
(`listed`) until `eststo clear`; commands that name their models are unaffected. A name stored only by
`estimates store` is not eststo's, and replacing it with eststo stays refused (no log shows it).

The package is a community add-on, not a vendor command; its source was not read.
"""
import re

from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_options, split_top

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _mine(it):
    """Names eststo stored that are still in the stored-estimates table, in storing order."""
    names = [n for n in it.__dict__.get("eststo_names", []) if n in it.estimates]
    it.eststo_names = names
    return names


def listed(it):
    """eststo's list for a command given no model names; refuses once a replacement left its order unwitnessed."""
    names = _mine(it)
    replaced = it.__dict__.get("eststo_replaced", set())
    if any(n in replaced for n in names):
        raise Unsupported("the order of eststo's models after a replaced name (no log shows it); name the models")
    return names


def _store(it, name, *, report=True, title=None):
    mine = _mine(it)
    replacing = False
    if name is None:
        name = f"est{len(mine) + 1}"
        if name in it.estimates:
            raise Unsupported(f"eststo: {name} is already stored by estimates store")
    elif name in mine:
        replacing = True
    elif name in it.estimates:
        raise Unsupported(f"eststo {name}: replacing a model stored by estimates store")
    it.dispatch(f"estimates store {name}")
    if title is not None:
        it.estimates[name]["_eststo_title"] = title
    if replacing:
        it.eststo_replaced = it.__dict__.get("eststo_replaced", set()) | {name}
    else:
        it.eststo_names = mine + [name]
    if report:
        it.print(f"({name} stored)")


@command("eststo", 6)
def cmd_eststo(it, rest):
    rest = rest.strip()
    if rest == "clear":
        for n in _mine(it):
            del it.estimates[n]
        it.eststo_names = []
        it.eststo_replaced = set()
        return
    if rest.split(None, 1)[:1] == ["drop"]:
        raise Unsupported("eststo drop (no log shows its output)")
    if rest == "":
        if not it.e:
            raise StataError("last estimates not found", 301)
        _store(it, None)
        return
    head, cmd = split_top(rest, ":")
    if cmd is None:
        if not NAME.match(rest):
            raise Unsupported(f"eststo {rest.split()[0]} (no log shows it)")
        if not it.e:
            raise StataError("last estimates not found", 301)
        _store(it, rest, report=False)
        return
    head, option_text = split_top(head)
    head = head.strip()
    if head and not NAME.fullmatch(head):
        raise Unsupported("eststo prefix requires at most one model name")
    title = None
    if option_text is not None:
        options = parse_options(option_text)
        arg = options.get("title")
        match = re.fullmatch(r'"([^"\r\n]+)"', arg.strip()) if isinstance(arg, str) else None
        if options.keys() != {"title"} or match is None or not match[1].strip() or not match[1].isprintable():
            raise Unsupported('eststo prefix accepts only title("text")')
        title = match[1]
    cmd = cmd.strip()
    if not cmd:
        raise StataError("invalid syntax", 198)
    before = it.e
    it.dispatch(cmd)  # its own errors, Unsupported included, stop here and nothing is stored
    if it.e is before or not it.e:
        raise Unsupported("eststo: the command after the colon stored no estimates")
    _store(it, head or None, report=not head, title=title)
