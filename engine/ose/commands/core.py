"""Session, macro, logging and display commands."""
import ntpath
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

from .. import missing as M
from .. import expr as X
from ..errors import ExitDo, StataError, Unsupported
from ..fmt import fmt_any, fmt_num, gnum
from ..interp import Log, command
from ..syntax import parse_options, parse_standard, split_top, unquote
from .fmtconfirm import require_default_format

DASHES = "-" * 79


def author_path_parts(name, *, rooted=False):
    """Split an absolute author path independently of the host OS.

    `rooted=True` (only under `--author-paths resolve`) also takes a path from the root of the author's current drive:
    one `\\`, not two, then names (`\\logs\\main.log`, `\\/logs/main.log`). Its first part is the anchor `\\` where a
    drive path has `c:`; the names after it are the ones `c:` plus the same text gives."""
    normalized = name.replace("\\", "/")
    if name.startswith("~/"):
        return PurePosixPath(normalized).parts
    if rooted and name.startswith("\\") and not name.startswith("\\\\"):
        return ("\\", *PureWindowsPath("c:" + normalized).parts[1:])
    windows = PureWindowsPath(normalized)
    if windows.is_absolute():
        drive = windows.drive
        if re.fullmatch(r"[A-Za-z]:", drive):
            drive = drive.lower()
        return (drive.replace("\\", "/"), *windows.parts[1:])
    if name.startswith("/"):
        return PurePosixPath(normalized).parts
    return ()


def author_path_key(parts):
    """Comparison key for a map prefix: Windows names ignore letter case."""
    if parts and parts[0] not in ("/", "~"):
        return tuple(part.casefold() for part in parts)
    return tuple(parts)


def path_of(it, name, *, read=False, authored=True, directory=False, author_rule=True):
    """Resolve a command's file name. Only reads may fall back to another case.

    `author_rule=False` keeps a command that neither reads nor writes a file (`confirm file`, `erase`) out of
    decisions §23: under `--author-paths resolve` it sees the author's path exactly as it does without the mode.
    `author_rule="read"` marks a reader whose own lookup does not pass `read` (`import delimited`, `insheet`) as a read
    for §23 only. `author_rule="log"` marks `log using`: under R3 a log whose author directory has no match here is
    written in the start directory instead of refusing."""
    name = unquote(name)
    suggest = read and it.suggest_path_maps
    if authored and (it.path_maps or suggest or it.author_paths):
        parts = author_path_parts(name, rooted=it.author_paths)
        for prefix, root in it.path_maps:
            if isinstance(prefix, tuple) and author_path_key(parts[:len(prefix)]) == prefix:
                suffix = "/".join(parts[len(prefix):])
                path = _relative_path_of(root, suffix, read=read)
                try:
                    Path(path).resolve().relative_to(root)
                except (OSError, RuntimeError, ValueError):
                    raise StataError(f"ose: path outside mapped directory: {name}", 603) from None
                if read and not directory:
                    try:
                        os.stat(path)
                    except FileNotFoundError:
                        local = os.path.relpath(path, it.start_cwd)
                        raise StataError(f"file {name} not found (mapped to {local})", 601) from None
                    except OSError:
                        pass  # The reader reports its usual open error.
                return path
        if it.author_paths and author_rule:
            local = _author_path(it, name, parts, read=read or author_rule == "read", directory=directory,
                                 log=author_rule == "log")
            if local is not None:
                return local
        if suggest and len(parts) > 1 and not (os.path.isabs(name) and os.path.exists(name)):
            try:
                _suggest_path_map(it.start_cwd, parts, directory=directory)
            except (OSError, RuntimeError, ValueError):
                # A diagnostic failure must not replace the command's original error.
                pass
    if authored and read and name.startswith("~/"):
        if directory:
            raise StataError(f"unable to change to {name}", 170)
        raise StataError(f"file {name} not found", 601)
    if authored and read and re.match(r"^~[^/\\]+[/\\]", name):
        raise StataError(f"ose: cannot resolve foreign path {name}", 603)
    if os.path.isabs(name):
        return name
    if name.startswith("\\") or ntpath.splitdrive(name)[0]:
        raise StataError(f"ose: cannot resolve foreign path {name}", 603)
    return _relative_path_of(it.cwd, name.replace("\\", "/"), read=read)


def _author_path(it, name, parts, *, read, directory, log=False):
    """decisions §23 (`--author-paths resolve`): an author's absolute or ~/ path that does not exist here.

    R1, `cd`: the one directory below the start directory whose trailing names match the target's longest trailing
    part, else the start directory itself. R2, reads: the one file found the same way; two or more refuse with r(601).
    R3, writes: the directory is found the same way; none or several refuse, and no directory is ever created.
    R3 for `log using` (`log=True`): no matching directory writes the log in the start directory, as R1 does for `cd`.
    Returns None when the rule does not apply or finds nothing for a read, so the usual error follows unchanged.
    """
    if directory and name.strip() in ("~", "~/", "~\\"):
        parts = ("~",)  # the author's home directory itself: nothing of it can exist here
    if not parts:
        return None
    parts = _author_lexical_parts(parts)
    here = name.startswith("/") and not name.startswith("//")  # only a POSIX path can already exist on this machine
    root = os.path.realpath(it.start_cwd)
    if directory:
        if here and os.path.isdir(name):
            return None
        found = _author_suffix_matches(root, parts[1:], directory=True)
        local = os.path.join(root, *found[0]) if len(found) == 1 else root
        _note_author_path(name, local, root)
        return local
    if read:
        if here and os.path.lexists(name):
            return None
        found = _author_suffix_matches(root, parts[1:], directory=False)
        if len(found) > 1:
            for candidate in found:
                print(f"ose: path map candidate {'/'.join(candidate)!r}", file=sys.stderr)
            raise StataError(f"file {name} not found", 601)
        if not found:
            return None
        local = os.path.join(root, *found[0])
        _claim_author_path(it, name, parts, local, root, code=601, error=f"file {name} not found")
        _note_author_path(name, local, root)
        return local
    if len(parts) < 2 or (here and os.path.isdir(os.path.dirname(name))):
        return None
    found = _author_suffix_matches(root, parts[1:-1], directory=True)
    if log and not found:
        # A log is a copy of the transcript: where it lands cannot change a result. The author's log folder is most
        # often their project root (the start directory) or a folder the deposit leaves out (decisions §23, R3 log).
        found = [()]
    if len(found) != 1:
        for candidate in found:
            print(f"ose: path map candidate {'/'.join(candidate)!r}", file=sys.stderr)
        given = name.replace("\\", "/").rsplit("/", 1)[0] or ("\\" if parts[0] == "\\" else "")
        print(f"ose: author directory {given} has {'no' if not found else 'more than one'} match here; "
              "not created", file=sys.stderr)
        raise StataError(f"file {name} could not be opened", 603)
    local = os.path.join(root, *found[0], parts[-1])
    _claim_author_path(it, name, parts, local, root, code=603, error=f"file {name} could not be opened")
    _note_author_path(name, local, root)
    return local


def _author_lexical_parts(parts):
    """decisions §23: an author's `..` is resolved as the author's own machine resolves it, by name and never above
    the drive, share or `/` it starts from (`$root\\..\\logs\\main.log` names `logs\\main.log` in the folder
    above `$root`). Matching then compares the resolved names; the given path is still what the stderr line shows."""
    resolved = [parts[0]]
    for part in parts[1:]:
        if part == "..":
            if len(resolved) > 1:
                resolved.pop()
        elif part != ".":
            resolved.append(part)
    return tuple(resolved)


def _claim_author_path(it, name, parts, local, root, *, code, error):
    """decisions §23: two different author paths name two different files on the author's machine. When a second one
    reaches a local file that an earlier resolution already reached, the suffix match has lost the part that told them
    apart (G1UYL0: `agricultural_land/data` and `1890/data.dta` both ending at one `data.dta`), so it refuses."""
    key = author_path_key(parts)
    first = it.author_path_claims.setdefault(os.path.realpath(local), (key, name))
    if first[0] != key:
        print(f"ose: author path {name} -> {Path(os.path.relpath(local, root)).as_posix()} is the local file already "
              f"reached from {first[1]}; refused", file=sys.stderr)
        raise StataError(error, code)


def _note_author_path(name, local, root):
    """One stderr line per resolution; nothing reaches the transcript."""
    print(f"ose: author path {name} -> {Path(os.path.relpath(local, root)).as_posix()}", file=sys.stderr)


def _author_suffix_matches(root, names, *, directory):
    """Entries below `root` (directories, or else files) whose trailing names equal the longest possible trailing part
    of `names`. At each length an exact-case match is tried first and a casefolded one only when there is none.
    Returns the matches at the first length that has any, each as a tuple of names relative to `root`; directory
    links are listed but not entered, and an entry that resolves outside `root` is never offered."""
    names = tuple(names)
    if not names:
        return []
    entries = []
    for current, dirs, files in os.walk(root):
        dirs.sort()
        base = Path(os.path.relpath(current, root)).parts if current != root else ()
        for entry in sorted(dirs if directory else files):
            if (os.path.isdir if directory else os.path.isfile)(os.path.join(current, entry)) and \
                    _path_within(os.path.join(current, entry), Path(root)):
                entries.append((*base, entry))
    for size in range(len(names), 0, -1):
        tail = names[-size:]
        exact = [entry for entry in entries if entry[-size:] == tail]
        if exact:
            return exact
        folded = tuple(part.casefold() for part in tail)
        loose = [entry for entry in entries
                 if len(entry) >= size and tuple(part.casefold() for part in entry[-size:]) == folded]
        if loose:
            return loose
    return []


def publish_new(temporary, path):
    """Give a finished temporary file a name that must not exist yet."""
    link = getattr(os, "link", None)
    if link is not None:
        link(temporary, path)
        return
    # The browser's Python has no os.link; create the target exclusively instead.
    with open(temporary, "rb") as source, open(path, "xb") as target:
        shutil.copyfileobj(source, target)


def write_output(path, data, *, replace):
    """Publish a complete file without changing the inode of any old output."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path) or ".", delete=False) as stream:
            temporary = stream.name
            stream.write(data)
        if replace:
            os.replace(temporary, path)
        else:
            publish_new(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


class _AmbiguousPath(Exception):
    def __init__(self, alternatives):
        super().__init__()
        self.alternatives = alternatives


def _path_within(path, root):
    try:
        return Path(path).resolve().is_relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return False


def _relative_path_of(root, name, *, read, within=None):
    requested = os.path.join(root, name)
    if within is not None and not _path_within(requested, within):
        return None
    if not read or os.path.lexists(requested):
        return requested

    parent = root
    parts = name.split("/")
    for index, part in enumerate(parts):
        candidate = os.path.join(parent, part)
        if within is not None and not _path_within(candidate, within):
            return None
        if os.path.lexists(candidate):
            parent = candidate
            continue
        try:
            entries = os.listdir(parent)
        except OSError:
            return requested
        folded = part.casefold()
        matches = sorted(entry for entry in entries if entry.casefold() == folded)
        if not matches:
            return requested
        if len(matches) > 1:
            if within is not None:
                raise _AmbiguousPath([os.path.join(parent, entry, *parts[index + 1:]) for entry in matches])
            names = ", ".join(repr(entry) for entry in matches)
            raise StataError(f"ose: ambiguous path {name}: {part!r} matches {names}", 603)
        parent = os.path.join(parent, matches[0])
        if within is not None and not _path_within(parent, within):
            return None
    return parent


def _path_candidates(root, suffix, *, directory, narrowed=False):
    try:
        path = _relative_path_of(root, suffix, read=True, within=root)
    except _AmbiguousPath as error:
        for alternative in error.alternatives:
            yield from _path_candidates(root, Path(alternative).relative_to(root).as_posix(),
                                        directory=directory, narrowed=True)
        return
    if path is not None:
        candidate = Path(path)
        is_match = candidate.is_dir() if directory else candidate.is_file()
        if is_match:
            yield candidate, narrowed


def _suggest_path_map(cwd, parts, *, directory):
    if ".." in parts:
        return
    root = Path(cwd).resolve()
    anchor = parts[0] if parts[0].endswith("/") else parts[0] + "/"
    for split in range(1, len(parts)):
        suffix = "/".join(parts[split:])
        candidates = list(_path_candidates(root, suffix, directory=directory))
        if not candidates:
            continue
        if len(candidates) > 1:
            for candidate, _ in candidates:
                print(f"ose: path map candidate {candidate.relative_to(root).as_posix()!r}",
                      file=sys.stderr)
            return

        author = anchor + "/".join(parts[1:split])
        local = root
        (candidate, narrowed), = candidates
        if narrowed:
            # A case collision higher in the suffix may leave only one full path.
            # Name its directory explicitly so the rerun can resolve it.
            split = len(parts) if directory else len(parts) - 1
            local = candidate if directory else candidate.parent
            author = anchor + "/".join(parts[1:split])
            tail = "/".join(parts[split:])
            local_root = local.resolve()
            path = _relative_path_of(local_root, tail, read=True, within=local_root)
            if path is None or Path(path).resolve() != candidate.resolve():
                return
        binding = author + "=" + local.relative_to(root).as_posix()
        if "=" not in author and binding.isprintable():
            quoted = "'" + binding.replace("'", "'\"'\"'") + "'"
            print(f"ose: to bind this directory, rerun with --path-map {quoted}", file=sys.stderr)
        return


@command("version", 3)
def cmd_version(it, rest):
    if it.in_program:
        raise Unsupported("version inside a program")
    spec, colon, command_text = rest.partition(":")
    saved_version = it.version
    if number := re.match(r"[0-9]+(?:\.[0-9]+)?(?=[\s,]|$)", spec):
        it.version = int(number[0].split(".", 1)[0])
    if colon:
        try:
            it.dispatch(command_text.strip())
        finally:
            it.version = saved_version


def _print_indented(it, text, indent=4):
    """A note paragraph indented 4 on every line, wrapped greedily at linesize-2 (G1UYL0, linesize 80:
    77 characters, then the rest). Other widths are not witnessed by a log whose linesize we know."""
    width = it.linesize() - 2
    line = " " * indent
    for word in text.split():
        if line.strip() and len(line) + 1 + len(word) > width:
            it.print(line)
            line = " " * indent
        line = line + word if not line.strip() else line + " " + word
    it.print(line)


@command("set")
def cmd_set(it, rest):
    parts = rest.split()
    if not parts:
        raise StataError("invalid syntax", 198)
    key = parts[0]
    # `set mem` is the usual abbreviation of `set memory` in replication do-files (first stop in 15 held-out
    # cases, 6 packages, 11-25). It changes nothing here. It prints the newer executables' note: open
    # G1UYL0 (5 logs, linesize 80, wrapped after "are") and 81 census echoes print it; ~38 census logs
    # from older executables print an allocation table instead, which we do not (as decisions §9).
    if key in ("mem", "memo", "memor"):
        key = "memory"
    # `set mat #` (census: 8 echoes, each followed directly by the next prompt) and the other short forms
    # are the same setting as `set matsize`; first stop of open PKWF1G.
    if key in ("mat", "mats", "matsi", "matsiz"):
        key = "matsize"
    val = " ".join(parts[1:])
    if key == "memory":
        it.print("set memory ignored.")
        _print_indented(it, "Memory no longer needs to be set in modern Statas; memory adjustments are "
                            "performed on the fly automatically.")
        return
    known = {"more", "varabbrev", "type", "seed", "linesize", "matsize", "maxvar", "memory", "trace",
             "output", "rmsg", "scheme", "graphics", "emptycells", "sortseed", "dp", "niceness", "segmentsize",
             "processors", "maxiter", "logtype", "fvlabel", "showbaselevels", "cformat", "pformat", "sformat",
             "level", "printcolor", "copycolor", "autotabgraphs", "fvwrap", "pagesize", "tracedepth", "obs",
             "excelxlsxlargefile", "charset", "locale_functions", "max_memory", "min_memory", "include_bitmap"}
    if key == "obs":
        n = int(float(val.split(",")[0]))
        it.ds.set_obs(n)
        return
    if key == "seed":
        it.settings["seed"] = val
        return
    if key not in known:
        raise Unsupported(f"set {key}")
    # `set rmsg on` makes Stata print `r; t=SECONDS H:MM:SS` after every later command (26 census logs). That
    # line is clock output: matching rules .29 set it aside on both sides, and say the engine prints none. So
    # the setting is stored and nothing is printed, now or after later commands (docs/decisions.md).
    if key == "varabbrev" and it.in_data_frame:
        raise Unsupported("set varabbrev inside a frame block")
    setting = val.split(",")[0].strip()
    if key == "linesize":
        try:
            width = int(float(setting))
        except (ValueError, OverflowError):
            raise StataError("invalid linesize", 198) from None
        if width <= 2:
            raise StataError("invalid linesize", 198)
        it.set_width(width)
        return
    it.settings[key] = setting
    if key == "varabbrev":
        it.ds.varabbrev = it.settings[key] == "on"
    if key == "type":
        it.settings["type"] = val.split(",")[0].strip()


@command("mata")
def cmd_mata(it, rest):
    # Decision 14: Mata refuses. The one exception is clearing Mata's memory: the engine never holds Mata
    # state, so `mata clear` / `mata: mata clear` changes nothing and prints nothing (census: 4 echoes in
    # text logs, 3 followed directly by the next prompt). First stop of open PKWF1G.
    body = rest.strip()
    if body.startswith(":"):
        body = body[1:].strip()
        if re.fullmatch(r"mata\s+clear", body):
            return
    elif body == "clear":
        return
    raise Unsupported("Mata (decision 14: only `mata clear` is accepted)")


@command("clear")
def cmd_clear(it, rest):
    what = rest.strip()
    if it.in_data_frame and what in ("all", "*", "frames"):
        raise Unsupported("clearing all frames from inside a frame block")
    keep_abbrev = it.ds.varabbrev
    from ..dataset import Dataset
    it.ds = Dataset()
    it.ds.varabbrev = keep_abbrev
    if what in ("all", "*", "frames"):
        it.data_frames.clear()
    if what in ("all", "*"):
        it.scalars.clear()
        it.matrices.clear()
        it.programs.clear()
        it.estimates.clear()
        it.e = {}
        it.r = {}


@command("macro", 3)
def cmd_macro(it, rest):
    w = rest.split()
    if w and w[0] in ("drop", "dir", "list"):
        if w[0] == "drop":
            for n in w[1:]:
                if n == "_all":
                    it.globals.clear()
                else:
                    it.globals.pop(n.lstrip("_"), None) if not n.startswith("_") else it.locals.pop(n[1:], None)
        return
    raise Unsupported(f"macro {rest}")


def _assign_macro(it, store, rest, kind):
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(.*)$", rest, re.S)
    if not m:
        raise StataError("invalid syntax", 198)
    name, val = m.group(1), m.group(2)
    name = name[:31] if kind == "local" else name[:32]
    if val.startswith("="):
        v = it.eval_scalar_expr(val[1:])
        store[name] = v if isinstance(v, str) else it.num_to_macro(v)
    elif val.startswith(":"):
        store[name] = it.extended_function(val[1:].strip(), local_assignment=kind == "local")
    elif val.startswith("++") or val.startswith("--"):
        raise Unsupported("local ++")
    else:
        val = val.strip() if not val.startswith(" ") else val.strip()
        if val.startswith('`"') and val.endswith("\"'"):
            val = val[2:-2]
        elif len(val) >= 2 and val[0] == '"' and val[-1] == '"' and val.count('"') == 2:
            val = val[1:-1]
        store[name] = val


_STEP = re.compile(r"(\+\+|--)([A-Za-z_][A-Za-z0-9_]*)")
_INTEGER = re.compile(r"-?[0-9]{1,16}")


@command("local", 3)
def cmd_local(it, rest):
    step = _STEP.fullmatch(rest.strip())
    if step:
        # `local ++n` adds one to a local that already holds a whole number. An empty, missing
        # or non-integer value has no witnessed result here, so it refuses instead of guessing.
        name = step[2][:31]
        current = it.locals.get(name, "")
        if not _INTEGER.fullmatch(current.strip()):
            raise Unsupported(f"local {step[1]}{name} on a local that is not a whole number")
        stepped = int(current) + (1 if step[1] == "++" else -1)
        if abs(stepped) >= 10**15:
            # From 1e15 on, the stored text of a macro number is not witnessed: refuse, never guess.
            raise Unsupported(f"local {step[1]}{name} reaching 1e15 or beyond")
        it.locals[name] = str(stepped)
        return
    _assign_macro(it, it.locals, rest, "local")


@command("global", 2)
def cmd_global(it, rest):
    _assign_macro(it, it.globals, rest, "global")


@command("scalar", 2)
def cmd_scalar(it, rest):
    m = re.match(r"^(?:define\s+)?([A-Za-z_]\w*)\s*=\s*(.+)$", rest, re.S)
    if not m:
        w = rest.split()
        if w and w[0] == "drop":
            for n in w[1:]:
                it.scalars.pop(n, None) if n != "_all" else it.scalars.clear()
            return
        raise Unsupported(f"scalar {rest}")
    it.scalars[m.group(1)] = it.eval_scalar_expr(m.group(2))


@command("tempvar")
def cmd_tempvar(it, rest):
    for n in rest.split():
        it._tmp = getattr(it, "_tmp", 0) + 1
        it.locals[n] = f"__{it._tmp:06d}"


@command("tempname")
def cmd_tempname(it, rest):
    cmd_tempvar(it, rest)


@command("tempfile")
def cmd_tempfile(it, rest):
    import tempfile
    for n in rest.split():
        fd, p = tempfile.mkstemp(prefix="ose", suffix=".tmp")
        os.close(fd)
        os.unlink(p)
        it.locals[n] = p
        it.tempfiles.add(p)


@command("mkdir")
def cmd_mkdir(it, rest):
    main, opts = split_top(rest, ",")
    p = path_of(it, main.strip())
    if os.path.isdir(p):
        raise StataError(f"could not create directory {unquote(main.strip())}", 693)
    os.makedirs(p) if opts else os.mkdir(p)


def _within(path, root):
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


@command("erase")
@command("rm")
def cmd_erase(it, rest):
    """Remove one file the run may own.

    Witnessed: a file the do-file saved earlier is removed by name, nothing is
    printed and the data in memory stay as they are. A name that is not there
    is also silent and the run goes on (one open log erases the same name twice
    with nothing in between that could recreate it), so its return code is 0
    with or without capture; a note goes to stderr only. Not witnessed:
    directories and wildcards. Those refuse, as does any path outside the run's
    folder, so a replay stops instead of claiming behaviour nobody observed or
    touching other files.
    """
    main, opts = split_top(rest, ",")
    name = unquote(main.strip())
    if opts is not None or not name:
        raise Unsupported("rm/erase with options or without a file name")
    if any(c in name for c in "*?["):
        raise Unsupported(f"rm/erase with a wildcard: {name}")
    path = path_of(it, main.strip(), author_rule=False)
    real = os.path.realpath(path)
    roots = [os.path.realpath(it.start_cwd)]
    roots += [os.path.realpath(root) for _, root in it.path_maps if isinstance(root, (str, os.PathLike))]
    owned = path in it.tempfiles or any(_within(real, root) for root in roots)
    if not owned:
        raise Unsupported(f"rm/erase outside the run's folder: {name}")
    if os.path.islink(path) or os.path.isdir(real):
        raise Unsupported(f"rm/erase of a directory or link: {name}")
    if not os.path.lexists(path):
        print(f"ose: {unquote(main.strip())} was not there; nothing was removed", file=sys.stderr)
        return
    if not os.path.isfile(real):
        raise Unsupported(f"rm/erase of something that is not a regular file: {name}")
    os.unlink(real)
    it.tempfiles.discard(path)


@command("cd")
def cmd_cd(it, rest):
    if not rest.strip():
        it.print(it.cwd)
        return
    argument = unquote(rest)
    p = next((root for key, root in it.path_maps if key == argument.strip()), None)
    if p is None:
        p = path_of(it, rest, read=True, directory=True)
    if not os.path.isdir(p):
        raise StataError(f"unable to change to {argument}", 170)
    it.cwd = os.path.normpath(p)
    it.print(it.cwd)


@command("pwd")
def cmd_pwd(it, rest):
    it.print(it.cwd)


@command("exit")
def cmd_exit(it, rest):
    if it.in_program:
        raise Unsupported("exit inside a program")
    if rest.strip() not in ("", "0"):
        raise Unsupported("exit with a return code or options")
    raise ExitDo()


@command("more")
def cmd_more(it, rest):
    pass


@command("pause")
def cmd_pause(it, rest):
    if rest in ("on", "off"):
        it.pause_enabled = rest == "on"
    elif it.pause_enabled:
        raise Unsupported("pause requires keyboard input in batch mode")


@command("discard")
def cmd_discard(it, rest):
    pass


@command("timer")
def cmd_timer(it, rest):
    pass


@command("log")
def cmd_log(it, rest):
    w = rest.split(None, 1)
    sub = w[0] if w else ""
    arg = w[1] if len(w) > 1 else ""
    if sub == "using":
        main, opts = split_top(arg, ",")
        o = parse_options(opts or "")
        fname = unquote(main.strip())
        kind = "text" if ("text" in o or fname.endswith(".log")) else "smcl"
        if not ntpath.splitext(fname)[1]:
            fname += ".log" if kind == "text" else ".smcl"
        if kind != "text":
            raise Unsupported("smcl log output")
        name = o.get("name", "<unnamed>")
        name = name if name is not True else "<unnamed>"
        p = path_of(it, fname, author_rule="log")
        if os.path.exists(p) and "replace" not in o and "append" not in o:
            raise StataError(f"file {fname} already exists", 602)
        if any(lg.name == name for lg in it.logs):
            raise StataError(f"log file already open", 604)
        try:
            lg = Log(p, name, kind, append="append" in o)
        except OSError:
            why = " (append reads the file's last byte, so the file must be readable and writable)" if "append" in o \
                else ""
            raise StataError(f"ose: could not open log {fname}{why}", 603) from None
        it.logs.append(lg)
        hdr = [DASHES, f"      name:  {name}", f"       log:  {os.path.abspath(p)}", f"  log type:  {kind}",
               f" opened on:  {_now()}"]
        for h in hdr:
            it._emit(h)
        it._last_printed = True
        return
    if sub == "close":
        name = arg.strip() or None
        if name in ("_all",):
            targets = list(it.logs)
        elif name:
            targets = [lg for lg in it.logs if lg.name == name]
            if not targets:
                raise StataError(f"log file {name} not open", 111) if it.logs else StataError("no log file open", 606)
        else:
            targets = [lg for lg in it.logs if lg.name == "<unnamed>"] or it.logs[:1]
            if not targets:
                raise StataError("no log file open", 606)
        for lg in targets:
            ftr = [f"      name:  {lg.name}", f"       log:  {os.path.abspath(lg.path)}", f"  log type:  {lg.kind}",
                   f" closed on:  {_now()}", DASHES]
            for h in ftr:
                it._emit(h)
            lg.f.close()
            it.logs.remove(lg)
        return
    if sub in ("off", "on", "query", ""):  # bare `log` is `log query`
        return
    raise Unsupported(f"log {sub}")


def _now():
    return time.strftime("%d %b %Y, %H:%M:%S").lstrip("0")


@command("display", 2)
def cmd_display(it, rest):
    it.print(display_text(it, rest))


def display_text(it, s):
    """Evaluate the display directive list."""
    out = []
    i = 0
    s = s.strip()
    fmt = None
    col = 0
    asis = False  # `_asis` was seen: only quoted strings are built after it
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if s.startswith('`"', i):
            j = s.find("\"'", i + 2)
            out.append(s[i + 2:j])
            i = j + 2
            continue
        if c == '"':
            j = s.find('"', i + 1)
            if j < 0:
                raise StataError("invalid syntax", 198)
            out.append(s[i + 1:j])
            i = j + 1
            continue
        if c == "_":
            if re.match(r"_asis\b", s[i:]):
                asis = True
                i += 5
                continue
            m = re.match(r"_(skip|col|column|newline|n|dup)\s*\(\s*(\d+)\s*\)|_(newline|n)\b", s[i:])
            if m:
                kind = m.group(1) or m.group(3)
                k = int(m.group(2)) if m.group(2) else 1
                cur = "".join(out)
                if kind == "skip":
                    out.append(" " * k)
                elif kind in ("col", "column"):
                    last = cur.split("\n")[-1]
                    out.append(" " * max(k - 1 - len(last), 0))
                elif kind in ("newline", "n"):
                    out.append("\n" * k)
                i += m.end()
                continue
        if c == "%":
            m = re.match(r"%-?\d*\.?\d*[gfes]c?", s[i:])
            if m:
                fmt = m.group(0)
                i += m.end()
                continue
            # A date or time format (`display "start: " %td x`, VFVUVT open log l.47): fmt_any prints `%td` and
            # refuses the other %t forms. Any other directive is a valid format the engine does not print, not a
            # syntax error (it raised r(198) before).
            m = re.match(r"%-?t\S*", s[i:])
            if m:
                fmt = m.group(0)
                i += m.end()
                continue
            raise Unsupported(f"display format directive {s[i:].split()[0]}")
        if s.startswith("as ", i) or s.startswith("in ", i):
            m = re.match(r"(as|in)\s+(text|txt|result|res|error|err|input|inp|smcl)\b", s[i:])
            if m:
                i += m.end()
                continue
        if asis:
            raise Unsupported("display _asis before anything but a quoted string (only that form is shown in an open log)")
        # an expression: take up to the next top-level space-separated chunk that parses
        j = _expr_end(s, i)
        e = s[i:j]
        if fmt is None:
            node = X.parse(e)
            if node.k in ("var", "sub"):
                name = node.a[0]
                if node.k == "var" and "." in name:
                    from ..fvars import time_ref

                    ref = time_ref(name)
                    if ref and ref[0] in ("L", "F"):
                        name = ref[2]
                try:
                    var = it.ds.find(name)
                except StataError:
                    pass  # The evaluator supplies the normal error, scalar, or built-in value.
                else:
                    require_default_format(var, "display")
        v = it.eval_scalar_expr(e)
        if isinstance(v, str):
            if fmt and fmt.lstrip("%-").startswith("t"):
                raise Unsupported("display of a string with a date format")
            out.append(v)
        elif fmt and fmt.lstrip("%-").startswith("t"):
            out.append(fmt_any(v, fmt))
        else:
            out.append(fmt_num(v, fmt).lstrip() if fmt and not fmt.endswith("s") else (gnum(v, 10) if v < M.SYSMISS else M.missing_label(v)))
            if fmt:
                out[-1] = fmt_num(v, fmt)
        fmt = None
        i = j
    return "".join(out)


def _expr_end(s, i):
    """Find the end of an expression starting at i in a display list."""
    best = None
    depth = 0
    q = False
    j = i
    while j <= len(s):
        if j == len(s) or (s[j] == " " and depth == 0 and not q):
            cand = s[i:j]
            try:
                X.parse(cand)
                best = j
            except Exception:
                pass
        if j < len(s):
            ch = s[j]
            if ch == '"':
                q = not q
            elif not q and ch in "([":
                depth += 1
            elif not q and ch in ")]":
                depth -= 1
        j += 1
    if best is None:
        raise StataError("invalid syntax", 198)
    return best


@command("return")
def cmd_return(it, rest):
    raise Unsupported("return")


@command("which")
def cmd_which(it, rest):
    raise Unsupported("which")


def _silent_install(it, rest):
    """`ssc install` / `net install` run as a no-op that prints nothing and leaves _rc 0 (decisions §8, docs/decisions.md).

    The engine has no installer and changes no data: a package's commands run where the engine implements
    them and stop as Unsupported where it does not, at the line that uses them. What a shown install prints
    (`checking PKG consistency...`, then `all files already exist and are up to date.` or `installation
    complete.`) is the state of the authors' ado folder, not a result, and the engine prints none of it.
    Until 2026-12-08 a shown install with a log that could hold it stopped the run (J0ALHI: four shown
    installs at the top stopped all 429 commands). Other `ssc`/`net` subcommands stay Unsupported.
    """
    w = rest.split(None, 1)
    return bool(w) and w[0] == "install"


@command("ssc")
def cmd_ssc(it, rest):
    if _silent_install(it, rest):
        return
    raise Unsupported("ssc (package installation)")


@command("net")
def cmd_net(it, rest):
    if _silent_install(it, rest):
        return
    raise Unsupported("net (package installation)")


@command("do")
def cmd_do(it, rest):
    main, _ = split_top(rest, ",")
    name = unquote(main)
    if not ntpath.splitext(name)[1]:
        name += ".do"
    p = path_of(it, name, read=True)
    if not os.path.exists(p):
        raise StataError(f"file {rest.strip()} not found", 601)
    with it.local_scope({}):
        it.run_file(p)
    it.print("")
    it.print("end of do-file")


@command("run")
def cmd_run(it, rest):
    q = it.quiet
    it.quiet = q + 1
    try:
        cmd_do(it, rest)
    finally:
        it.quiet = q
