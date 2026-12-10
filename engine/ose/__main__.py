"""Command line: python -m ose run FILE.do [options]"""
import argparse
import ntpath
import os
import stat
import sys
from pathlib import Path

from .commands.core import author_path_key, author_path_parts
from .errors import STORAGE_FAILURE_MESSAGES, StataError, Unsupported
from .interp import Interp
from .syntax import unquote


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ose")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a do-file")
    r.add_argument("dofile")
    r.add_argument("--cwd", default=None, help="working directory (default: current)")
    r.add_argument("--path-map", action="append", default=[], metavar="AUTHOR=LOCAL",
                   help="map an absolute or ~/ directory prefix or an exact cd argument to a local directory (repeatable)")
    r.add_argument("--author-paths", choices=("off", "resolve"), default="off",
                   help="resolve: an author's absolute or ~/ path that does not exist here is looked up below --cwd "
                        "by its unique trailing part; a missing cd target falls back to --cwd (default: off)")
    r.add_argument("--transcript", default=None, help="write the full session output here")
    r.add_argument("--linesize", type=int, default=None,
                   help="printed width plus one (default 80; `set linesize` overrides the printed width)")
    r.add_argument("--release", type=int, default=None,
                   help="the Stata release that wrote the log being replayed; only 13 is accepted and only the plain "
                        "`summarize` table changes (default: current layouts)")
    a = ap.parse_args(argv)
    if a.release is not None and a.release != 13:
        ap.error("--release accepts only 13")
    cwd = os.path.abspath(a.cwd or os.getcwd())
    path_maps = _path_maps(r, a.path_map, cwd)
    if a.linesize is not None and not 40 <= a.linesize <= 255:
        ap.error("--linesize must be between 40 and 255")
    dofile = os.path.abspath(a.dofile)
    # Strings keep the bytes they were read with (dta.py); a byte that is not UTF-8 is written back out as itself.
    if a.transcript:
        out = _open_transcript(a.transcript, dofile, ap)
    else:
        out = sys.stdout
        _keep_bytes_on(out)
    it = Interp(cwd=cwd, out=out, path_maps=path_maps, suggest_path_maps=True,
                author_paths=a.author_paths == "resolve")
    it.release = a.release
    if a.linesize is not None:
        it.set_width(a.linesize - 1)
    # Exit codes (io-contract with the held-out scorer): 0 ran to the end, 1 stopped on a
    # runtime error, 2 stopped on an unsupported command or option, 3 internal crash.
    code, last = 0, None
    try:
        if not os.path.isfile(dofile):
            # A user's path mistake, not an engine fault: exit 1 with the path tried and where it was resolved from.
            raise _MissingDoFile(f'do-file "{dofile}" not found. A relative do-file path starts in the shell\'s '
                                 "current directory; --cwd only sets where the do-file's own commands start. "
                                 "Run from the do-file's folder or pass its absolute path.")
        it.run_file(dofile)
    except _MissingDoFile as e:
        code, last = 1, f"** ose: error: {e}"  # whole path, never cut at the 200-character stop-line cap
    except Unsupported as e:
        code, last = 2, "** ose: unsupported: " + (e.cmd or e.what.split()[0])
    except StataError as e:
        _report_storage_failure(e)
        if e.rc == 9999:
            code, last = 3, "** ose: crash: " + _one_line(e.msg)
        else:
            code, last = 1, "** ose: error: " + _one_line(e.msg)
    except Exception as e:  # noqa: BLE001 - a bug outside dispatch; fail loudly
        _report_storage_failure(e)
        code, last = 3, f"** ose: crash: {type(e).__name__}: {_one_line(str(e))}"
    finally:
        for lg in list(it.logs):
            lg.f.close()
    if last:
        out.write(last + "\n")
    if a.transcript:
        out.close()
    if it.unsupported:
        sys.stderr.write("unsupported: " + "; ".join(it.unsupported) + "\n")
    return code


def _keep_bytes_on(stream):
    """Let a kept byte reach stdout as itself, but only where the stream would otherwise refuse it.

    `surrogateescape` differs from `strict` only on U+DC80..U+DCFF, which `strict` refuses, so the switch cannot
    change any output that already succeeded. A handler the caller chose (PYTHONIOENCODING=...:replace, or
    surrogateescape already in a C locale) stays as it is.
    """
    if getattr(stream, "errors", None) == "strict" and hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="surrogateescape")


def _open_transcript(path, dofile, parser):
    error = "--transcript must name a different file from the input do-file"
    if os.path.realpath(path) == os.path.realpath(dofile):
        parser.error(error)

    def open_checked(destination, flags):
        # Compare the opened destination before truncating, including hard links.
        fd = os.open(destination, flags & ~os.O_TRUNC)
        try:
            target = os.fstat(fd)
            try:
                source = os.stat(dofile)
            except FileNotFoundError:
                source = None  # The runner reports a missing input in the transcript.
            except OSError as exc:
                parser.error(f"cannot verify the input do-file for --transcript: {exc}")
            if source is not None and os.path.samestat(target, source):
                parser.error(error)
            if stat.S_ISREG(target.st_mode):
                os.ftruncate(fd, 0)
        except BaseException:
            os.close(fd)
            raise
        return fd

    return open(path, "w", encoding="utf-8", errors="surrogateescape", opener=open_checked)


def _path_maps(parser, values, cwd):
    bindings = {}
    for value in values:
        author, sep, local = value.partition("=")
        prefix = author_path_key(author_path_parts(author))
        key = prefix
        if not prefix:
            # A pathless token can name a cd argument, but cannot become a file path prefix.
            key = unquote(author).strip()
            if key in ("", ".", "..") or "/" in key or "\\" in key or ntpath.splitdrive(key)[0]:
                key = None
        if not sep or not local or not key or (prefix and ".." in prefix):
            parser.error("--path-map needs an absolute or ~/ AUTHOR directory or exact cd argument and a nonempty LOCAL directory")
        try:
            root = (Path(cwd) / local).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(f"--path-map cannot resolve LOCAL {local!r}: {exc}")
        if key in bindings and bindings[key][1] != root:
            parser.error(f"--path-map has conflicting destinations for {author!r}")
        bindings.setdefault(key, (author, root))
    ordered = sorted(bindings.items(), key=lambda binding: len(binding[0]), reverse=True)
    for author, root in bindings.values():
        print(f"ose: path map {author!r} -> {str(root)!r}", file=sys.stderr)
    return tuple((key, root) for key, (_, root) in ordered)


class _MissingDoFile(Exception):
    """The do-file argument names no file. Raised before the run starts, so nothing else has happened."""


def _one_line(s):
    return " ".join(str(s).split())[:200]


def _report_storage_failure(error):
    if os.environ.get("OSE_REPORT_STORAGE_FAILURE") != "1":
        return
    # Dispatch may have converted the operating-system exception into a language error.
    while error is not None:
        if isinstance(error, OSError) and error.errno in STORAGE_FAILURE_MESSAGES:
            print(STORAGE_FAILURE_MESSAGES[error.errno], file=sys.stderr)
            return
        error = error.__cause__ or error.__context__


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as e:
        # Opening or closing the transcript can fail outside the dispatch loop.
        _report_storage_failure(e)
        raise
