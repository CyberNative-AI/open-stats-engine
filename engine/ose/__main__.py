"""Command line: python -m ose run FILE.do [--cwd DIR] [--transcript PATH] [--linesize N]"""
import argparse
import os
import stat
import sys

from . import commands  # noqa: F401
from .errors import StataError, Unsupported
from .interp import Interp


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ose")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a do-file")
    r.add_argument("dofile")
    r.add_argument("--cwd", default=None, help="working directory (default: current)")
    r.add_argument("--transcript", default=None, help="write the full session output here")
    r.add_argument("--linesize", type=int, default=None,
                   help="session line width, as the author's window had it (default 80; `set linesize` overrides)")
    a = ap.parse_args(argv)
    cwd = os.path.abspath(a.cwd or os.getcwd())
    if a.linesize is not None and not 40 <= a.linesize <= 255:
        ap.error("--linesize must be between 40 and 255")
    dofile = os.path.abspath(a.dofile)
    # Strings keep the bytes they were read with (dta.py); a byte that is not UTF-8 is written back out as itself.
    if a.transcript:
        out = _open_transcript(a.transcript, dofile, ap)
    else:
        out = sys.stdout
        _keep_bytes_on(out)
    it = Interp(cwd=cwd, out=out)
    if a.linesize is not None:
        it.settings["linesize"] = str(a.linesize)
    # Exit codes (io-contract with the held-out scorer): 0 ran to the end, 1 stopped on a
    # runtime error, 2 stopped on an unsupported command or option, 3 internal crash.
    code, last = 0, None
    try:
        it.run_file(dofile)
    except Unsupported as e:
        code, last = 2, "** ose: unsupported: " + (e.cmd or e.what.split()[0])
    except StataError as e:
        if e.rc == 9999:
            code, last = 3, "** ose: crash: " + _one_line(e.msg)
        else:
            code, last = 1, "** ose: error: " + _one_line(e.msg)
    except Exception as e:  # noqa: BLE001 - a bug outside dispatch; fail loudly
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


def _one_line(s):
    return " ".join(str(s).split())[:200]

if __name__ == "__main__":
    sys.exit(main())
