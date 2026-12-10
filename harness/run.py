#!/usr/bin/env python3
"""Run cases and write a score.

  run.py [--set open] [--case ID] [--out DIR]

Deterministic, no model. Writes DIR/score.json and DIR/results.json.
A case whose source says "fetch": "opt-in" is skipped by a set run (one stderr line each, no request for its
files) and runs when named with --case. It is listed as skipped_opt_in, outside the score.
"""
import argparse
import collections
import difflib
import glob
import json
import ntpath
import re
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PureWindowsPath

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "engine"))
import cases as C  # noqa: E402
import logmatch as L  # noqa: E402
from ose.errors import STORAGE_FAILURE_MESSAGES  # noqa: E402
from ose.lexer import logical_lines  # noqa: E402
from ose.syntax import scan, split_top, unquote  # noqa: E402


def engine_python(environ):
    """The Python the engine runs on, and which setting chose it: (interpreter, "default" | "OSE_PYTHON").

    An empty OSE_PYTHON counts as unset, as in the repository's shell scripts (`${OSE_PYTHON:-...}`). A value with a
    directory part is read from the directory the harness was started in, where the README's commands run, not from
    engine/, where the engine runs. A bare name (`python3`) is looked up on PATH, as before.
    """
    value = environ.get("OSE_PYTHON", "")
    if not value:
        return sys.executable, "default"
    if os.sep in value or (os.altsep and os.altsep in value):
        value = os.path.abspath(value)
    return value, "OSE_PYTHON"


PY, PY_SOURCE = engine_python(os.environ)
OVERRIDE_NOTE = ("OSE_PYTHON is set: the harness uses it to choose the engine interpreter "
                 "(each case in results.json says engine_python: OSE_PYTHON). To run without it: "
                 "env -u OSE_PYTHON <the same command>")


class EngineStorageFailure(RuntimeError):
    """A case did not produce a measurement because the engine could not write."""


def log_linesize(text):
    """The author's line width, read off the rule above the log header ("log:" / "name:"): width + 1.

    HNPXO1 shows a 79-wide rule with the documented default of 80. No header: None (the engine uses 80).
    The held-out scorer derives the width the same way, independently.
    """
    lines = text.splitlines()
    for i, l in enumerate(lines[:-1]):
        if len(l) >= 40 and set(l) == {"-"} and re.match(r"^\s*(log|name):", lines[i + 1]):
            return len(l) + 1
    return echo_wrap_linesize(lines)


BANNER = re.compile(r"^[ _/]*(\d+)\.\d+\s+Copyright 1985-\d{4}\s+StataCorp\b")


def log_release(text):
    """The Stata release the log's own banner names, as `--release N` takes it: 13 or None.

    Read only from a single start-up banner line (logo art, then the release number, the copyright years from 1985
    and the vendor's name; see BANNER) in the first 20 lines. No banner, a second banner anywhere (a restart), or a release other than 13: None, and
    the engine prints its current layouts. The engine never reads the release from the do-file.
    """
    lines = text.splitlines()
    hits = [(i, m.group(1)) for i, l in enumerate(lines) if (m := BANNER.match(l))]
    if len(hits) == 1 and hits[0][0] < 20 and hits[0][1] == "13":
        return 13
    return None


def echo_wrap_linesize(lines):
    """No header: the width at which the log cuts its long command echoes, + 1.

    An echo line followed by a `> ` line was cut at linesize - 1, unless it ends in `///` or `/*` (the authors' own
    line break). Read only when one cut length covers at least 10 cuts and more than half of them; else None (the
    engine uses 80). Open set, 11-26: 30 logs have both readings; 29 agree, and 9N6PBH cuts at 90 because its do-file
    runs `set linesize 90` (the header shows the width before it). Headerless: UYWSDC 116 of 117 cuts at 136 (137),
    G1UYL0 at 79 (80, the default).
    """
    cuts = collections.Counter(len(lines[i - 1]) for i in range(1, len(lines))
                               if lines[i].startswith("> ") and lines[i - 1].startswith((". ", "> "))
                               and not lines[i - 1].rstrip().endswith(("///", "/*")))
    if not cuts:
        return None
    width, n = cuts.most_common(1)[0]
    if n >= 10 and 2 * n > sum(cuts.values()) and width >= 40:
        return width + 1
    return None


def _selection(case, source):
    """The authored lines the authors ran (decision §15): from `selection_from` to the end, else all of them.

    A do-editor selection run (the log shows `do` of an editor temp file) starts at a later do-file line; the
    manifest names that line, and the replay runs the same suffix of the authored file, byte for byte.
    """
    with open(source, "rb") as authored:
        data = authored.read()
    start = case.get("selection_from")
    if start is None:
        return data
    lines = data.splitlines(keepends=True)
    if not isinstance(start, int) or isinstance(start, bool) or not 2 <= start <= len(lines):
        raise ValueError(f"{case['id']}: invalid selection_from fixture")
    # The cut must not split a statement or a comment: refuse after a `///` line, inside an open `/* */`, or after
    # any `#delimit` (a `;` statement can span the cut). Conservative: a refusal means the case keeps the whole file.
    head = b"".join(lines[:start - 1])
    if (lines[start - 2].rstrip().endswith(b"///") or head.count(b"/*") != head.count(b"*/")
            or re.search(rb"^\s*#d(?:elimit|elimi|elim|eli|el)?\b", head, re.M)):
        raise ValueError(f"{case['id']}: selection_from cuts a statement")
    return b"".join(lines[start - 1:])


def case_entrypoint(case, workspace, cwd):
    """The script the replay runs: the authored do-file, or the part of it the authors ran (decision §15),
    after recreating a dataset already in memory at the start of an authored script."""
    source = os.path.join(workspace, case["dofile"])
    initial = case.get("initial_dataset")
    if initial is None and case.get("selection_from") is None:
        return source
    body = _selection(case, source)
    # A fixed name beside the workspace root: a random one leaks into diagnostics and differs run to run.
    if initial is None:
        entry = os.path.join(workspace, "_ose_selection_" + os.path.basename(case["dofile"]))
        with open(entry, "wb") as out:
            out.write(body)
        return entry
    if (initial not in {C.workspace_path(case, f) for f in case["files"] if f.get("sha256")}
            or not re.fullmatch(r"[A-Za-z0-9_./ -]+\.dta", initial)
            or initial.startswith("/") or ".." in initial.split("/")):
        raise ValueError(f"{case['id']}: invalid initial_dataset fixture")
    data = os.path.relpath(os.path.join(workspace, initial), cwd)
    entry = os.path.join(workspace, "_ose_preload_" + os.path.basename(case["dofile"]))
    with open(entry, "wb") as out:
        out.write(f'quietly use "{data}", clear\n'.encode())
        out.write(body)
    return entry


CD_LINE = re.compile(r'\s*cd\s+(?:"([^"]+)"|([^"]*?[^\s"]))\s*')
READ_LINE = re.compile(r"(use|u|merge|joinby|infile)\s+(.+)", re.IGNORECASE)
READ_FILE = re.compile(r"""(?:`".*?"'|"[^"]*"|[^\s"`]+)(?=\s|$)""")
USING = re.compile(r"(?<!\S)using(?=\s|$)", re.IGNORECASE)


def _read_directory(text):
    hit = READ_LINE.fullmatch(text)
    if not hit:
        return None
    command, arguments = hit.groups()
    main, _ = split_top(arguments)
    top_level = {index for index, _, depth, quoted in scan(main) if not depth and not quoted}
    using = next((match for match in USING.finditer(main) if match.start() in top_level), None)
    if using:
        main = main[using.end():].lstrip()
    elif command.lower() not in {"u", "use"}:
        return None
    token = READ_FILE.match(main)
    if not token:
        return None
    tail = main[token.end():].split(maxsplit=1)
    if tail and (command.lower() not in {"u", "use"} or tail[0].lower() not in {"if", "in"}):
        return None
    name = unquote(token[0])
    if not (name.startswith(("/", "~/")) or PureWindowsPath(name).is_absolute()):
        return None
    if name.endswith(("/", "\\")) or any(char in name for char in "`$\x00"):
        return None
    if ".." in re.split(r"[/\\]", name):
        return None
    directory = ntpath.dirname(name)
    return "~/" if directory == "~" else directory


def _semicolon_mode_at(lines, n):
    """True when the last `#delimit` before do-file line N switched to `;`."""
    mode = False
    for line in lines[:n - 1]:
        m = re.match(r"\s*#delimit\s*(\S*)", line)
        if m:
            mode = m.group(1).startswith(";")
    return mode


def case_path_maps(case, workspace):
    """`--path-map` arguments for a case.

    Each entry names an authored `cd` or a file read on a single do-file line (1-based).
    Its directory maps to LOCAL, relative to the starting cwd and inside the workspace.
    """
    maps = case.get("path_maps") or []
    if not maps:
        return []
    source = (Path(workspace) / case["dofile"]).read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    reads = collections.defaultdict(list)
    if any(isinstance(m, dict) and "read_line" in m for m in maps):
        for line in logical_lines(source):
            reads[line.lineno].append(line)
    root = Path(workspace).resolve()
    cwd = root / case.get("cwd", ".")
    args = []
    for m in maps:
        if not isinstance(m, dict) or set(m) not in ({"cd_line", "local"}, {"read_line", "local"}):
            raise ValueError(f"{case['id']}: invalid path_maps entry {m!r}")
        n, local = m.get("cd_line", m.get("read_line")), m["local"]
        author = None
        if type(n) is int and 1 <= n <= len(lines):
            if "cd_line" in m:
                hit = CD_LINE.fullmatch(lines[n - 1])
                author = hit and (hit.group(1) or hit.group(2))
                # Under `#delimit ;` the statement's own `;` ends the line and is not part of the directory.
                if author and hit.group(2) and author.endswith(";") and _semicolon_mode_at(lines, n):
                    author = author[:-1].rstrip()
            elif len(reads[n]) == 1 and len(reads[n][0].raw) == 1:
                author = _read_directory(reads[n][0].text)
        if (not author or "=" in author or not isinstance(local, str) or not local
                or local.startswith(("/", "\\")) or ntpath.splitdrive(local)[0] or "\x00" in local
                or ".." in re.split(r"[/\\]", local)
                or not (cwd / local).resolve().is_relative_to(root)):
            raise ValueError(f"{case['id']}: invalid path_maps entry {m!r}")
        args += ["--path-map", f"{author}={local}"]
    return args


UNSCORED = ("fetch_failed", "staging_refused", "not_started")  # no engine run: the case is listed in score.json, never scored


def unscored(case, status, message, secs):
    """A case the engine never ran: no exit code, no commands, no score."""
    return {"id": case["id"], "package": case["source"]["doi"], "status": status, "exit": None,
            "seconds": round(secs, 2), "stderr": message, "summary": L.summarize([]), "commands": [],
            "engine_python": PY_SOURCE}


def fetch_failed(case, err, secs):
    """A case whose inputs could not be fetched. The record names the archive file ID."""
    return unscored(case, "fetch_failed", f"input not fetched: {err}", secs)


def staging_refused(case, err, secs):
    """A case whose inputs the case builder would not stage (harness/staging.py): the do-file reads and overwrites a
    deposited file in an order it cannot settle. The record names the file and the do-file lines."""
    return unscored(case, "staging_refused", f"inputs not staged: {err}", secs)


def launch_failure(err):
    """One line for an engine that could not be started. No path: results.json is the file readers share."""
    why = type(err).__name__ + (f": {err.strerror}" if err.strerror else "")
    if PY_SOURCE == "OSE_PYTHON":
        return (f"engine not started: OSE_PYTHON does not name a Python this harness can start ({why}). "
                "Set it to a Python with numpy and scipy, or run without it: env -u OSE_PYTHON <the same command>")
    return f"engine not started: the Python running the harness could not be started again ({why})"


def shareable(text, work):
    """The engine's error output with this machine's folders named, not spelled out: results.json is the file people
    share. The work folder, the repository and the home folder become <work>, <repo> and ~ (longest first)."""
    home = os.path.expanduser("~")
    for path, name in ((os.path.abspath(work), "<work>"), (ROOT, "<repo>"), (home, "~")):
        if len(path) > 1:  # never "/" or empty
            text = re.sub(re.escape(path) + r"(?![\w.-])", lambda _: name, text)
    return text


def run_case(case, work, timeout=600):
    # Rules section 3 (.24): the transcript scored is this invocation's own. The engine writes into a directory made
    # for this run alone, and any transcript a previous run left at the kept path is removed before the engine starts,
    # so a run that ends before it opens its transcript is scored with none, never with an earlier run's bytes.
    # Removed before the inputs are fetched, so a case whose fetch fails leaves no earlier transcript either.
    transcript = os.path.join(work, case["id"] + ".transcript.log")
    if os.path.lexists(transcript):
        os.unlink(transcript)
    t0 = time.time()
    try:
        ws = C.workspace(case, os.path.join(work, case["id"]))
        expected = C.expected_text(case)
    except C.FetchError as err:
        return fetch_failed(case, err, time.time() - t0)
    except C.staging.StagingRefused as err:
        return staging_refused(case, err, time.time() - t0)
    cwd = os.path.join(ws, case.get("cwd", "."))
    own_dir = tempfile.mkdtemp(prefix=case["id"] + ".run-", dir=work)
    own = os.path.join(own_dir, "transcript.log")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "engine"), OSE_REPORT_STORAGE_FAILURE="1")
    ls = log_linesize(expected)
    rel = log_release(expected)
    # decisions §23: every case runs in replication mode, so an author's missing absolute path resolves by one rule.
    extra = (["--linesize", str(ls)] if ls else []) + (["--release", str(rel)] if rel else []) + \
        ["--author-paths", "resolve"] + case_path_maps(case, ws)
    t0 = time.time()
    code, timed_out = None, False
    storage_failure = None
    try:
        p = subprocess.run([PY, "-s", "-m", "ose", "run", case_entrypoint(case, ws, cwd), "--cwd", cwd,
                            "--transcript", own] + extra, env=env, capture_output=True, text=True, timeout=timeout,
                           cwd=os.path.join(ROOT, "engine"))
        code = p.returncode
        if code:
            storage_failure = next((line for line in p.stderr.splitlines()
                                    if line in STORAGE_FAILURE_MESSAGES.values()), None)
        status = {0: "ok", 1: "error", 2: "unsupported", 3: "crash"}.get(code, "crash")
        stderr = shareable(p.stderr, work)[-2000:]
    except OSError as err:
        # Missing, not executable, not a program: the engine never ran, so there is nothing to score.
        shutil.rmtree(own_dir, ignore_errors=True)
        return unscored(case, "not_started", launch_failure(err), time.time() - t0)
    except subprocess.TimeoutExpired:
        # No process status exists: the scorer is told the run timed out, never handed a stand-in exit code
        # (rules section 3, .23).
        status, stderr, timed_out = "timeout", "", True
    secs = time.time() - t0
    # io-contract: the scored record is the engine's transcript, the same file the held-out scorer reads.
    actual = None
    if os.path.exists(own):
        with open(own, "rb") as f:
            actual = f.read().decode("utf-8", "replace")
        os.replace(own, transcript)  # kept beside the workspace, for rescoring and evidence
    shutil.rmtree(own_dir, ignore_errors=True)
    if storage_failure:
        raise EngineStorageFailure(f"{case['id']}: {storage_failure}")
    # Section 1 (.15) reads unread echoes from the case's own do-file, the authored file, pinned by its sha256.
    dofile = open(os.path.join(ws, case["dofile"]), "rb").read().decode("utf-8", "replace")
    # Section 6 (.16): a run under --author-paths resolve (every case, decisions §23) is a run with a declared map.
    res = L.match_logs(expected, actual, exit_code=code, dofile_text=dofile,
                       path_mapped=True, timed_out=timed_out,
                       # Section 6 (.31): the directory the engine ran in, as the engine reads `--cwd`.
                       run_cwd=os.path.abspath(os.path.join(ROOT, "engine", cwd)))
    return {"id": case["id"], "package": case["source"]["doi"], "status": status, "exit": code,
            "seconds": round(secs, 2), "stderr": stderr, "summary": L.summarize(res), "commands": res,
            **({"directive_residual": res.directive_residual} if res.directive_residual else {}),
            "engine_python": PY_SOURCE}


def bootstrap(results, reps=2000, seed=20261124):
    """Package-level bootstrap interval (95%) on the pooled headline score."""
    import random
    pk = {}
    for r in results:
        a = pk.setdefault(r["package"], [0, 0])
        a[0] += r["summary"]["matched"]
        a[1] += r["summary"]["commands"]
    vals = list(pk.values())
    if len(vals) < 2:
        return None
    rng = random.Random(seed)
    est = []
    for _ in range(reps):
        smp = [vals[rng.randrange(len(vals))] for _ in vals]
        d = sum(v[1] for v in smp)
        if d:
            est.append(sum(v[0] for v in smp) / d)
    est.sort()
    return [round(est[int(0.025 * len(est))], 4), round(est[int(0.975 * len(est)) - 1], 4)]

ENGINE_STORAGE_FAILURE = 5  # a case hit a full disk or quota inside the engine: nothing is scored
REPORT_NOT_WRITTEN = 4  # exit status: 1 is a set with a case not run, 2 a usage error, 5 an engine storage failure


class ReportNotWritten(Exception):
    def __init__(self, name, cause):
        super().__init__(f"{name}: {cause}")
        self.name, self.cause = name, cause


def write_reports(out, reports):
    """Write every report completely, or leave none at its final name.

    Each report goes to a hidden temporary file in OUT and is flushed, synced and closed there; only when all of them
    are complete are they renamed into place. A full disk shows up at write, flush or close, so a report is never
    left empty or cut short under its real name. On failure the temporaries (and any report already renamed) are
    removed and ReportNotWritten names the report. The files get the mode a plain open(..., "w") would give.
    """
    mask = os.umask(0)
    os.umask(mask)
    staged, placed, name = [], [], None
    try:
        for name, data in reports:
            fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=out)
            staged.append((tmp, os.path.join(out, name)))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), 0o666 & ~mask)
                json.dump(data, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
        for (tmp, final), (name, _) in zip(staged, reports):
            os.replace(tmp, final)
            placed.append(final)
    except BaseException as err:
        for path in [t for t, _ in staged] + placed:
            try:
                os.unlink(path)
            except OSError:
                pass
        if isinstance(err, OSError):
            raise ReportNotWritten(name, err) from err
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="open")
    ap.add_argument("--case", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "out"))
    a = ap.parse_args()
    # The engine runs with cwd=engine/ (run_case), so every path handed to it must be absolute.
    a.out = os.path.abspath(a.out)
    case_dir = os.path.join("tests", "cases", a.set)
    files = sorted(glob.glob(os.path.join(ROOT, case_dir, "*.json")))
    cs = [C.load(f) for f in files]
    skipped = []
    if a.case is None:
        # Before any download: an opt-in case is named to be run, never swept in with its set.
        try:
            reasons = {c["id"]: C.opt_in(c) for c in cs}
        except ValueError as error:
            ap.error(str(error))
        skipped = [{"id": c["id"], "package": c["source"]["doi"], "status": "skipped_opt_in",
                    "reason": reasons[c["id"]]} for c in cs if reasons[c["id"]]]
        cs = [c for c in cs if not reasons[c["id"]]]
        for r in skipped:
            print(f"skipped {r['id']}: {r['reason']}; run it with --case {r['id']}", file=sys.stderr)
    if a.case is not None:
        selected = [c for c in cs if c["id"] == a.case]
        if not selected:
            nearby = difflib.get_close_matches(a.case, [c["id"] for c in cs])
            message = (f"unknown case ID {a.case!r} for --set {a.set!r} ({len(cs)} cases). "
                       f"Check the case files in {case_dir!r}.")
            if nearby:
                message += f" Close IDs: {', '.join(nearby)}."
            message += f" Nothing was written to {a.out}."
            stale = [name for name in ("results.json", "score.json")
                     if os.path.lexists(os.path.join(a.out, name))]
            if stale:
                verb = "is" if len(stale) == 1 else "are"
                message += f" The {' and '.join(stale)} there {verb} from an earlier run."
            ap.error(message)
        cs = selected
    os.makedirs(a.out, exist_ok=True)
    # A report left by an earlier run must never read as this run's: removed before the first case starts.
    for name in ("results.json", "score.json"):
        if os.path.lexists(os.path.join(a.out, name)):
            os.unlink(os.path.join(a.out, name))
    work = os.path.join(a.out, "work")
    if PY_SOURCE == "OSE_PYTHON":
        print(OVERRIDE_NOTE, file=sys.stderr)
    try:
        all_results = [run_case(c, work) for c in cs]
    except EngineStorageFailure as error:
        print(f"The score was not saved: {error}. Free space or choose another output folder, then rerun.",
              file=sys.stderr)
        sys.exit(ENGINE_STORAGE_FAILURE)
    failed = [r for r in all_results if r.get("status") in ("fetch_failed", "staging_refused")]
    not_started = [r for r in all_results if r.get("status") == "not_started"]
    # A case that could not be fetched or whose engine could not start was never run: it is listed, not scored.
    results = [r for r in all_results if r.get("status") not in UNSCORED]
    keys = list(results[0]["summary"]) if results else []
    tot = {k: sum(r["summary"][k] for r in results) for k in keys}
    full = sum(1 for r in results if r["summary"]["commands"] and r["summary"]["matched"] == r["summary"]["commands"])
    # .42: leftover directive output is reported beside the score. It is a count of cases, in no ratio.
    directive_residual_cases = sum(1 for r in results if r.get("directive_residual"))
    blockers = {}
    for r in results:
        first = next((c for c in r["commands"] if not c["excluded"] and c["cls"] != "MATCH"), None)
        if first:
            w = L._cmd_body(first["cmd"]).split()[0] if first["cmd"] else "?"
            blockers.setdefault(f'{first["cls"]}:{w}', []).append(r["id"])
    pk = {}
    for r in results:
        acc = pk.setdefault(r["package"], [0, 0])
        acc[0] += r["summary"]["matched"]
        acc[1] += r["summary"]["commands"]

    def ratio(n, d):
        return round(n / d, 4) if d else None
    score = {
        "date": time.strftime("%Y-%m-%d"), "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "set": a.set, "rules": L.MATCH_RULES_VERSION, "wording_table": L.WORDING_HASH[:12], "cases": len(results), "packages": len(pk),
        "cases_fully_matched": full, **tot, "directive_residual_cases": directive_residual_cases,
        "score": ratio(tot.get("matched", 0), tot.get("commands", 0)),
        "score_interval_95": bootstrap(results),
        "score_package_mean": ratio(sum(v[0] / v[1] for v in pk.values() if v[1]), sum(1 for v in pk.values() if v[1])),
        "score_unwitnessed": ratio(tot.get("matched_unwitnessed", 0), tot.get("commands", 0)),
        "score_strict": ratio(tot.get("matched_strict", 0), tot.get("commands", 0)),
        "score_with_output": ratio(tot.get("with_output_matched", 0), tot.get("with_output", 0)),
        "first_failure_by_command": {k: len(v) for k, v in sorted(blockers.items(), key=lambda kv: -len(kv[1]))},
    }
    for status in ("fetch_failed", "staging_refused"):
        if any(r["status"] == status for r in failed):
            score[status] = [r["id"] for r in failed if r["status"] == status]
    if not_started:
        score["not_started"] = [r["id"] for r in not_started]
    if skipped:
        score["skipped_opt_in"] = [r["id"] for r in skipped]
    try:
        write_reports(a.out, [("results.json", all_results + skipped), ("score.json", score)])
    except ReportNotWritten as err:
        print(f"The score was not saved: could not write {err.name} in {a.out}: {err.cause}\n"
              f"Neither results.json nor score.json was left there, and no score is printed: this run is not "
              f"complete. Free some space or choose another --out folder, then run again.", file=sys.stderr)
        sys.exit(REPORT_NOT_WRITTEN)
    print(json.dumps(score, indent=1))
    if failed:
        for r in failed:
            print(f"{r['id']}: {r['stderr']}", file=sys.stderr)
    # The launch message is the same for every case: printed once, not once per case.
    for message in dict.fromkeys(r["stderr"] for r in not_started):
        print(message, file=sys.stderr)
    if failed or not_started:
        refused = sum(r["status"] == "staging_refused" for r in failed)
        inputs = ("inputs not fetched" if not refused else "inputs not staged" if refused == len(failed)
                  else f"{len(failed) - refused} inputs not fetched, {refused} not staged")
        why = (inputs if not not_started else "engine not started" if not failed
               else f"{inputs}, {len(not_started)} engine not started")
        print(f"{len(failed) + len(not_started)} of {len(all_results)} cases not run ({why}); the score covers the "
              f"other {len(results)}. Reports: {os.path.join(a.out, 'results.json')}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
