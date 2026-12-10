"""Case files, fetching and workspace layout.

A case is a JSON file under tests/cases/<set>/<id>.json:

  {"id": ..., "set": "open" | "heldout",
   "source": {"archive": "Harvard Dataverse", "doi": ..., "version": ..., "licence": ...,
              "licence_note": ..., "retrieved": "YYYY-MM-DD",
              "fetch": "opt-in", "fetch_reason": "..."},   (the last two optional, see opt_in)
   "files": [{"path": "data/analytical/final.dta", "file_id": 14443919, "original": true,
              "sha256": ...}, ...],
   "dofile": "02_analysis/15_figure_a1_distance_distribution.do",
   "cwd": ".",
   "expected_log": {"file_id": ..., "sha256": ...},
   "produced_log": "output/logs/02_analysis/15_figure_a1_distance_distribution.log",
   "path_maps": [{"cd_line": 12, "local": "."}]}

path_maps (optional) is what a user passes as `ose run --path-map AUTHOR=LOCAL`.
`cd_line` names a do-file line holding the author's own `cd`. A `read_line`
entry names a line with a literal path read by `use`/`u`, `merge`, `joinby`
or `infile`. Both use 1-based line numbers. AUTHOR comes from the do-file
at run time, so the manifest carries no author text. LOCAL is a relative
directory inside the workspace. Every case also runs under `--author-paths resolve`
(decisions §23); a case that still needs path_maps says why in `path_maps_reason`, dated.

A case whose source says `"fetch": "opt-in"` (with a short `fetch_reason`) is left out of a set run and
downloads nothing until it is named with --case.

Files are fetched at test time into the cache (bulk storage), checked
against the recorded sha256, and staged read-only into a fresh workspace (a writable copy when the
do-file overwrites them).
"""
import hashlib
import json
import os
import shutil
import http.client
import urllib.request

import staging

CACHE = os.environ.get("OSE_CACHE", os.path.expanduser("~/.cache/open-stats-engine"))
UA = "open-stats-engine-harness/0.1"
DV = "https://dataverse.harvard.edu/api/access/datafile/"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FetchError(RuntimeError):
    """An input the case needs could not be fetched or failed its sha256 check. Names the archive file ID."""

    def __init__(self, file_id, path, reason):
        super().__init__(file_id, path, reason)
        self.file_id, self.path, self.reason = file_id, path, reason

    def __str__(self):
        return f"Dataverse file {self.file_id}" + (f" ({self.path})" if self.path else "") + f": {self.reason}"


def fetch(entry, archive="dataverse"):
    fid = entry["file_id"]
    orig = entry.get("original", False)
    d = os.path.join(CACHE, archive)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{fid}{'.orig' if orig else ''}")
    if not os.path.exists(p):
        url = DV + str(fid) + ("?format=original" if orig else "")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=600) as r, open(p + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
        except (OSError, http.client.HTTPException) as e:  # URLError, HTTPError, timeouts, a cut-off body
            if os.path.lexists(p + ".part"):
                os.unlink(p + ".part")
            raise FetchError(fid, entry.get("path"), f"not in cache and the download failed: {e}") from e
        os.replace(p + ".part", p)
    want = entry.get("sha256")
    if want and sha256(p) != want:
        raise FetchError(fid, entry.get("path"), f"sha256 mismatch for file {fid}")
    return p


def opt_in(case):
    """The reason a set run leaves this case out, or None when it runs with its set.

    `source.fetch` is absent (the case runs with its set) or "opt-in" (it runs only when named with --case, and
    `source.fetch_reason` says why in one line). Any other value, or an opt-in case with no reason, is refused: a
    misspelt value must not fall back to downloading the files.
    """
    source = case.get("source", {})
    if "fetch" not in source:
        return None
    reason = source.get("fetch_reason")
    if source["fetch"] != "opt-in" or not isinstance(reason, str) or not reason.strip() or "\n" in reason:
        raise ValueError(f"{case.get('id')}: source.fetch must be \"opt-in\" with a one-line fetch_reason")
    return reason.strip()


def load(path):
    with open(path) as f:
        return json.load(f)


def workspace_path(case, entry):
    """Resolve an unquoted input basename from the pinned do-file when requested.

    filename_from_dofile identifies a line and the SHA-256 of the original
    Dataverse basename. The file_id and payload sha256 still identify the data.
    """
    if "filename_from_dofile" not in entry:
        return entry["path"]
    ref = entry["filename_from_dofile"]
    program = next((f for f in case["files"] if f.get("path") == case["dofile"]), None)
    if ("path" in entry or not program or not program.get("sha256") or not entry.get("sha256")
            or type(entry.get("file_id")) is not int or entry["file_id"] <= 0
            or type(program.get("file_id")) is not int or program["file_id"] <= 0
            or not isinstance(ref, dict) or type(ref.get("line")) is not int):
        raise ValueError("invalid file name reference")
    with open(fetch(program), encoding="utf-8") as source:
        lines = source.read().splitlines()
    n = ref["line"]
    if not 1 <= n <= len(lines):
        raise ValueError("file name reference outside pinned program")
    names = [word for word in lines[n - 1].split()
             if hashlib.sha256(word.encode()).hexdigest() == ref.get("sha256")]
    if (len(names) != 1 or names[0] in (".", "..")
            or any(c in names[0] for c in ("/", "\\", ":", "\x00"))):
        raise ValueError("expected one safe matching basename in the pinned program")
    return names[0]


def write_plan(case):
    """Staged deposited files the do-file overwrites, by workspace path, with the order it reads and writes them
    (staging.plan). Raises staging.StagingRefused when that order cannot be settled."""
    by_path = {workspace_path(case, e): e for e in case["files"]}

    def read_text(path):
        with open(fetch(by_path[path]), encoding="utf-8", errors="replace") as f:
            return f.read()
    return staging.plan(case, list(by_path), read_text)


def workspace(case, root):
    """Stage private copies, writable only for files the replay must overwrite."""
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root)
    writes = write_plan(case)   # a refusal leaves the fresh root empty
    for d in case.get("dirs", []):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    for e in case["files"]:
        path = workspace_path(case, e)
        src = fetch(e)
        dst = os.path.join(root, path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o600 if path in writes else 0o444)
    return root


def expected_text(case):
    try:
        p = fetch(case["expected_log"])
    except FetchError as e:
        e.path = e.path or "the authors' log"
        raise
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()
