"""List every file the default browser build serves, with its licence notice.

    python3 web/build.py && python3 web/inventory.py [--out FILE]

Writes one tab-separated row per served file (path, bytes, SHA-256, notice), sorted by path,
with LF line ends, so two runs on the same build are byte-identical. Nothing is written and the
exit status is 1 when the build is not a public build: a file with no notice row, a notice row
with no file, a missing notice, an author file (`examples/`, `.dta`, `.do`), or a link. The
inventory is not itself served, so it does not list itself.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

WEB = Path(__file__).resolve().parent
NOTICES = WEB / "notices"
NOTICE_DIR = "third-party-notices"
AUTHOR_SUFFIXES = (".dta", ".do", ".ado", ".log", ".smcl")


def read_map(path):
    with path.open(newline="", encoding="utf-8") as file:
        return {row["served_path"]: row["notices"].split(";")
                for row in csv.DictReader(file, delimiter="\t")}


def inventory(root, notice_map):
    """Return (rows, problems) for the files under root."""
    problems = []
    served = {}
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix().encode()):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            problems.append(f"{name}: is a link")
        elif path.is_file():
            served[name] = path
        elif not path.is_dir():
            problems.append(f"{name}: is not a regular file")
    for name in served:
        top = name.split("/", 1)[0]
        if top == "examples" or name.lower().endswith(AUTHOR_SUFFIXES) or top.startswith(".replication"):
            problems.append(f"{name}: author or replication file in a public build")

    def notice_present(entry):
        if entry == "(is a notice)":
            return True
        if entry.endswith("/"):
            return any(n.startswith(entry) for n in served)
        return entry in served

    rows = []
    for name, path in served.items():
        if name.startswith(NOTICE_DIR + "/"):
            notices = ["(is a notice)"]
        elif name in notice_map:
            notices = notice_map[name]
            for entry in notices:
                if not notice_present(entry):
                    problems.append(f"{name}: notice {entry} is not in the build")
        else:
            problems.append(f"{name}: no notice row in web/notices/files.tsv")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append((f"./{name}", path.stat().st_size, digest, ";".join(notices)))
    for name in notice_map:
        if name not in served:
            problems.append(f"{name}: listed in web/notices/files.tsv but not served")
    return rows, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=WEB / ".build", help="the built directory")
    parser.add_argument("--map", type=Path, default=NOTICES / "files.tsv", help="served file to notice")
    parser.add_argument("--out", type=Path, help="write the TSV here instead of standard output")
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        parser.error(f"{args.root} does not exist. Run python3 web/build.py first.")
    rows, problems = inventory(args.root, read_map(args.map))
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    lines = ["\t".join(map(str, row)) for row in rows]
    text = "".join(line + "\n" for line in ["path\tbytes\tsha256\tnotice", *lines])
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
