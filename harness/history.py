"""Daily score helpers.

  history.py SCORE COMMIT          print one history line: the score JSON plus the commit it was produced from
  history.py label SCORE RESULTS NOTE
                                   name the opt-in cases a set run skipped in SCORE (read from RESULTS); NOTE is
                                   the coverage_change text
"""
import json
import sys


def label(score, results, note):
    """Add excluded_cases (the skipped_opt_in records' ids) and coverage_change to a score; none skipped, no labels."""
    ids = sorted(r["id"] for r in results if r.get("status") == "skipped_opt_in")
    if ids:
        score["excluded_cases"] = ids
        score["coverage_change"] = note
    return score


if __name__ == "__main__":
    if sys.argv[1] == "label":
        path, results, note = sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4]
        with open(path) as f:
            score = json.load(f)
        with open(path, "w") as f:
            json.dump(label(score, results, note), f, indent=1, sort_keys=True)
    else:
        d = json.load(open(sys.argv[1]))
        d["commit"] = sys.argv[2]
        d.pop("first_failure_by_command", None)
        print(json.dumps(d, sort_keys=True))
