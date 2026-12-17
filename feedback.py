"""The private feedback loop: what may leave this computer after running on private reports.

On real data there is no answer key, so the only signals are the self-checks
(checks.py) and disagreement between runs. This file turns them into COUNTS,
broken down by report-format features computed on this machine (for example
"haemoglobin unit = mmol/L"). Nothing else is included:

  - no report text, no values, no dates, no names, no case ids;
  - every string must come from a fixed vocabulary (step names, issue codes,
    answer field names, format features and their values) - assert_safe()
    refuses anything else;
  - counts below MIN_CELL in a feature breakdown are suppressed, so a rare
    combination cannot point to one report.

orchestrate_cloud.py --feedback <file> sends this to the cloud model, which
revises the step prompts; the revision is accepted only if it does at least as
well on the made-up practice set.

    python feedback.py results/<tag>     # rebuild and print results/<tag>/feedback.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import checks

MIN_CELL = 3
KEYS = {"task", "n_reports", "n_runs", "min_cell", "steps", "runs", "retried", "issues_first_try",
        "issues_after_retries", "by_feature", "feature", "value", "issue", "count", "of_runs",
        "runs_disagree_on", "flagged_for_review", "flag_reasons", "note"}
NOTE = "Counts only, from self-checks on private reports. No report text, values, dates or identifiers."


def build(task, cases, runs_by_case: dict, final: dict, meta: dict | None = None) -> dict:
    feats = {c["id"]: task.format_features(c["report"]) for c in cases}
    steps = {}
    n_runs = 0
    for st in task.STEPS:
        first, last, retried, runs = Counter(), Counter(), 0, 0
        cell, tot = Counter(), Counter()
        for c in cases:
            for r in runs_by_case.get(c["id"], []):
                if st not in (r.get("issues") or {}):
                    continue
                runs += 1
                f_codes = (r.get("first_issues") or {}).get(st, [])
                first.update(f_codes)
                last.update(r["issues"][st])
                retried += (r.get("attempts") or {}).get(st, 1) > 1
                for fk, fv in feats[c["id"]].items():
                    tot[(fk, fv)] += 1
                    for code in f_codes:
                        cell[(fk, fv, code)] += 1
        n_runs = max(n_runs, runs)
        by_feature = [{"feature": fk, "value": fv, "issue": code, "count": k, "of_runs": tot[(fk, fv)]}
                      for (fk, fv, code), k in sorted(cell.items()) if k >= MIN_CELL]
        steps[st] = {"runs": runs, "retried": retried, "issues_first_try": dict(first),
                     "issues_after_retries": dict(last), "by_feature": by_feature}
    disagree = Counter()
    for c in cases:
        runs = runs_by_case.get(c["id"], [])
        for f in task.FIELDS:
            if len({r.get(f) for r in runs}) > 1:
                disagree[f] += 1
    flagged = [final[c["id"]] for c in cases if final.get(c["id"], {}).get("review")]
    reasons = Counter()
    for d in flagged:
        for r in d.get("reasons", []):
            reasons[r.split(":")[0]] += 1
    fb = {"task": task.NAME, "n_reports": len(cases), "n_runs": n_runs, "min_cell": MIN_CELL, "steps": steps,
          "runs_disagree_on": dict(disagree), "flagged_for_review": len(flagged), "flag_reasons": dict(reasons),
          "note": NOTE}
    assert_safe(fb, task)
    return fb


def _vocab(task) -> set[str]:
    v = set(KEYS) | set(task.STEPS) | set(checks.ISSUE_CODES) | set(task.FIELDS) | {task.NAME, NOTE}
    v |= {"no usable answer", "runs disagree", "self-check failed", "combine"}
    for fk, vals in task.FEATURE_VOCAB.items():
        v |= {fk} | set(vals)
    return v


def assert_safe(fb: dict, task) -> None:
    """Refuse to release anything but counts and words from the fixed vocabulary."""
    allowed = _vocab(task)

    def walk(x, path="feedback"):
        if isinstance(x, dict):
            for k, val in x.items():
                if k not in allowed:
                    raise ValueError(f"feedback key {k!r} at {path} is not in the allowed vocabulary")
                walk(val, f"{path}.{k}")
        elif isinstance(x, list):
            for i, val in enumerate(x):
                walk(val, f"{path}[{i}]")
        elif isinstance(x, str):
            if x not in allowed:
                raise ValueError(f"feedback text {x[:40]!r} at {path} is not in the allowed vocabulary")
        elif isinstance(x, bool) or x is None:
            pass
        elif isinstance(x, int):
            if x < 0:
                raise ValueError(f"negative count at {path}")
        else:
            raise ValueError(f"only whole-number counts may leave this machine ({path} is {type(x).__name__})")
    walk(fb)


if __name__ == "__main__":
    import failure_report
    d = Path(sys.argv[1])
    task, cases, runs_by_arm, final_by_arm, _ = failure_report.load_run(d)
    fb = build(task, cases, runs_by_arm["orchestrated"], final_by_arm["orchestrated"])
    (d / "feedback.json").write_text(json.dumps(fb, indent=2), encoding="utf-8")
    print(json.dumps(fb, indent=2))
