"""Self-checks on the local model's step answers. They need no answer key, so
they also work on real (private) reports.

Every item the local model reads must carry "evidence": the exact words it
copied from the report. Code then checks that
  1. the evidence really is in the report (catches made-up quotes), and
  2. every number the model returned appears in its own evidence (catches
     made-up or mistyped values).
A step whose answer fails a check is asked again (with a different seed and a
short note saying what was wrong). Problems that remain are recorded as issue
codes from the fixed list below. Only these codes, never report text, leave
this machine in the feedback loop (feedback.py).
"""
from __future__ import annotations

import re
from datetime import date

# The full vocabulary of issue codes. feedback.py refuses anything else.
ISSUE_CODES = {
    "unparsed_json": "the answer was not valid JSON",
    "empty_output": "the step returned no items",
    "evidence_missing": "an item had no evidence text",
    "evidence_not_in_report": "the evidence text is not in the report (made-up quote)",
    "number_not_in_evidence": "a returned number does not appear in its own evidence",
    "date_unparseable": "a date was not in YYYY-MM-DD form",
    "missing_value": "a value the step needs was left empty",
    "unknown_unit": "a unit the rules code does not know",
    "combine_error": "the rules code could not combine the step answers",
}

EVIDENCE_NOTE = ('\n\nFor every item, also fill "evidence" with the exact words copied from the report '
                 '(the line or phrase that shows the value). Copy them character for character; do not rephrase.')

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def norm(s: str) -> str:
    s = (s or "").replace("µ", "u").replace("μ", "u").replace(" ", " ").lower()
    return re.sub(r"\s+", " ", s).strip()


def fragments(evidence: str) -> list[str]:
    """Evidence may join several report lines; check each part on its own."""
    parts = re.split(r"\n|\s\|\s|\.\.\.|…|;\s", evidence or "")
    return [p.strip(" ,.") for p in parts if len(p.strip(" ,.")) >= 3]


def evidence_in_report(evidence: str, report: str) -> bool:
    rep = norm(report)
    frags = fragments(evidence)
    return bool(frags) and all(norm(f) in rep for f in frags)


def numbers_in(text: str) -> list[float]:
    return [float(x.replace(",", ".")) for x in _NUM.findall(text or "")]


def number_in_evidence(value, evidence: str) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return any(abs(v - n) < 1e-9 for n in numbers_in(evidence))


def parse_iso(s) -> date | None:
    try:
        y, m, d = (int(x) for x in str(s).strip()[:10].split("-"))
        return date(y, m, d)
    except Exception:
        return None


def items_of(task, step: str, out: dict) -> list[dict]:
    return out.get("results") or [] if step in task.LIST_STEPS else [out]


def verify(task, step: str, out: dict, report: str) -> list[str]:
    """Issue codes for one step answer (empty list = passed every check)."""
    if not isinstance(out, dict) or "_unparsed" in out:
        return ["unparsed_json"]
    issues = []
    items = items_of(task, step, out)
    if step in task.LIST_STEPS and not items:
        issues.append("empty_output")
    spec = task.EVIDENCE_NUMBERS.get(step, [])
    ev_of = spec if isinstance(spec, dict) else {f: "evidence" for f in spec}  # number field -> its evidence field
    for it in items:
        for ev_field in dict.fromkeys(["evidence", *ev_of.values()]):
            needed = [f for f, e in ev_of.items() if e == ev_field and it.get(f) is not None]
            if ev_field != "evidence" and not needed:
                continue  # optional evidence (e.g. pregnancy) only when its value is given
            ev = it.get(ev_field)
            if not ev or not str(ev).strip():
                issues.append("evidence_missing")
            elif not evidence_in_report(ev, report):
                issues.append("evidence_not_in_report")
            elif any(not number_in_evidence(it[f], ev) for f in needed):
                issues.append("number_not_in_evidence")
        if "date" in it and parse_iso(it.get("date")) is None:
            issues.append("date_unparseable")
    issues += task.extra_checks(step, out)
    return sorted(set(issues))


def clean(task, step: str, out: dict) -> dict:
    """Drop list items that carry no value and only repeat another item's evidence
    (small models sometimes add such a phantom row). Nothing with a value is dropped."""
    if step not in task.LIST_STEPS or not isinstance(out, dict) or not isinstance(out.get("results"), list):
        return out
    nums = task.EVIDENCE_NUMBERS.get(step, [])
    rows = out["results"]
    has_val = [any(r.get(n) is not None for n in nums) for r in rows]
    valued_ev = {norm(r.get("evidence")) for r, v in zip(rows, has_val) if v}
    kept = [r for r, v in zip(rows, has_val) if v or norm(r.get("evidence")) not in valued_ev]
    if len(kept) == len(rows):
        return out
    return dict(out, results=kept, _dropped_phantom_rows=len(rows) - len(kept))


def retry_note(issues: list[str]) -> str:
    msgs = "; ".join(ISSUE_CODES[i] for i in issues)
    return (f"\n\nNOTE: a previous answer to this had a problem ({msgs}). Read the report again and answer "
            "carefully. Each evidence text must be ONE continuous piece copied exactly from the report (do not "
            "join separate parts), and it must contain the number it supports (the age number in the age "
            "evidence, the result value in a result's evidence).")


def find_evidence(report: str, needles: list[str]) -> str:
    """For the mock backend: the shortest report line or clause holding all needles."""
    cands = []
    for line in report.splitlines():
        for part in re.split(r"(?<=[;.])\s+|,\s(?=and\s)", line):
            if all(norm(n) in norm(part) for n in needles):
                cands.append(part.strip())
    return min(cands, key=len) if cands else ""


def find_evidence_multi(report: str, needles: list[str]) -> str:
    """Like find_evidence, but allows the needles to sit on different lines."""
    one = find_evidence(report, needles)
    if one:
        return one
    return "\n".join(find_evidence(report, [n]) for n in needles)
