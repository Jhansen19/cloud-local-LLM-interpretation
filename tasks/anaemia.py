"""Task definition: WHO 2024 anaemia classification from blood-count reports."""
from __future__ import annotations

import re

import anaemia_rules as R
from checks import find_evidence, parse_iso

NAME = "anaemia"
TITLE = "WHO anaemia classification"
GUIDELINE_FILE = "guideline/who_anaemia_summary.md"
DATA_DIR = "data/anaemia"
DEFAULT_PROMPTS = "prompts/anaemia_steps_v0.json"

FIELDS = {"group": R.GROUP_ORDER, "severity": R.SEVERITY_ORDER}
FULL_FIELDS = ["group", "severity"]
FIELD_LABEL = {"group": "WHO population group", "severity": "Anaemia severity"}

BINARY = [
    {"name": "Anaemia (any severity)", "field": "severity", "positive": ["mild", "moderate", "severe"]},
    {"name": "Moderate or severe anaemia", "field": "severity", "positive": ["moderate", "severe"]},
    {"name": "Severe anaemia", "field": "severity", "positive": ["severe"]},
]

_EV = {"evidence": {"type": "string", "maxLength": 300}}
STEP_SCHEMAS = {
    "patient": {
        "type": "object",
        "properties": {
            "age_value": {"type": "integer"},
            "age_unit": {"type": "string", "enum": ["months", "years"]},
            "sex": {"type": "string", "enum": ["female", "male"]},
            "pregnant": {"type": "boolean"},
            "gestational_weeks": {"type": ["integer", "null"]},
            **_EV,
            "pregnancy_evidence": {"type": ["string", "null"], "maxLength": 200},
        },
        "required": ["age_value", "age_unit", "sex", "pregnant", "gestational_weeks", "evidence",
                     "pregnancy_evidence"],
    },
    "haemoglobin": {
        "type": "object",
        "properties": {"results": {"type": "array", "items": {
            "type": "object",
            "properties": {"date": {"type": "string"}, "value": {"type": "number"},
                           "unit": {"type": "string", "enum": ["g/L", "g/dL", "mmol/L"]}, **_EV},
            "required": ["date", "value", "unit", "evidence"]}}},
        "required": ["results"],
    },
}
STEPS = list(STEP_SCHEMAS)
LIST_STEPS = {"haemoglobin"}
EVIDENCE_NUMBERS = {"patient": {"age_value": "evidence", "gestational_weeks": "pregnancy_evidence"},
                    "haemoglobin": ["value"]}

STEP_PURPOSE = {
    "patient": "Read age (value and unit as written), sex, whether pregnant, and completed weeks of gestation.",
    "haemoglobin": "List every haemoglobin result with sample date (YYYY-MM-DD), value and unit (g/L, g/dL or "
                   "mmol/L). Excludes MCHC, MCH, HbA1c and haematocrit.",
}

FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 1500},
        "group": {"type": "string", "enum": R.GROUP_ORDER},
        "severity": {"type": "string", "enum": R.SEVERITY_ORDER},
    },
    "required": ["reasoning", "group", "severity"],
}

TASK_PROMPT = """Classify this person's anaemia status from the report below, using the WHO haemoglobin cut-offs.

Give:
- group: the WHO population group (child 6-23 months, child 24-59 months, child 5-11 years, child 12-14 years, non-pregnant woman 15+ years, man 15+ years, pregnant first/second/third trimester)
- severity: "no anaemia", "mild", "moderate" or "severe", from the most recent haemoglobin result

Think it through briefly in "reasoning" (a few sentences), then give the answers.

REPORT:
"""


def combine(step_out: dict) -> dict:
    pt = step_out["patient"]
    hbs = [{"date": R.parse_date(r["date"]), "value": float(r["value"]), "unit": r["unit"]}
           for r in step_out["haemoglobin"]["results"]]
    return R.classify(pt, hbs)


def extra_checks(step: str, out: dict) -> list[str]:
    if step == "patient" and out.get("pregnant") and out.get("gestational_weeks") is None:
        return ["missing_value"]
    return []


def diagnose(step: str, got: dict, truth: dict) -> list[str]:
    if not isinstance(got, dict) or "_unparsed" in got:
        return ["no usable answer"]
    try:
        if step == "patient":
            t = truth["patient"]
            errs = []
            if got.get("age_value") != t["age_value"] or got.get("age_unit") != t["age_unit"]:
                errs.append("wrong age or age unit")
            if got.get("sex") != t["sex"]:
                errs.append("wrong sex")
            if bool(got.get("pregnant")) != t["pregnant"]:
                errs.append("missed pregnancy" if t["pregnant"] else "called a non-pregnant person pregnant")
            elif t["pregnant"] and got.get("gestational_weeks") != t["gestational_weeks"]:
                errs.append("wrong weeks of gestation")
            return errs
        if step == "haemoglobin":
            rows = got.get("results") or []
            if not rows:
                return ["returned nothing"]
            want = {r["date"]: r for r in truth["haemoglobin"]}
            errs, got_by = [], {}
            for r in rows:
                d = parse_iso(r.get("date"))
                if d is None:
                    errs.append("date not in YYYY-MM-DD form")
                    continue
                got_by.setdefault(d.isoformat(), []).append(r)
            for d, w in want.items():
                if d not in got_by:
                    errs.append("missed a result (or wrong date)")
                    continue
                r = got_by[d][0]
                if r.get("unit") != w["unit"]:
                    errs.append("wrong unit")
                elif abs(float(r.get("value") or 0) - w["value"]) > 1e-6:
                    errs.append("wrong value")
            if any(d not in want for d in got_by) or any(len(v) > 1 for v in got_by.values()):
                errs.append("listed an extra result (e.g. MCHC or HbA1c)")
            return sorted(set(errs))
    except Exception as e:
        return [f"unusable answer ({type(e).__name__})"]
    return []


def step_correct(step: str, got: dict, truth: dict) -> bool:
    return not diagnose(step, got, truth)


def expected_step(step: str, case: dict):
    st = case["steps_truth"]
    return st["patient"] if step == "patient" else {"results": st["haemoglobin"]}


# every value format_features can return (feedback.py refuses anything else)
FEATURE_VOCAB = {
    "layout": {"table or list", "prose"},
    "haemoglobin unit": {"mmol/L", "g/dL", "g/L"},
    "pregnancy mentioned": {"yes", "no"},
    "age in months": {"yes", "no"},
    "date style": {"day.month.year", "ISO", "written month"},
    "older results listed": {"yes", "no"},
}


def format_features(report: str) -> dict:
    r = report
    if re.search(r"\d{2}\.\d{2}\.\d{4}", r):
        ds = "day.month.year"
    elif re.search(r"\d{4}-\d{2}-\d{2}", r):
        ds = "ISO"
    else:
        ds = "written month"
    hb_line = " ".join(l for l in r.splitlines() if re.search(r"h(a)?emoglobin|\bhb\b", l, re.I)
                       and not re.search(r"hba1c", l, re.I))
    unit = "mmol/L" if "mmol/l" in hb_line.lower() else "g/dL" if "g/dl" in hb_line.lower() else "g/L"
    return {
        "layout": "table or list" if sum(1 for l in r.splitlines() if l.strip()) > 8 else "prose",
        "haemoglobin unit": unit,
        "pregnancy mentioned": "yes" if re.search(r"pregnan|gestation", r, re.I) else "no",
        "age in months": "yes" if re.search(r"\d+\s*months", r) else "no",
        "date style": ds,
        "older results listed": "yes" if len(re.findall(r"h(a)?emoglobin|\bhb\b", r, re.I)) > 1 else "no",
    }


def mock_step(case: dict, step: str) -> dict:
    st, rep = case["steps_truth"], case["report"]
    if step == "patient":
        p = st["patient"]
        preg = (find_evidence(rep, [f"{p['gestational_weeks']}"]) if p["pregnant"] else None)
        return dict(p, evidence=find_evidence(rep, [f"{p['age_value']} {p['age_unit']}"]) or
                    find_evidence(rep, [str(p["age_value"])]), pregnancy_evidence=preg)
    return {"results": [dict(r, evidence=find_evidence(rep, [str(r["value"]), r["unit"]]) or
                             find_evidence(rep, [str(r["value"])]))
                        for r in st["haemoglobin"]]}
