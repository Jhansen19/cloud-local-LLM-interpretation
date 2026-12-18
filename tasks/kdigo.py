"""Task definition: KDIGO 2024 CKD staging from lab reports.

A task tells the generic pipeline what the local model reads (steps and their
JSON schemas), how plain code combines the readings (combine), what the answer
fields are, and how to check and diagnose step answers.
"""
from __future__ import annotations

import re

import kdigo_rules as K
from checks import find_evidence, find_evidence_multi, parse_iso

NAME = "kdigo"
TITLE = "KDIGO kidney staging"
GUIDELINE_FILE = "guideline/kdigo_ckd_summary.md"
DATA_DIR = "data"                      # data/dev.jsonl, data/test.jsonl
DEFAULT_PROMPTS = "prompts/steps_v0.json"

# answer fields, each with its classes ordered from least to most severe
FIELDS = {"g_category": K.G_ORDER, "a_category": K.A_ORDER, "ckd_status": K.STATUS_ORDER, "risk": K.RISK_ORDER}
FULL_FIELDS = ["g_category", "a_category", "ckd_status"]   # "full staging" = all of these right
FIELD_LABEL = {"g_category": "GFR category (G)", "a_category": "Albuminuria category (A)",
               "ckd_status": "CKD status (3-month rule)", "risk": "Risk (heat map)"}

# clinically meaningful yes/no questions, for sensitivity and specificity
BINARY = [
    {"name": "CKD confirmed", "field": "ckd_status", "positive": ["CKD"]},
    {"name": "Kidney abnormality (CKD or possible CKD)", "field": "ckd_status",
     "positive": ["CKD", "possible CKD (repeat test)"]},
    {"name": "eGFR below 60 (G3a or worse)", "field": "g_category", "positive": ["G3a", "G3b", "G4", "G5"]},
    {"name": "Albuminuria (A2 or A3)", "field": "a_category", "positive": ["A2", "A3"]},
]

_EV = {"evidence": {"type": "string", "maxLength": 300}}
STEP_SCHEMAS = {
    "patient": {
        "type": "object",
        "properties": {"age": {"type": "integer"}, "sex": {"type": "string", "enum": ["female", "male"]}, **_EV},
        "required": ["age", "sex", "evidence"],
    },
    "creatinine": {
        "type": "object",
        "properties": {"results": {"type": "array", "items": {
            "type": "object",
            "properties": {"date": {"type": "string"}, "value": {"type": "number"},
                           "unit": {"type": "string", "enum": ["umol/L", "mg/dL"]}, **_EV},
            "required": ["date", "value", "unit", "evidence"]}}},
        "required": ["results"],
    },
    "albuminuria": {
        "type": "object",
        "properties": {"results": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "date": {"type": "string"},
                "type": {"type": "string", "enum": ["ACR", "separate"]},
                "acr": {"type": ["number", "null"]},
                "acr_unit": {"type": ["string", "null"]},
                "urine_albumin_mg_per_L": {"type": ["number", "null"]},
                "urine_creatinine": {"type": ["number", "null"]},
                "urine_creatinine_unit": {"type": ["string", "null"]},
                **_EV,
            },
            "required": ["date", "type", "acr", "acr_unit", "urine_albumin_mg_per_L",
                         "urine_creatinine", "urine_creatinine_unit", "evidence"]}}},
        "required": ["results"],
    },
}
STEPS = list(STEP_SCHEMAS)
LIST_STEPS = {"creatinine", "albuminuria"}
EVIDENCE_NUMBERS = {"patient": ["age"], "creatinine": ["value"],
                    "albuminuria": ["acr", "urine_albumin_mg_per_L", "urine_creatinine"]}

STEP_PURPOSE = {
    "patient": "Read the person's age (years, as written) and sex from the report.",
    "creatinine": "List every serum creatinine result with its sample date (YYYY-MM-DD), value and unit. "
                  "Excludes urine creatinine and eGFR.",
    "albuminuria": "List every urine albumin result per sample date: either a ready ACR with its unit, or separate "
                   "urine albumin (mg/L) and urine creatinine values. Excludes serum albumin and dipstick.",
}

FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 1500},
        "g_category": {"type": "string", "enum": K.G_ORDER},
        "a_category": {"type": "string", "enum": K.A_ORDER},
        "ckd_status": {"type": "string", "enum": K.STATUS_ORDER},
        "risk": {"type": "string", "enum": K.RISK_ORDER},
    },
    "required": ["reasoning", "g_category", "a_category", "ckd_status", "risk"],
}

TASK_PROMPT = """Classify this person's kidney status from the lab report below.

Give:
- g_category: KDIGO GFR category (G1, G2, G3a, G3b, G4, G5) from the most recent result
- a_category: KDIGO albuminuria category (A1, A2, A3) from the most recent result
- ckd_status: "CKD" (confirmed, abnormal for more than 3 months), "possible CKD (repeat test)" (abnormal, but not yet shown to last more than 3 months) or "no CKD"
- risk: KDIGO prognosis risk: low, moderate, high or very high

Think it through briefly in "reasoning" (a few sentences), then give the answers.

LAB REPORT:
"""


# ---------------------------------------------------------------- combining (plain code)

def albuminuria_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        if r.get("type") == "separate" or r.get("acr") is None:
            acr, unit = K.acr_from_parts(float(r["urine_albumin_mg_per_L"]), float(r["urine_creatinine"]),
                                         r["urine_creatinine_unit"])
        else:
            acr = float(r["acr"])
            unit = "mg/mmol" if "mmol" in (r.get("acr_unit") or "") else "mg/g"
        rows.append({"date": K.parse_date(r["date"]), "acr": acr, "unit": unit})
    return rows


def combine(step_out: dict) -> dict:
    pt = step_out["patient"]
    creat = [{"date": K.parse_date(r["date"]), "value": float(r["value"]), "unit": r["unit"]}
             for r in step_out["creatinine"]["results"]]
    alb = albuminuria_rows(step_out["albuminuria"]["results"])
    return K.classify(int(pt["age"]), pt["sex"], creat, alb)


def extra_checks(step: str, out: dict) -> list[str]:
    issues = []
    if step == "albuminuria":
        for r in out.get("results") or []:
            if r.get("type") == "separate" or r.get("acr") is None:
                if r.get("urine_albumin_mg_per_L") is None or r.get("urine_creatinine") is None:
                    issues.append("missing_value")
                elif not str(r.get("urine_creatinine_unit") or "").lower().startswith(("mmol", "mg")):
                    issues.append("unknown_unit")
            elif not any(u in str(r.get("acr_unit") or "") for u in ("mg/mmol", "mg/g")):
                issues.append("unknown_unit")
    return issues


# ---------------------------------------------------------------- answer-key checks (practice / test data only)

def _creat_set(rows):
    out = set()
    for r in rows:
        d = parse_iso(r.get("date"))
        try:
            out.add((d.isoformat() if d else "bad", round(float(r["value"]), 2), r.get("unit")))
        except Exception:
            out.add(("bad", None, None))
    return out


def step_correct(step: str, got: dict, truth: dict) -> bool:
    return not diagnose(step, got, truth)


def diagnose(step: str, got: dict, truth: dict) -> list[str]:
    """What is wrong with one step answer, compared with the answer key. Error codes
    are written for a human reader of the failure report."""
    if not isinstance(got, dict) or "_unparsed" in got:
        return ["no usable answer"]
    try:
        if step == "patient":
            errs = []
            if got.get("age") != truth["patient"]["age"]:
                errs.append("wrong age")
            if got.get("sex") != truth["patient"]["sex"]:
                errs.append("wrong sex")
            return errs
        if step == "creatinine":
            want = {r["date"]: r for r in truth["creatinine"]}
            got_rows = got.get("results") or []
            if not got_rows:
                return ["returned nothing"]
            errs = []
            got_by = {}
            for r in got_rows:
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
            extra = sum(len(v) for d, v in got_by.items() if d not in want) + \
                sum(len(v) - 1 for d, v in got_by.items() if d in want)
            if extra:
                errs.append("listed an extra result (e.g. urine creatinine or eGFR)")
            return sorted(set(errs))
        if step == "albuminuria":
            raw = got.get("results") or []
            if not raw:
                return ["returned nothing"]
            errs = []
            if any((r.get("type") == "separate" or r.get("acr") is None) and
                   (r.get("urine_albumin_mg_per_L") is None or r.get("urine_creatinine") is None) for r in raw):
                return ["left albumin or creatinine empty"]
            try:
                rows = albuminuria_rows(raw)
            except Exception:
                return ["date or unit unreadable"]
            want = {w["date"]: w for w in truth["albuminuria"]}
            got_by = {}
            for r in rows:
                got_by.setdefault(r["date"].isoformat(), []).append(r)
            for d, w in want.items():
                if d not in got_by:
                    errs.append("missed a result (or wrong date)")
                    continue
                r = got_by[d][0]
                if r["unit"] != w["unit"]:
                    errs.append("wrong ratio unit")
                elif abs(r["acr"] - w["acr"]) > 0.02 * max(w["acr"], 0.1):
                    errs.append("wrong value")
            if any(d not in want for d in got_by) or any(len(v) > 1 for v in got_by.values()):
                errs.append("listed an extra result (e.g. serum albumin)")
            return sorted(set(errs))
    except Exception as e:
        return [f"unusable answer ({type(e).__name__})"]
    return []


def expected_step(step: str, case: dict):
    st = case["steps_truth"]
    if step == "albuminuria":
        return {"results_as_ACR": st["albuminuria"],
                "note": "expected ACR after conversion; the local model may give separate albumin/creatinine instead"}
    return st[step] if step == "patient" else {"results": st[step]}


# ---------------------------------------------------------------- report-format features (computed locally, fixed vocabulary)

# every value format_features can return (feedback.py refuses anything else)
FEATURE_VOCAB = {
    "layout": {"table or list", "prose"},
    "creatinine unit": {"umol/L", "mg/dL"},
    "urine ratio given as": {"separate albumin and creatinine", "mg/g", "mg/mmol"},
    "date style": {"day.month.year", "ISO", "written month"},
    "older results listed": {"yes", "no"},
}


def format_features(report: str) -> dict:
    r = report.replace("µ", "u")
    if re.search(r"\d{2}\.\d{2}\.\d{4}", r):
        ds = "day.month.year"
    elif re.search(r"\d{4}-\d{2}-\d{2}", r):
        ds = "ISO"
    else:
        ds = "written month"
    return {
        "layout": "table or list" if sum(1 for l in r.splitlines() if l.strip()) > 8 else "prose",
        "creatinine unit": "umol/L" if "umol/l" in r.lower() else "mg/dL",
        "urine ratio given as": ("separate albumin and creatinine" if re.search(r"urine creatinine", r, re.I)
                                 else "mg/g" if "mg/g" in r else "mg/mmol"),
        "date style": ds,
        "older results listed": "yes" if len(re.findall(r"creatinine", r, re.I)) > 1 else "no",
    }


# ---------------------------------------------------------------- mock answers (test the plumbing without a GPU)

def mock_step(case: dict, step: str) -> dict:
    st, rep = case["steps_truth"], case["report"]
    if step == "patient":
        return dict(st["patient"], evidence=find_evidence(rep, [str(st["patient"]["age"])]))
    if step == "creatinine":
        return {"results": [dict(r, evidence=find_evidence(rep, [str(r["value"])])) for r in st["creatinine"]]}
    rows = []
    for a in st["albuminuria"]:
        # find whether the report gives a ratio or two parts for this date
        m = re.search(r"urine albumin\D{0,40}?([\d.]+)\s*mg/L.{0,80}?urine creatinine\D{0,40}?([\d.]+)\s*(mmol/L|mg/dL)",
                      rep, re.I | re.S)
        if m and "ACR" not in rep and "ratio" not in rep:
            # parts: take the pair whose ratio matches this date's ACR
            for alb, ucr, unit in re.findall(r"urine albumin\D{0,40}?([\d.]+)\s*mg/L.{0,80}?urine creatinine\D{0,40}?([\d.]+)\s*(mmol/L|mg/dL)",
                                             rep, re.I | re.S):
                acr, _ = K.acr_from_parts(float(alb), float(ucr), unit)
                if abs(acr - a["acr"]) <= 0.02 * max(a["acr"], 0.1):
                    rows.append({"date": a["date"], "type": "separate", "acr": None, "acr_unit": None,
                                 "urine_albumin_mg_per_L": float(alb), "urine_creatinine": float(ucr),
                                 "urine_creatinine_unit": unit,
                                 "evidence": find_evidence_multi(rep, [alb, ucr])})
                    break
            continue
        val = a["acr"] if a["unit"] == "mg/mmol" else round(a["acr"])
        rows.append({"date": a["date"], "type": "ACR", "acr": val, "acr_unit": a["unit"],
                     "urine_albumin_mg_per_L": None, "urine_creatinine": None, "urine_creatinine_unit": None,
                     "evidence": find_evidence(rep, [str(val)])})
    return {"results": rows}
