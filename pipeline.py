"""The local side: talk to the local model and run the three arms.

Arms
  local_only       local model, report + task, no guideline
  local_guideline  local model, report + task + the full guideline summary
  orchestrated     local model runs the cloud-written step prompts (extraction
                   only); kdigo_rules.py combines the step outputs

Nothing in this file talks to the cloud. The report text only ever goes to
the local model (Ollama on this machine).
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import requests

import kdigo_rules as K

HERE = Path(__file__).parent
GUIDELINE = (HERE / "guideline" / "kdigo_ckd_summary.md").read_text(encoding="utf-8")

# ---------------------------------------------------------------- local model


class Ollama:
    def __init__(self, model: str = "medgemma:4b", host: str = "http://localhost:11434",
                 temperature: float = 0.2, num_ctx: int = 8192):
        self.model, self.host, self.temperature, self.num_ctx = model, host.rstrip("/"), temperature, num_ctx

    def chat(self, system: str, user: str, schema: dict, seed: int = 0, **_) -> dict:
        r = requests.post(f"{self.host}/api/chat", timeout=600, json={
            "model": self.model,
            "stream": False,
            "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "seed": seed,
                        "num_predict": 2048},
        })
        r.raise_for_status()
        content = r.json()["message"]["content"]
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"_unparsed": content}


class MockOracle:
    """For testing the plumbing without a GPU: answers steps from the answer
    key and answers whole-task prompts at random."""

    def chat(self, system, user, schema, seed=0, case=None, step=None) -> dict:
        rng = random.Random(f"{seed}-{case['id'] if case else ''}-{step}")
        st = case["steps_truth"] if case else None
        if step == "patient":
            return dict(st["patient"])
        if step == "creatinine":
            return {"results": st["creatinine"]}
        if step == "albuminuria":
            return {"results": [{"date": a["date"], "type": "ACR", "acr": a["acr"], "acr_unit": a["unit"],
                                 "urine_albumin_mg_per_L": None, "urine_creatinine": None,
                                 "urine_creatinine_unit": None} for a in st["albuminuria"]]}
        return {"reasoning": "mock", "g_category": rng.choice(K.G_ORDER), "a_category": rng.choice(K.A_ORDER),
                "ckd_status": rng.choice(K.STATUS_ORDER), "risk": rng.choice(K.RISK_ORDER)}


def make_backend(name: str, model: str, host: str):
    if name == "mock":
        return MockOracle()
    return Ollama(model=model, host=host)


# ---------------------------------------------------------------- schemas

FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        # capped: without a limit the small model can repeat itself until it runs out of room
        "reasoning": {"type": "string", "maxLength": 1500},
        "g_category": {"type": "string", "enum": K.G_ORDER},
        "a_category": {"type": "string", "enum": K.A_ORDER},
        "ckd_status": {"type": "string", "enum": K.STATUS_ORDER},
        "risk": {"type": "string", "enum": K.RISK_ORDER},
    },
    "required": ["reasoning", "g_category", "a_category", "ckd_status", "risk"],
}

STEP_SCHEMAS = {
    "patient": {
        "type": "object",
        "properties": {"age": {"type": "integer"}, "sex": {"type": "string", "enum": ["female", "male"]}},
        "required": ["age", "sex"],
    },
    "creatinine": {
        "type": "object",
        "properties": {"results": {"type": "array", "items": {
            "type": "object",
            "properties": {"date": {"type": "string"}, "value": {"type": "number"},
                           "unit": {"type": "string", "enum": ["umol/L", "mg/dL"]}},
            "required": ["date", "value", "unit"]}}},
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
            },
            "required": ["date", "type", "acr", "acr_unit", "urine_albumin_mg_per_L",
                         "urine_creatinine", "urine_creatinine_unit"]}}},
        "required": ["results"],
    },
}
STEPS = list(STEP_SCHEMAS)

TASK = """Classify this person's kidney status from the lab report below.

Give:
- g_category: KDIGO GFR category (G1, G2, G3a, G3b, G4, G5) from the most recent result
- a_category: KDIGO albuminuria category (A1, A2, A3) from the most recent result
- ckd_status: "CKD" (confirmed, abnormal for more than 3 months), "possible CKD (repeat test)" (abnormal, but not yet shown to last more than 3 months) or "no CKD"
- risk: KDIGO prognosis risk: low, moderate, high or very high

Think it through briefly in "reasoning" (a few sentences), then give the answers.

LAB REPORT:
"""

SYSTEM = "You are a careful clinical assistant. Answer only in the JSON format requested."

# ---------------------------------------------------------------- arms


def run_whole_task(llm, case, with_guideline: bool, seed: int) -> dict:
    user = (f"GUIDELINE:\n{GUIDELINE}\n\n" if with_guideline else "") + TASK + case["report"]
    out = llm.chat(SYSTEM, user, FINAL_SCHEMA, seed=seed, case=case, step="whole")
    return {k: out.get(k) for k in ("g_category", "a_category", "ckd_status", "risk")} | {"raw": out}


def run_step(llm, prompts: dict, step: str, case: dict, seed: int) -> dict:
    p = prompts[step]
    user = p["instructions"].strip() + "\n\nREPORT:\n" + case["report"]
    return llm.chat(p.get("system", SYSTEM), user, STEP_SCHEMAS[step], seed=seed, case=case, step=step)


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
    """The cloud-written combining rules: plain code, no model involved."""
    pt = step_out["patient"]
    creat = [{"date": K.parse_date(r["date"]), "value": float(r["value"]), "unit": r["unit"]}
             for r in step_out["creatinine"]["results"]]
    alb = albuminuria_rows(step_out["albuminuria"]["results"])
    return K.classify(int(pt["age"]), pt["sex"], creat, alb)


def run_orchestrated(llm, prompts, case, seed: int) -> dict:
    step_out = {s: run_step(llm, prompts, s, case, seed) for s in STEPS}
    try:
        res = combine(step_out)
    except Exception as e:  # the local model returned something unusable
        res = {"error": f"{type(e).__name__}: {e}"}
    return {k: res.get(k) for k in ("g_category", "a_category", "ckd_status", "risk")} | {"raw": step_out, "combined": res}


ARMS = ["local_only", "local_guideline", "orchestrated"]


def run_arm(arm, llm, case, seed, prompts=None) -> dict:
    if arm == "local_only":
        return run_whole_task(llm, case, False, seed)
    if arm == "local_guideline":
        return run_whole_task(llm, case, True, seed)
    return run_orchestrated(llm, prompts, case, seed)


# ---------------------------------------------------------------- voting

FIELDS = {"g_category": K.G_ORDER, "a_category": K.A_ORDER, "ckd_status": K.STATUS_ORDER, "risk": K.RISK_ORDER}


def majority(runs: list[dict]) -> dict:
    """Majority vote per field; ties go to the more severe answer (as in the paper)."""
    out = {}
    for f, order in FIELDS.items():
        votes = Counter(r.get(f) for r in runs if r.get(f) in order)
        if not votes:
            out[f] = None
            continue
        top = max(votes.values())
        out[f] = max((v for v, n in votes.items() if n == top), key=order.index)
    return out


def load_cases(split: str) -> list[dict]:
    with open(HERE / "data" / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_prompts(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
