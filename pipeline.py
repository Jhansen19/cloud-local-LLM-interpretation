"""The local side: talk to the local model and run the arms, for any guideline task.

Arms
  local_only         local model, report + task, no guideline
  local_guideline    local model, report + task + the full guideline summary
  orchestrated       local model runs the cloud-written step prompts (reading only), with
                     the safety layer: every value comes with evidence copied from the report,
                     code checks the evidence, and a failed step is asked again;
                     plain rules code combines the step outputs
  orchestrated_plain the same steps without evidence, checks or retries (the original method,
                     kept to measure what the safety layer adds)

Nothing in this file talks to the cloud. Report text only goes to the local model.
"""
from __future__ import annotations

import copy
import json
import random
from collections import Counter
from pathlib import Path

import requests

import checks
import tasks

HERE = Path(__file__).parent
SYSTEM = "You are a careful clinical assistant. Answer only in the JSON format requested."
ARMS = ["local_only", "local_guideline", "orchestrated", "orchestrated_plain"]
DEFAULT_ARMS = ["local_only", "local_guideline", "orchestrated"]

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
    """For testing the plumbing without a GPU: answers steps from the answer key
    (with evidence found in the report) and answers whole-task prompts at random."""

    def __init__(self, task):
        self.task = task

    def chat(self, system, user, schema, seed=0, case=None, step=None) -> dict:
        if step in self.task.STEPS:
            return self.task.mock_step(case, step)
        rng = random.Random(f"{seed}-{case['id'] if case else ''}-{step}")
        return {"reasoning": "mock"} | {f: rng.choice(order) for f, order in self.task.FIELDS.items()}


def make_backend(name: str, model: str, host: str, task=None):
    if name == "mock":
        return MockOracle(task or tasks.load("kdigo"))
    return Ollama(model=model, host=host)


# ---------------------------------------------------------------- arms

def run_whole_task(llm, task, case, with_guideline: bool, seed: int) -> dict:
    user = (f"GUIDELINE:\n{task.GUIDELINE}\n\n" if with_guideline else "") + task.TASK_PROMPT + case["report"]
    out = llm.chat(SYSTEM, user, task.FINAL_SCHEMA, seed=seed, case=case, step="whole")
    return {k: out.get(k) for k in task.FIELDS} | {"raw": out}


def _plain_schema(schema: dict) -> dict:
    """The step schema without the evidence field (for the orchestrated_plain arm)."""
    s = copy.deepcopy(schema)

    def strip(node):
        if isinstance(node, dict):
            node.get("properties", {}).pop("evidence", None)
            if "required" in node:
                node["required"] = [r for r in node["required"] if r != "evidence"]
            for v in node.values():
                strip(v)
    strip(s)
    return s


def run_step(llm, task, prompts: dict, step: str, case: dict, seed: int, note: str = "",
             evidence: bool = True) -> dict:
    p = prompts[step]
    instr = p["instructions"].strip() + (checks.EVIDENCE_NOTE if evidence else "") + note
    user = instr + "\n\nREPORT:\n" + case["report"]
    schema = task.STEP_SCHEMAS[step] if evidence else _plain_schema(task.STEP_SCHEMAS[step])
    return llm.chat(p.get("system", SYSTEM), user, schema, seed=seed, case=case, step=step)


def run_step_checked(llm, task, prompts, step, case, seed, max_retries: int = 2):
    """Ask, check, and ask again (new seed + a note on what was wrong) while checks fail.
    Returns (answer, remaining issue codes, number of attempts, issues of the first attempt)."""
    out = checks.clean(task, step, run_step(llm, task, prompts, step, case, seed))
    issues = checks.verify(task, step, out, case["report"])
    first = issues
    attempts = 1
    while issues and attempts <= max_retries:
        out2 = checks.clean(task, step, run_step(llm, task, prompts, step, case, seed + 1000 * attempts,
                                                 note=checks.retry_note(issues)))
        issues2 = checks.verify(task, step, out2, case["report"])
        attempts += 1
        if len(issues2) <= len(issues):
            out, issues = out2, issues2
    return out, issues, attempts, first


def run_orchestrated(llm, task, prompts, case, seed: int, safety: bool = True, max_retries: int = 2) -> dict:
    step_out, issues, attempts, first = {}, {}, {}, {}
    for s in task.STEPS:
        if safety:
            step_out[s], issues[s], attempts[s], first[s] = run_step_checked(llm, task, prompts, s, case, seed,
                                                                             max_retries)
        else:
            step_out[s] = run_step(llm, task, prompts, s, case, seed, evidence=False)
            issues[s] = ["unparsed_json"] if "_unparsed" in step_out[s] else []
            attempts[s], first[s] = 1, issues[s]
    try:
        res = task.combine(step_out)
    except Exception as e:  # the local model returned something unusable
        res = {"error": f"{type(e).__name__}: {e}"}
        issues["combine"] = ["combine_error"]
    return ({k: res.get(k) for k in task.FIELDS}
            | {"raw": step_out, "combined": res, "issues": issues, "attempts": attempts, "first_issues": first})


def run_arm(arm, llm, task, case, seed, prompts=None) -> dict:
    if arm == "local_only":
        return run_whole_task(llm, task, case, False, seed)
    if arm == "local_guideline":
        return run_whole_task(llm, task, case, True, seed)
    if arm == "orchestrated_plain":
        return run_orchestrated(llm, task, prompts, case, seed, safety=False)
    return run_orchestrated(llm, task, prompts, case, seed, safety=True)


# ---------------------------------------------------------------- voting and the "needs a human" flag

def majority(task, runs: list[dict]) -> dict:
    """Majority vote per field; ties go to the more severe answer (as in the paper)."""
    out = {}
    for f, order in task.FIELDS.items():
        votes = Counter(r.get(f) for r in runs if r.get(f) in order)
        if not votes:
            out[f] = None
            continue
        top = max(votes.values())
        out[f] = max((v for v, n in votes.items() if n == top), key=order.index)
    return out


def decide(task, runs: list[dict], min_agreement: float = 0.8) -> dict:
    """Final answer for one case plus the safety flag.

    The case goes to a human ("review") when
      - the runs disagree: fewer than min_agreement of them give the same full answer,
      - there is no usable answer, or
      - a run that gave the majority answer still failed a self-check after retries.
    None of this uses the answer key, so it works on real data.
    """
    final = majority(task, runs)
    tuples = [tuple(r.get(f) for f in task.FULL_FIELDS) for r in runs]
    top_tuple, top_n = Counter(tuples).most_common(1)[0] if tuples else ((), 0)
    agreement = top_n / len(runs) if runs else 0.0
    reasons = []
    if any(final[f] is None for f in task.FULL_FIELDS):
        reasons.append("no usable answer")
    if agreement < min_agreement:
        reasons.append("runs disagree")
    failed = sorted({code for r, t in zip(runs, tuples) if t == top_tuple
                     for codes in (r.get("issues") or {}).values() for code in codes})
    if failed:
        reasons.append("self-check failed: " + ", ".join(failed))
    return {**final, "agreement": round(agreement, 2), "review": bool(reasons), "reasons": reasons}


# ---------------------------------------------------------------- data

def load_cases(split: str, task=None) -> list[dict]:
    task = task or tasks.load("kdigo")
    folder = getattr(task, "SPLIT_DIRS", {}).get(split, task.DATA_DIR)
    with open(HERE / folder / f"{split}.jsonl", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f]
    if folder != task.DATA_DIR:  # another task's reports: its per-step answers do not fit these steps
        for c in cases:
            c["steps_truth"] = {}
    return cases


def load_prompts(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
