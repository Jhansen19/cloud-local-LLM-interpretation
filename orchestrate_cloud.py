"""The cloud side: Claude writes and refines the step prompts.

Claude sees only the public guideline, the step definitions, and the made-up
PRACTICE cases (data/dev.jsonl). It never sees the test reports. The local
model answers the practice cases on this machine; only those synthetic
answers and the per-step mistakes are sent to Claude.

    python orchestrate_cloud.py                    # start from prompts/steps_v0.json
    python orchestrate_cloud.py --from-scratch     # let Claude write the first draft too

Needs Anthropic API access:  ant auth login   (or set ANTHROPIC_API_KEY)
Writes prompts/steps_refined.json and results/orchestration_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import anthropic

import kdigo_rules as K
import pipeline as P

HERE = Path(__file__).parent
CLOUD_MODEL = "claude-opus-5-5"

STEP_PURPOSE = {
    "patient": "Read the person's age (years, as written) and sex from the report.",
    "creatinine": "List every serum creatinine result with its sample date (YYYY-MM-DD), value and unit. "
                  "Excludes urine creatinine and eGFR.",
    "albuminuria": "List every urine albumin result per sample date: either a ready ACR with its unit, or separate "
                   "urine albumin (mg/L) and urine creatinine values. Excludes serum albumin and dipstick.",
}


# ------------------------------------------------------------- step scoring

def _norm_creat(rows):
    out = set()
    for r in rows:
        try:
            out.add((K.parse_date(r["date"]).isoformat(), round(float(r["value"]), 2), r["unit"]))
        except Exception:
            out.add(("bad", json.dumps(r, default=str)))
    return out


def step_correct(step: str, got: dict, truth: dict) -> bool:
    try:
        if step == "patient":
            return int(got["age"]) == truth["patient"]["age"] and got["sex"] == truth["patient"]["sex"]
        if step == "creatinine":
            return _norm_creat(got["results"]) == _norm_creat(truth["creatinine"])
        if step == "albuminuria":
            rows = P.albuminuria_rows(got["results"])
            want = truth["albuminuria"]
            if len(rows) != len(want):
                return False
            for r, w in zip(sorted(rows, key=lambda x: x["date"]), sorted(want, key=lambda x: x["date"])):
                if r["date"].isoformat() != w["date"] or r["unit"] != w["unit"]:
                    return False
                if abs(r["acr"] - w["acr"]) > 0.02 * max(w["acr"], 0.1):
                    return False
            return True
    except Exception:
        return False
    return False


def evaluate_step(llm, prompts, step, cases, runs=1):
    fails, n_ok = [], 0
    for c in cases:
        for run in range(runs):
            got = P.run_step(llm, prompts, step, c, seed=run)
            if step_correct(step, got, c["steps_truth"]):
                n_ok += 1
            else:
                fails.append({"report": c["report"], "expected": _expected(step, c), "local_model_output": got})
    return n_ok / (len(cases) * runs), fails


def _expected(step, c):
    st = c["steps_truth"]
    if step == "albuminuria":
        return {"results_as_ACR": st["albuminuria"],
                "note": "expected ACR after conversion; the local model may give separate albumin/creatinine instead"}
    return st[step] if step == "patient" else {"results": st[step]}


# ------------------------------------------------------------- Claude calls

def ask_claude(client, prompt: str) -> str:
    with client.beta.messages.stream(
        model=CLOUD_MODEL,
        max_tokens=32000,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=("You are a prompt engineer helping a small LOCAL medical language model (about 4B parameters) "
                "apply a clinical guideline. You never see real patient data. Write instructions that are short, "
                "concrete and literal: small models follow explicit rules and examples better than long theory."),
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError("Claude declined the request")
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.search(r"<instructions>(.*?)</instructions>", text, re.S)
    if not m:
        raise RuntimeError("no <instructions> block in Claude's answer:\n" + text[:2000])
    return m.group(1).strip()


def draft_prompt(step):
    return f"""Here is a public clinical guideline:

<guideline>
{P.GUIDELINE}
</guideline>

The task "classify a lab report by this guideline" is split into small steps. The local model only does the
reading steps; plain code does all arithmetic, unit conversion, the eGFR equation, category lookups and the
3-month rule. Write the instructions for this one step.

Step: {step}
Purpose: {STEP_PURPOSE[step]}
The local model must answer in this JSON schema (enforced by the runtime):
{json.dumps(P.STEP_SCHEMAS[step], indent=2)}

The report text will be appended after your instructions, after a line "REPORT:".
Answer with the instructions inside <instructions></instructions>."""


def refine_prompt(step, current, acc, fails, max_examples=6):
    ex = json.dumps(fails[:max_examples], indent=2, ensure_ascii=False, default=str)
    return f"""You wrote instructions for one step of a guideline pipeline. A small local model ran them on made-up
practice reports and scored {acc:.0%}. Revise the instructions so it gets these right, without overfitting to
the exact wording of these examples (other reports will be formatted differently).

Step: {step}
Purpose: {STEP_PURPOSE[step]}
JSON schema (enforced): {json.dumps(P.STEP_SCHEMAS[step])}

<current_instructions>
{current}
</current_instructions>

Mistakes (made-up reports, expected answer, what the local model returned):
<mistakes>
{ex}
</mistakes>

First say briefly what pattern of mistake you see, then give the full revised instructions inside
<instructions></instructions>."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma:4b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--start", default=str(HERE / "prompts" / "steps_v0.json"))
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "prompts" / "steps_refined.json"))
    args = ap.parse_args()

    client = anthropic.Anthropic()
    llm = P.Ollama(model=args.model, host=args.host)
    dev = P.load_cases("dev")
    prompts = P.load_prompts(args.start)
    log_path = HERE / "results" / "orchestration_log.jsonl"
    log_path.parent.mkdir(exist_ok=True)

    for step in P.STEPS:
        if args.from_scratch:
            print(f"[{step}] Claude drafts the instructions from the guideline")
            prompts[step] = {"instructions": ask_claude(client, draft_prompt(step))}
        best = None
        for rnd in range(args.max_rounds + 1):
            acc, fails = evaluate_step(llm, prompts, step, dev)
            print(f"[{step}] round {rnd}: local model {acc:.0%} on {len(dev)} practice cases")
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": datetime.now().isoformat(), "step": step, "round": rnd, "acc": acc,
                                    "instructions": prompts[step]["instructions"]}) + "\n")
            if best is None or acc > best[0]:
                best = (acc, prompts[step]["instructions"])
            if acc >= args.target or rnd == args.max_rounds:
                break
            prompts[step] = {"instructions": ask_claude(client, refine_prompt(step, prompts[step]["instructions"], acc, fails))}
        prompts[step] = {"instructions": best[1], "practice_accuracy": best[0]}
        print(f"[{step}] kept the best version ({best[0]:.0%})")

    prompts["_note"] = (f"Refined by {CLOUD_MODEL} on {len(dev)} made-up practice cases with local model "
                        f"{args.model}, {datetime.now():%Y-%m-%d}.")
    Path(args.out).write_text(json.dumps(prompts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
