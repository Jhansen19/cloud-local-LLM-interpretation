"""The cloud side: Claude writes and refines the step prompts.

Claude sees only the public guideline, the step definitions, and the made-up
PRACTICE cases. It never sees the test reports. The local model answers the
practice cases on this machine; only those synthetic answers and the per-step
mistakes are sent to Claude.

    python orchestrate_cloud.py                        # KDIGO: refine prompts/steps_v0.json
    python orchestrate_cloud.py --task anaemia
    python orchestrate_cloud.py --from-scratch         # let Claude write the first draft too
    python orchestrate_cloud.py --feedback results/<tag>/feedback.json
        # the private feedback loop: Claude also gets the self-check COUNTS from a run on
        # private reports (no report text; see feedback.py) and revises the steps that fail.
        # A revision is kept only if it does at least as well on the practice set.

Needs Anthropic API access: ant auth login, or put ANTHROPIC_API_KEY in .env
Writes prompts/<task>_steps_refined.json (KDIGO: prompts/steps_refined.json)
and results/orchestration_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import anthropic

import checks
import feedback as FB
import pipeline as P
import tasks

HERE = Path(__file__).parent
CLOUD_MODEL = "claude-opus-5-5"

# Load ANTHROPIC_API_KEY from .env (git-ignored) if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
except ImportError:
    pass


# ------------------------------------------------------------- step scoring on practice cases

def evaluate_step(llm, task, prompts, step, cases, runs=1):
    fails, n_ok = [], 0
    for c in cases:
        for run in range(runs):
            got, issues, _, _ = P.run_step_checked(llm, task, prompts, step, c, seed=run)
            if task.step_correct(step, got, c["steps_truth"]):
                n_ok += 1
            else:
                fails.append({"report": c["report"], "expected": task.expected_step(step, c),
                              "local_model_output": got, "what_is_wrong": task.diagnose(step, got, c["steps_truth"]),
                              "self_check_issues": issues})
    return n_ok / (len(cases) * runs), fails


# ------------------------------------------------------------- Claude calls

SYSTEM = ("You are a prompt engineer helping a small LOCAL medical language model (about 4B parameters) "
          "apply a clinical guideline. You never see real patient data. Write instructions that are short, "
          "concrete and literal: small models follow explicit rules and examples better than long theory.")


def ask_claude(client, prompt: str, tag: str = "instructions", system: str = SYSTEM) -> str:
    with client.beta.messages.stream(
        model=CLOUD_MODEL,
        max_tokens=32000,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=system,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError("Claude declined the request")
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    if not m:
        raise RuntimeError(f"no <{tag}> block in Claude's answer:\n" + text[:2000])
    return m.group(1).strip()


def draft_prompt(task, step):
    return f"""Here is a public clinical guideline:

<guideline>
{task.GUIDELINE}
</guideline>

The task "classify a report by this guideline" is split into small steps. The local model only does the
reading steps; plain code does all arithmetic, unit conversion, category lookups and combining rules.
Write the instructions for this one step.

Step: {step}
Purpose: {task.STEP_PURPOSE[step]}
The local model must answer in this JSON schema (enforced by the runtime):
{json.dumps(task.STEP_SCHEMAS[step], indent=2)}

The runtime adds a sentence asking the model to copy exact "evidence" from the report for every item, and
code checks that evidence. The report text will be appended after your instructions, after a line "REPORT:".
Answer with the instructions inside <instructions></instructions>."""


def refine_prompt(task, step, current, acc, fails, max_examples=6):
    ex = json.dumps(fails[:max_examples], indent=2, ensure_ascii=False, default=str)
    return f"""You wrote instructions for one step of a guideline pipeline. A small local model ran them on made-up
practice reports and scored {acc:.0%}. Revise the instructions so it gets these right, without overfitting to
the exact wording of these examples (other reports will be formatted differently).

Step: {step}
Purpose: {task.STEP_PURPOSE[step]}
JSON schema (enforced): {json.dumps(task.STEP_SCHEMAS[step])}

<current_instructions>
{current}
</current_instructions>

Mistakes (made-up reports, expected answer, what the local model returned, and what is wrong):
<mistakes>
{ex}
</mistakes>

First say briefly what pattern of mistake you see, then give the full revised instructions inside
<instructions></instructions>."""


def feedback_prompt(task, step, current, fb_step, fb_all):
    codes = {k: checks.ISSUE_CODES[k] for k in set(fb_step["issues_first_try"]) | set(fb_step["issues_after_retries"])}
    return f"""You wrote instructions for one reading step of a guideline pipeline. The local model has now run them
on PRIVATE reports that you cannot see. All you get is a privacy-safe summary: counts of self-check failures,
broken down by report-format features that were computed on the private machine. There is no answer key for
these reports, so the counts show where the model is unsure or makes up evidence, not every mistake.

Step: {step}
Purpose: {task.STEP_PURPOSE[step]}
JSON schema (enforced): {json.dumps(task.STEP_SCHEMAS[step])}

<current_instructions>
{current}
</current_instructions>

What the issue codes mean:
{json.dumps(codes, indent=2)}

Self-check summary for this step (counts only):
{json.dumps(fb_step, indent=2)}

Runs disagreeing per answer field, over all steps: {json.dumps(fb_all["runs_disagree_on"])}

Work out which kinds of report the instructions handle badly (look for a feature value with a much higher
failure share than overall), and revise the instructions to handle them explicitly. Do not remove rules that
work. Say briefly what you changed and why, then give the full revised instructions inside
<instructions></instructions>."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="kdigo")
    ap.add_argument("--model", default="medgemma:4b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--start", default="")
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--feedback", default="", help="feedback.json from a run on private reports")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    task = tasks.load(args.task)
    start = Path(args.start or HERE / task.DEFAULT_PROMPTS)
    out = Path(args.out or (HERE / "prompts" / ("steps_refined.json" if task.NAME == "kdigo"
                                                  else f"{task.NAME}_steps_refined.json")))
    client = anthropic.Anthropic()
    llm = P.Ollama(model=args.model, host=args.host)
    dev = P.load_cases("dev", task)
    prompts = P.load_prompts(start)
    log_path = HERE / "results" / "orchestration_log.jsonl"
    log_path.parent.mkdir(exist_ok=True)

    fb = None
    if args.feedback:
        fb = json.loads(Path(args.feedback).read_text(encoding="utf-8"))
        FB.assert_safe(fb, task)  # refuse to send anything but the fixed vocabulary and counts
        print(f"loaded privacy-checked feedback from {args.feedback}")

    def log(**kw):
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(), "task": task.NAME, **kw}) + "\n")

    for step in task.STEPS:
        if args.from_scratch:
            print(f"[{step}] Claude drafts the instructions from the guideline")
            prompts[step] = {"instructions": ask_claude(client, draft_prompt(task, step))}

        if fb is not None:
            fs = fb["steps"].get(step, {})
            if not (fs.get("issues_first_try") or fs.get("issues_after_retries")):
                print(f"[{step}] no self-check failures on the private run; kept as is")
                continue
            base_acc, _ = evaluate_step(llm, task, prompts, step, dev)
            cand = ask_claude(client, feedback_prompt(task, step, prompts[step]["instructions"], fs, fb))
            trial = dict(prompts, **{step: {"instructions": cand}})
            new_acc, _ = evaluate_step(llm, task, trial, step, dev)
            keep = new_acc >= base_acc
            print(f"[{step}] feedback revision: practice {base_acc:.0%} -> {new_acc:.0%}: {'kept' if keep else 'rejected'}")
            log(step=step, mode="feedback", base_acc=base_acc, new_acc=new_acc, kept=keep, instructions=cand)
            if keep:
                prompts[step] = {"instructions": cand, "practice_accuracy": new_acc, "from_feedback": True}
            continue

        best = None
        for rnd in range(args.max_rounds + 1):
            acc, fails = evaluate_step(llm, task, prompts, step, dev)
            print(f"[{step}] round {rnd}: local model {acc:.0%} on {len(dev)} practice cases")
            log(step=step, round=rnd, acc=acc, instructions=prompts[step]["instructions"])
            if best is None or acc > best[0]:
                best = (acc, prompts[step]["instructions"])
            if acc >= args.target or rnd == args.max_rounds:
                break
            prompts[step] = {"instructions": ask_claude(client, refine_prompt(task, step, prompts[step]["instructions"],
                                                                              acc, fails))}
        prompts[step] = {"instructions": best[1], "practice_accuracy": best[0]}
        print(f"[{step}] kept the best version ({best[0]:.0%})")

    prompts["_note"] = (f"Refined by {CLOUD_MODEL} on {len(dev)} made-up practice cases with local model "
                        f"{args.model}, {datetime.now():%Y-%m-%d}"
                        + (", using privacy-safe feedback counts from a private run." if fb else "."))
    out.write_text(json.dumps(prompts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
