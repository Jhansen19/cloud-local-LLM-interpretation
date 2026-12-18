"""Let the cloud model turn a public guideline into a runnable task by itself.

MedOrchestra's cloud model planned the steps for one task. Here Claude gets only
the guideline text and writes everything the local side needs:
  1. the reading steps (what to read, JSON schemas, instructions for the local model),
  2. the combining rules as Python code,
  3. made-up practice reports with their answers.
Then this script checks Claude's work against itself: the rules code, run on
Claude's own per-step answers, must reproduce Claude's own final answers. Any
disagreement means a bug in the rules or in the cases, and is listed for review.

Safety: Claude's code is checked statically first (only the math, datetime and re
modules; no file, network or system access). The pipeline still refuses to use it
until a person has read rules.py and set "reviewed": true in spec.json.

    python compile_guideline.py guideline/who_anaemia_summary.md --name anaemia_auto --fields-from anaemia
        # --fields-from: use the answer fields of a hand-built task, so the compiled task can be tested
        #   on that task's held-out test reports (here: data/anaemia/test.jsonl)

Needs Anthropic API access: ant auth login, or put ANTHROPIC_API_KEY in .env
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import anthropic

import orchestrate_cloud as OC
import tasks
from tasks import generated as G

HERE = Path(__file__).parent
ALLOWED_IMPORTS = {"__future__", "math", "datetime", "re"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "getattr", "setattr",
                "delattr", "vars", "input", "breakpoint", "memoryview"}

SYSTEM = ("You design guideline pipelines for a small LOCAL medical language model (about 4B parameters). The "
          "local model is good at copying values out of text and bad at arithmetic, unit conversion and multi-step "
          "rules. Plain Python code does all of that. You never see real patient data.")


def design_prompt(guideline: str, fields_hint: dict | None) -> str:
    hint = ""
    if fields_hint:
        hint = ("\nUse EXACTLY these answer fields and classes (classes ordered from least to most severe):\n"
                + json.dumps(fields_hint, indent=2) + "\n")
    return f"""Here is a public clinical guideline:

<guideline>
{guideline}
</guideline>

Design a pipeline that classifies a free-text medical report (lab report, letter, clinic note) by this guideline.
{hint}
Return one JSON object inside <spec></spec> with:
- "title": short name of the task
- "fields": answer fields, each a list of classes ordered from least to most severe
- "field_labels": a short human label per field
- "full_fields": the fields that must all be right for a case to count as fully right
- "binary": 1 to 4 clinically important yes/no questions: [{{"name", "field", "positive": [classes]}}]
- "task_prompt": instructions for answering the whole task in one go (used for the baselines; ask for
   "reasoning" then each field)
- "steps": the READING steps for the local model. Each:
   {{"name": short snake_case, "purpose": one sentence,
     "list": true if the step returns a list of results (then the schema is {{"type":"object","properties":
       {{"results":{{"type":"array","items":{{...}}}}}},"required":["results"]}}), false for one object,
     "schema": JSON schema (use "date" in YYYY-MM-DD for dated results; use enums for units),
     "evidence_numbers": the numeric property names whose value must appear in the copied evidence,
     "instructions": literal instructions for the 4B model (what to read, what NOT to read, unit spelling,
       date format). Do not ask it to calculate anything.}}
  The runtime adds an "evidence" property to every item automatically; do not add it yourself.
Keep the number of steps small (2 to 4)."""


def rules_prompt(guideline: str, spec: dict) -> str:
    return f"""Here is a public clinical guideline:

<guideline>
{guideline}
</guideline>

And the pipeline design (the local model fills in the step outputs):
<spec>
{json.dumps({k: spec[k] for k in ("fields", "full_fields", "steps")}, indent=2)}
</spec>

Write Python that turns the step outputs into the answer:

def combine(step_out: dict) -> dict:
    # step_out[step_name] is the step's JSON (list steps: {{"results": [...]}}); items also carry "evidence"
    # return a dict with every answer field, using exactly the class names in "fields"

Rules for the code: Python 3.10, standard library only, and import nothing except math, datetime and re.
No file, network or system access. Raise ValueError for input you cannot use. Convert units and pick the most
recent result where the guideline says so. Put the whole module inside <code></code>."""


def cases_prompt(guideline: str, spec: dict, n: int) -> str:
    return f"""Here is a public clinical guideline:

<guideline>
{guideline}
</guideline>

And a pipeline design:
<spec>
{json.dumps({k: spec[k] for k in ("fields", "steps")}, indent=2)}
</spec>

Write {n} MADE-UP reports (no real people) for practising the local model. Vary the format (lab table, patient
portal export, letter, clinic note), date style (2026-03-04, 04.03.2026, 4 Mar 2026), units, and include traps
(similar-looking tests that must not be read, older results, values written in another unit). Cover every class
of every field, and keep values clearly away from cut-offs.

For each case give: "report" (the text), "steps_truth" (what each reading step should return, keyed by step
name, exactly in the step's schema without "evidence"; list steps as {{"results": [...]}}), and "truth" (the
correct answer for every field). Work out "truth" from the guideline yourself, independently.
Return a JSON list inside <cases></cases>."""


def check_code(src: str) -> list[str]:
    problems = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += [f"imports {a.name}" for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"imports from {node.module}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"uses {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"uses attribute {node.attr}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "combine" for n in tree.body):
        problems.append("no combine() function")
    return sorted(set(problems))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("guideline")
    ap.add_argument("--name", required=True)
    ap.add_argument("--fields-from", default="", help="hand-built task whose answer fields to use (e.g. anaemia)")
    ap.add_argument("--n-practice", type=int, default=24)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"],
                    help="Claude's thinking effort; lower is cheaper")
    args = ap.parse_args()
    OC.EFFORT = args.effort

    guideline = Path(args.guideline).read_text(encoding="utf-8")
    client = anthropic.Anthropic()
    out = G.GEN / args.name
    out.mkdir(parents=True, exist_ok=True)
    data = HERE / "data" / "generated" / args.name
    data.mkdir(parents=True, exist_ok=True)

    hint = None
    if args.fields_from:
        ref = tasks.load(args.fields_from)
        hint = ref.FIELDS

    print("1/3 Claude designs the steps")
    spec = json.loads(OC.ask_claude(client, design_prompt(guideline, hint), tag="spec", system=SYSTEM))
    spec["guideline_file"] = Path(args.guideline).as_posix()
    if args.fields_from:
        spec["split_dirs"] = {"test": ref.DATA_DIR}  # test on the hand-made held-out reports
    spec["reviewed"] = False

    print("2/3 Claude writes the combining rules")
    code = OC.ask_claude(client, rules_prompt(guideline, spec), tag="code", system=SYSTEM)
    problems = check_code(code)
    (out / "rules.py").write_text("# Written by the cloud model (compile_guideline.py). Review before use.\n" + code,
                                  encoding="utf-8")
    prompts = {s["name"]: {"instructions": s["instructions"]} for s in spec["steps"]}
    prompts["_note"] = f"Written by {OC.CLOUD_MODEL} from {spec['guideline_file']} (compile_guideline.py)."
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    if problems:
        print("STOP: the rules code failed the safety check and was not run:", problems)
        return

    print("3/3 Claude writes practice reports")
    cases = json.loads(OC.ask_claude(client, cases_prompt(guideline, spec, args.n_practice), tag="cases",
                                     system=SYSTEM))
    rules = G.load_rules(out / "rules.py")
    report = {"cases": len(cases), "agree": 0, "disagree": []}
    with (data / "dev.jsonl").open("w", encoding="utf-8") as f:
        for i, c in enumerate(cases):
            c["id"] = f"{args.name}{i:03d}"
            try:
                got = rules.combine(c["steps_truth"])
                same = all(got.get(k) == c["truth"].get(k) for k in spec["fields"])
            except Exception as e:
                got, same = {"error": f"{type(e).__name__}: {e}"}, False
            if same:
                report["agree"] += 1
            else:
                report["disagree"].append({"case": c["id"], "claude_truth": c["truth"], "rules_code_gives": got})
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "self_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    print(f"\nRules code reproduces Claude's own answers in {report['agree']} of {report['cases']} practice cases.")
    for d in report["disagree"][:5]:
        print("  disagree:", json.dumps(d, default=str)[:300])
    print(f"\nWrote tasks/generated/{args.name}/ and data/generated/{args.name}/dev.jsonl")
    print(f"Claude usage: {OC.USAGE['calls']} calls, {OC.USAGE['input_tokens']} input + "
          f"{OC.USAGE['output_tokens']} output tokens, estimated ${OC.cost_usd(OC.USAGE):.3f} (effort {OC.EFFORT})")
    print(f"Next: read tasks/generated/{args.name}/rules.py, set \"reviewed\": true in spec.json, then\n"
          f"  python run_eval.py --task generated:{args.name}")


if __name__ == "__main__":
    main()
