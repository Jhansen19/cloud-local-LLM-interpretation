"""Load a task that the cloud model compiled from a guideline (compile_guideline.py).

The files live in tasks/generated/<name>/:
  spec.json      steps, schemas, answer fields (written by Claude)
  rules.py       combine(step_out) -> answer   (written by Claude)
  prompts.json   step instructions             (written by Claude)
Practice cases written by Claude are in data/generated/<name>/dev.jsonl.

A generated task is only loaded after a person has read rules.py and set
"reviewed": true in spec.json. Until then the pipeline refuses to run it.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

from checks import find_evidence, parse_iso

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "tasks" / "generated"

GENERIC_FEATURE_VOCAB = {
    "layout": {"table or list", "prose"},
    "date style": {"day.month.year", "ISO", "written month"},
    "older results listed": {"yes", "no"},
}


def _with_evidence(schema: dict, is_list: bool) -> dict:
    s = json.loads(json.dumps(schema))
    item = s["properties"]["results"]["items"] if is_list else s
    item.setdefault("properties", {})["evidence"] = {"type": "string", "maxLength": 300}
    item["required"] = list(dict.fromkeys(item.get("required", []) + ["evidence"]))
    return s


def generic_features(report: str) -> dict:
    if re.search(r"\d{2}\.\d{2}\.\d{4}", report):
        ds = "day.month.year"
    elif re.search(r"\d{4}-\d{2}-\d{2}", report):
        ds = "ISO"
    else:
        ds = "written month"
    dates = len(set(re.findall(r"\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}|\d{1,2} [A-Z][a-z]{2} \d{4}", report)))
    return {"layout": "table or list" if sum(1 for l in report.splitlines() if l.strip()) > 8 else "prose",
            "date style": ds, "older results listed": "yes" if dates > 2 else "no"}


def load_rules(path: Path):
    spec = importlib.util.spec_from_file_location(f"generated_rules_{path.parent.name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(name: str, spec: dict, rules) -> SimpleNamespace:
    steps = {s["name"]: s for s in spec["steps"]}
    list_steps = {n for n, s in steps.items() if s.get("list")}
    fields = spec["fields"]

    def diagnose(step, got, truth):
        if step not in truth:
            return None  # this case has no answer key for this step (e.g. a hand-made test set)
        want = truth[step]
        if not isinstance(got, dict) or "_unparsed" in got:
            return ["no usable answer"]
        if step not in list_steps:
            return [f"wrong {k}" for k, v in want.items() if got.get(k) != v]
        rows = got.get("results") or []
        if not rows:
            return ["returned nothing"]
        errs = []
        w_rows = want if isinstance(want, list) else want.get("results", [])
        key = "date" if all("date" in r for r in w_rows) else None
        if key:
            g = {}
            for r in rows:
                d = parse_iso(r.get("date"))
                g.setdefault(d.isoformat() if d else "?", []).append(r)
            for w in w_rows:
                if w["date"] not in g:
                    errs.append("missed a result (or wrong date)")
                    continue
                r = g[w["date"]][0]
                errs += [f"wrong {k}" for k, v in w.items() if k != "date" and r.get(k) != v]
            if len(rows) > len(w_rows):
                errs.append("listed an extra result")
        else:
            if len(rows) != len(w_rows):
                errs.append("wrong number of results")
            for r, w in zip(rows, w_rows):
                errs += [f"wrong {k}" for k, v in w.items() if r.get(k) != v]
        return sorted(set(errs))

    def step_correct(step, got, truth):
        d = diagnose(step, got, truth)
        return None if d is None else not d

    def mock_step(case, step):
        t = case["steps_truth"][step]
        nums = steps[step].get("evidence_numbers", [])
        if step in list_steps:
            rows = t if isinstance(t, list) else t.get("results", [])
            return {"results": [dict(r, evidence=find_evidence(case["report"], [str(r[n]) for n in nums if r.get(n) is not None]))
                                for r in rows]}
        return dict(t, evidence=find_evidence(case["report"], [str(t[n]) for n in nums if t.get(n) is not None]))

    final_schema = {"type": "object",
                    "properties": {"reasoning": {"type": "string", "maxLength": 1500},
                                   **{f: {"type": "string", "enum": order} for f, order in fields.items()}},
                    "required": ["reasoning", *fields]}
    split_dirs = spec.get("split_dirs", {})
    return SimpleNamespace(
        NAME=f"generated:{name}", TITLE=spec.get("title", name) + " (compiled by the cloud model)",
        GUIDELINE=(ROOT / spec["guideline_file"]).read_text(encoding="utf-8"),
        DATA_DIR=f"data/generated/{name}", SPLIT_DIRS=split_dirs,
        DEFAULT_PROMPTS=f"tasks/generated/{name}/prompts.json",
        FIELDS=fields, FULL_FIELDS=spec["full_fields"],
        FIELD_LABEL={f: spec.get("field_labels", {}).get(f, f) for f in fields},
        BINARY=spec.get("binary", []),
        STEP_SCHEMAS={n: _with_evidence(s["schema"], n in list_steps) for n, s in steps.items()},
        STEPS=list(steps), LIST_STEPS=list_steps,
        EVIDENCE_NUMBERS={n: s.get("evidence_numbers", []) for n, s in steps.items()},
        STEP_PURPOSE={n: s["purpose"] for n, s in steps.items()},
        FINAL_SCHEMA=final_schema,
        TASK_PROMPT=spec["task_prompt"].rstrip() + "\n\nREPORT:\n",
        combine=rules.combine, extra_checks=lambda step, out: [],
        diagnose=diagnose, step_correct=step_correct,
        expected_step=lambda step, case: case["steps_truth"].get(step),
        format_features=generic_features, FEATURE_VOCAB=GENERIC_FEATURE_VOCAB,
        mock_step=mock_step,
    )


def load(name: str):
    d = GEN / name
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    if not spec.get("reviewed"):
        raise PermissionError(
            f"tasks/generated/{name}/rules.py was written by the cloud model and has not been reviewed. "
            f"Read it, then set \"reviewed\": true in tasks/generated/{name}/spec.json.")
    return build(name, spec, load_rules(d / "rules.py"))
