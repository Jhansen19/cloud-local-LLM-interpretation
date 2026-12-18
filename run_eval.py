"""Run the arms on the held-out test set and score them.

    python run_eval.py                                   # KDIGO, medgemma:4b, 5 runs, test set
    python run_eval.py --task anaemia                    # WHO anaemia
    python run_eval.py --runs 1 --limit 10               # quick smoke test
    python run_eval.py --arms orchestrated,orchestrated_plain
    python run_eval.py --prompts prompts/steps_refined.json
    python run_eval.py --backend mock                    # test the plumbing without a GPU

Writes to results/<tag>/:
  raw.jsonl            every run (resumable: finished case/arm/run combinations are skipped)
  summary.json         all statistics
  results.html         results page (open in a browser)
  failure_report.html  where the local model fails and what it does not understand
  feedback.json        privacy-safe error counts for the cloud (no report text; see feedback.py)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import failure_report
import feedback
import make_page
import metrics
import pipeline as P
import tasks

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="kdigo", help="kdigo, anaemia or generated:<name>")
    ap.add_argument("--model", default="medgemma:4b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default=",".join(P.DEFAULT_ARMS), help="any of " + ",".join(P.ARMS))
    ap.add_argument("--prompts", default="")
    ap.add_argument("--min-agreement", type=float, default=0.8,
                    help="share of runs that must give the same answer, else a human reviews the case")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    task = tasks.load(args.task)
    prompts_path = Path(args.prompts or HERE / task.DEFAULT_PROMPTS)
    cases = P.load_cases(args.split, task)
    if args.limit:
        cases = cases[: args.limit]
    arms = args.arms.split(",")
    prompts = P.load_prompts(prompts_path)
    llm = P.make_backend(args.backend, args.model, args.host, task)
    model_tag = "mock" if args.backend == "mock" else args.model.replace("/", "_").replace(":", "_")
    tag = args.tag or f"{task.NAME.replace(':', '_')}_{model_tag}_{args.split}_{prompts_path.stem}"
    out_dir = HERE / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"

    done = {}
    if raw_path.exists():
        for line in raw_path.open(encoding="utf-8"):
            r = json.loads(line)
            done[(r["case"], r["arm"], r["run"])] = r

    total = len(cases) * len(arms) * args.runs
    todo = sum(1 for c in cases for a in arms for r in range(args.runs) if (c["id"], a, r) not in done)
    t0, n_new = time.time(), 0
    with raw_path.open("a", encoding="utf-8") as f:
        for ci, case in enumerate(cases):
            for arm in arms:
                for run in range(args.runs):
                    key = (case["id"], arm, run)
                    if key in done:
                        continue
                    try:
                        out = P.run_arm(arm, llm, task, case, seed=run, prompts=prompts)
                    except Exception as e:
                        out = {"error": f"{type(e).__name__}: {e}"}
                    rec = {"case": case["id"], "arm": arm, "run": run, **out}
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    f.flush()
                    done[key] = rec
                    n_new += 1
            el = time.time() - t0
            eta = el / n_new * (todo - n_new) / 60 if n_new else 0
            print(f"[{ci + 1}/{len(cases)}] {case['id']}  done {len(done)}/{total}  ~{eta:.0f} min left", flush=True)

    runs_by_arm = defaultdict(dict)
    final = {arm: {} for arm in arms}
    for case in cases:
        for arm in arms:
            runs = [done[(case["id"], arm, r)] for r in range(args.runs) if (case["id"], arm, r) in done]
            runs_by_arm[arm][case["id"]] = runs
            final[arm][case["id"]] = P.decide(task, runs, args.min_agreement)

    summary = {arm: metrics.score_arm(task, cases, final[arm], runs_by_arm[arm]) for arm in arms}
    meta = {"task": args.task, "title": task.TITLE, "model": args.model if args.backend != "mock" else "mock",
            "split": args.split, "runs": args.runs, "prompts": prompts_path.name, "n_cases": len(cases),
            "min_agreement": args.min_agreement}
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2, default=str),
                                          encoding="utf-8")
    with (out_dir / "final.jsonl").open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps({"case": case["id"], "truth": case["truth"],
                                **{arm: final[arm][case["id"]] for arm in arms}}) + "\n")

    make_page.write(out_dir, task, cases, final, summary, meta)
    failure_report.write(out_dir, task, cases, runs_by_arm, final, summary)
    if "orchestrated" in arms:
        fb = feedback.build(task, cases, runs_by_arm["orchestrated"], final["orchestrated"], meta)
        (out_dir / "feedback.json").write_text(json.dumps(fb, indent=2), encoding="utf-8")

    print(f"\n{task.TITLE}: majority of {args.runs} runs, {len(cases)} cases")
    print(f"{'arm':<20}{'full':>7}{'95% CI':>13}{'auto':>7}{'acc auto':>10}{'caught':>9}{'no ans':>8}")
    for arm in arms:
        s = summary[arm]
        sel = s["selective"]
        ci = f"{s['full']['ci_low']:.0%}-{s['full']['ci_high']:.0%}"
        acc_auto = sel["accuracy_auto"]["value"]
        caught = f"{sel['errors_caught']['k']}/{sel['errors_caught']['n']}"
        acc_auto = "–" if acc_auto is None else f"{acc_auto:.0%}"
        print(f"{arm:<20}{s['full']['value']:>7.0%}{ci:>13}{sel['coverage']['value']:>7.0%}"
              f"{acc_auto:>10}{caught:>9}{s['no_answer']:>8}")
    print(f"\nResults page:   {out_dir / 'results.html'}")
    print(f"Failure report: {out_dir / 'failure_report.html'}")


if __name__ == "__main__":
    main()
