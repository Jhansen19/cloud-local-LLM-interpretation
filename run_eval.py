"""Run the three arms on the held-out test set and score them.

    python run_eval.py                       # medgemma:4b, 5 runs per case, test set
    python run_eval.py --runs 1 --limit 10   # quick smoke test
    python run_eval.py --model hf.co/ggml-org/medgemma-2-26B-A4B-it-GGUF:Q4_K_M
    python run_eval.py --prompts prompts/steps_refined.json

Raw outputs go to results/<tag>/raw.jsonl (resumable: finished case/arm/run
combinations are skipped on restart). Scores go to results/<tag>/summary.json
and a page you can open in a browser: results/<tag>/results.html
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import pipeline as P

HERE = Path(__file__).parent


def cohen_kappa(pairs, labels):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def score(cases, final_by_arm):
    summary = {}
    for arm, preds in final_by_arm.items():
        s = {"n": len(preds)}
        for f, order in P.FIELDS.items():
            pairs = [(c["truth"][f], preds[c["id"]][f]) for c in cases if c["id"] in preds]
            s[f"acc_{f}"] = sum(a == b for a, b in pairs) / len(pairs) if pairs else None
            s[f"kappa_{f}"] = cohen_kappa(pairs, order + [None])
            s[f"confusion_{f}"] = {t: dict(Counter(p for tt, p in pairs if tt == t)) for t in order}
        full = [all(c["truth"][f] == preds[c["id"]][f] for f in ("g_category", "a_category", "ckd_status"))
                for c in cases if c["id"] in preds]
        s["acc_full_staging"] = sum(full) / len(full) if full else None
        s["no_answer"] = sum(1 for c in cases if c["id"] in preds and preds[c["id"]]["g_category"] is None)
        summary[arm] = s
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma:4b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default=",".join(P.ARMS))
    ap.add_argument("--prompts", default=str(HERE / "prompts" / "steps_v0.json"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cases = P.load_cases(args.split)
    if args.limit:
        cases = cases[: args.limit]
    arms = args.arms.split(",")
    prompts = P.load_prompts(args.prompts)
    llm = P.make_backend(args.backend, args.model, args.host)
    tag = args.tag or f"{args.model.replace('/', '_').replace(':', '_')}_{args.split}_{Path(args.prompts).stem}"
    out_dir = HERE / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"

    done = {}
    if raw_path.exists():
        for line in raw_path.open(encoding="utf-8"):
            r = json.loads(line)
            done[(r["case"], r["arm"], r["run"])] = r

    total = len(cases) * len(arms) * args.runs
    t0, n_new = time.time(), 0
    with raw_path.open("a", encoding="utf-8") as f:
        for ci, case in enumerate(cases):
            for arm in arms:
                for run in range(args.runs):
                    key = (case["id"], arm, run)
                    if key in done:
                        continue
                    try:
                        out = P.run_arm(arm, llm, case, seed=run, prompts=prompts)
                    except Exception as e:
                        out = {"error": f"{type(e).__name__}: {e}"}
                    rec = {"case": case["id"], "arm": arm, "run": run, **out}
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    f.flush()
                    done[key] = rec
                    n_new += 1
            el = time.time() - t0
            left = total - len(done)
            eta = el / n_new * left / 60 if n_new else 0
            print(f"[{ci + 1}/{len(cases)}] {case['id']}  done {len(done)}/{total}  ~{eta:.0f} min left", flush=True)

    final = {arm: {} for arm in arms}
    for case in cases:
        for arm in arms:
            runs = [done[(case["id"], arm, r)] for r in range(args.runs) if (case["id"], arm, r) in done]
            final[arm][case["id"]] = P.majority(runs)

    summary = score(cases, final)
    meta = {"model": args.model, "split": args.split, "runs": args.runs, "prompts": Path(args.prompts).name,
            "n_cases": len(cases)}
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2), encoding="utf-8")
    with (out_dir / "final.jsonl").open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps({"case": case["id"], "truth": case["truth"],
                                **{arm: final[arm][case["id"]] for arm in arms}}) + "\n")

    import make_page
    make_page.write(out_dir, cases, final, summary, meta)

    print("\nAccuracy (majority of %d runs, %d cases)" % (args.runs, len(cases)))
    print(f"{'arm':<18}{'full':>7}{'G':>7}{'A':>7}{'status':>8}{'risk':>7}{'no answer':>11}")
    for arm in arms:
        s = summary[arm]
        print(f"{arm:<18}{s['acc_full_staging']:>7.0%}{s['acc_g_category']:>7.0%}{s['acc_a_category']:>7.0%}"
              f"{s['acc_ckd_status']:>8.0%}{s['acc_risk']:>7.0%}{s['no_answer']:>11}")
    print(f"\nPage: {out_dir / 'results.html'}")


if __name__ == "__main__":
    main()
