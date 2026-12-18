"""Scoring: accuracy, precision, recall (sensitivity), specificity, F1, Cohen's kappa,
95% confidence intervals, run-to-run consistency, and how well the "needs a human"
flag works.

Conventions
- A missing answer (None) counts as wrong, and as "not detected" in yes/no questions
  (the cautious choice for sensitivity).
- Confidence intervals are Wilson score intervals (good for small samples and for
  proportions near 0% or 100%).
"""
from __future__ import annotations

import math
from collections import Counter


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def prop(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"value": k / n if n else None, "k": k, "n": n, "ci_low": lo, "ci_high": hi}


def cohen_kappa(pairs, labels):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _div(a, b):
    return a / b if b else None


def per_class(pairs, order):
    """Precision, recall (sensitivity), specificity and F1 for each class, one against the rest."""
    out = {}
    for c in order:
        tp = sum(t == c and p == c for t, p in pairs)
        fp = sum(t != c and p == c for t, p in pairs)
        fn = sum(t == c and p != c for t, p in pairs)
        tn = len(pairs) - tp - fp - fn
        prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
        out[c] = {"support": tp + fn, "predicted": tp + fp, "precision": prec, "recall": rec,
                  "specificity": _div(tn, tn + fp),
                  "f1": (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if tp + fn else None)}
    f1s = [v["f1"] for v in out.values() if v["support"] and v["f1"] is not None]
    return out, (sum(f1s) / len(f1s) if f1s else None)


def binary(pairs, positive):
    tp = sum(t in positive and p in positive for t, p in pairs)
    fn = sum(t in positive and p not in positive for t, p in pairs)
    fp = sum(t not in positive and p in positive for t, p in pairs)
    tn = sum(t not in positive and p not in positive for t, p in pairs)
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": prop(tp, tp + fn), "specificity": prop(tn, tn + fp),
            "ppv": prop(tp, tp + fp), "npv": prop(tn, tn + fn)}


def score_arm(task, cases, final: dict, runs_by_case: dict | None = None) -> dict:
    """final: case id -> decided answer (from pipeline.decide). runs_by_case: case id -> list of run records."""
    cs = [c for c in cases if c["id"] in final]
    s = {"n": len(cs), "fields": {}, "binary": [], "selective": {}, "consistency": {}}
    for f, order in task.FIELDS.items():
        pairs = [(c["truth"][f], final[c["id"]].get(f)) for c in cs]
        k = sum(a == b for a, b in pairs)
        classes, macro = per_class(pairs, order)
        s["fields"][f] = {
            "accuracy": prop(k, len(pairs)),
            "kappa": cohen_kappa(pairs, order + [None]),
            "macro_f1": macro,
            "per_class": classes,
            "confusion": {t: dict(Counter(p for tt, p in pairs if tt == t)) for t in order},
        }
    ok = [all(c["truth"][f] == final[c["id"]].get(f) for f in task.FULL_FIELDS) for c in cs]
    s["full"] = prop(sum(ok), len(ok))
    s["no_answer"] = sum(1 for c in cs if any(final[c["id"]].get(f) is None for f in task.FULL_FIELDS))
    for b in task.BINARY:
        pairs = [(c["truth"][b["field"]], final[c["id"]].get(b["field"])) for c in cs]
        s["binary"].append({"name": b["name"], **binary(pairs, set(b["positive"]))})

    # the "needs a human" flag
    flagged = [c for c, good in zip(cs, ok) if final[c["id"]].get("review")]
    auto = [(c, good) for c, good in zip(cs, ok) if not final[c["id"]].get("review")]
    wrong = [c for c, good in zip(cs, ok) if not good]
    s["selective"] = {
        "coverage": prop(len(auto), len(cs)),                                   # answered without a human
        "accuracy_auto": prop(sum(g for _, g in auto), len(auto)),             # right among those
        "errors_caught": prop(sum(1 for c in wrong if final[c["id"]].get("review")), len(wrong)),
        "false_alarms": prop(sum(1 for c, g in zip(cs, ok) if g and final[c["id"]].get("review")),
                             sum(ok)),
        "reasons": dict(Counter(r.split(":")[0] for c in flagged for r in final[c["id"]].get("reasons", []))),
    }
    # run-to-run consistency ("precision" in the sense of repeatability)
    agr = [final[c["id"]].get("agreement") for c in cs if final[c["id"]].get("agreement") is not None]
    s["consistency"] = {"mean_agreement": sum(agr) / len(agr) if agr else None,
                        "all_runs_identical": prop(sum(a == 1.0 for a in agr), len(agr))}

    # step-level reading accuracy (only for arms that run the steps)
    if runs_by_case:
        steps = {}
        for c in cs:
            for r in runs_by_case.get(c["id"], []):
                if "raw" not in r or not isinstance(r["raw"], dict) or not set(task.STEPS) <= set(r["raw"]):
                    continue
                for st in task.STEPS:
                    right = task.step_correct(st, r["raw"][st], c["steps_truth"])
                    if right is None:  # no answer key for this step in this data set
                        continue
                    d = steps.setdefault(st, {"ok": 0, "n": 0, "retried": 0, "fixed_by_retry": 0})
                    d["n"] += 1
                    d["ok"] += right
                    if (r.get("attempts") or {}).get(st, 1) > 1:
                        d["retried"] += 1
                        d["fixed_by_retry"] += not (r.get("issues") or {}).get(st)
        s["steps"] = {st: {"accuracy": prop(d["ok"], d["n"]), "retried": d["retried"],
                           "fixed_by_retry": d["fixed_by_retry"]} for st, d in steps.items()}
    return s
