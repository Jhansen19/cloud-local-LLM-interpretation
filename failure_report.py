"""A page for a human reader: where the local model fails, and what it does not understand.

Built from one evaluation run (results/<tag>/raw.jsonl). It answers:
  1. In plain words: which reading step fails most, how, and on which kinds of report.
  2. Which final answers get confused with which.
  3. What the self-checks caught (this part needs no answer key, so it also works on real data).
  4. Examples: the report with the model's quoted evidence highlighted, what was expected, what it gave.

    python failure_report.py results/<tag>          # rebuilds results/<tag>/failure_report.html
"""
from __future__ import annotations

import html
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import checks
import pipeline as P
import tasks

ARM_LABEL = {"local_only": "Local model alone", "local_guideline": "Local model + full guideline",
             "orchestrated": "Local model + cloud-written steps + safety checks",
             "orchestrated_plain": "Local model + cloud-written steps (no checks)"}
STEP_ARMS = ("orchestrated", "orchestrated_plain")


def _pct(a, b):
    return f"{a / b:.0%}" if b else "–"


def _highlight(report: str, evidences: list[str]) -> str:
    spans = []
    for ev in evidences:
        for frag in checks.fragments(ev):
            pat = r"\s+".join(re.escape(w) for w in frag.split())
            pat = pat.replace("u", "[uµμ]") if "umol" in frag.lower() else pat
            m = re.search(pat, report, re.I)
            if m:
                spans.append(m.span())
    spans.sort()
    out, pos = [], 0
    for a, b in spans:
        if a < pos:
            continue
        out.append(html.escape(report[pos:a]))
        out.append(f"<mark>{html.escape(report[a:b])}</mark>")
        pos = b
    out.append(html.escape(report[pos:]))
    return "".join(out)


def analyse(task, cases, runs_by_arm, final_by_arm):
    by_id = {c["id"]: c for c in cases}
    feats = {c["id"]: task.format_features(c["report"]) for c in cases}
    A = {"steps": {}, "confusions": {}, "selfcheck": {}, "examples": defaultdict(list), "sentences": []}

    for arm in [a for a in STEP_ARMS if a in runs_by_arm]:
        step_stats = {}
        for st in task.STEPS:
            n, errs, by_feat = 0, Counter(), defaultdict(lambda: [0, 0])  # feature=value -> [fails, runs]
            err_feat = defaultdict(Counter)
            for cid, runs in runs_by_arm[arm].items():
                c = by_id[cid]
                for r in runs:
                    if not isinstance(r.get("raw"), dict) or st not in r["raw"]:
                        continue
                    d = task.diagnose(st, r["raw"][st], c["steps_truth"])
                    if d is None:  # no answer key for this step in this data set
                        continue
                    n += 1
                    for fk, fv in feats[cid].items():
                        by_feat[(fk, fv)][1] += 1
                        by_feat[(fk, fv)][0] += bool(d)
                    for e in d:
                        errs[e] += 1
                        for fk, fv in feats[cid].items():
                            err_feat[e][(fk, fv)] += 1
                        if arm == "orchestrated" and len(A["examples"][(st, e)]) < 3 and \
                                cid not in [x["case"] for x in A["examples"][(st, e)]]:
                            items = checks.items_of(task, st, r["raw"][st]) if isinstance(r["raw"][st], dict) else []
                            A["examples"][(st, e)].append({
                                "case": cid, "run": r["run"],
                                "report_html": _highlight(c["report"], [str(i.get("evidence") or "") for i in items]),
                                "expected": task.expected_step(st, c), "got": r["raw"][st],
                                "issues": (r.get("issues") or {}).get(st, [])})
            step_stats[st] = {"n": n, "errors": errs, "by_feature": by_feat, "err_feat": err_feat}
        A["steps"][arm] = step_stats

    # final-answer confusions, all arms
    for arm, final in final_by_arm.items():
        conf = Counter()
        for c in cases:
            p = final.get(c["id"], {})
            for f in task.FULL_FIELDS:
                if p.get(f) != c["truth"][f]:
                    conf[(f, c["truth"][f], p.get(f))] += 1
        A["confusions"][arm] = conf

    # self-checks: what was visible without an answer key
    for arm in [a for a in STEP_ARMS if a in runs_by_arm]:
        first, last, retried, n = Counter(), Counter(), Counter(), 0
        for runs in runs_by_arm[arm].values():
            for r in runs:
                n += 1
                for st, codes in (r.get("first_issues") or {}).items():
                    first.update(f"{st}: {c}" for c in codes)
                for st, codes in (r.get("issues") or {}).items():
                    last.update(f"{st}: {c}" for c in codes)
                for st, a in (r.get("attempts") or {}).items():
                    if a > 1:
                        retried[st] += 1
        A["selfcheck"][arm] = {"runs": n, "first": first, "last": last, "retried": retried}

    # plain-language sentences (main arm)
    main = "orchestrated" if "orchestrated" in A["steps"] else next(iter(A["steps"]), None)
    if main:
        for st, d in A["steps"][main].items():
            if not d["n"]:
                continue
            for e, k in d["errors"].most_common(3):
                s = f"<b>{st}</b> step: <b>{e}</b> in {k} of {d['n']} runs ({k / d['n']:.0%})."
                # which kind of report makes it worse
                best = None
                for (fk, fv), m in d["err_feat"][e].items():
                    tot = d["by_feature"][(fk, fv)][1]
                    if tot >= 3 and m >= 2:
                        lift = (m / tot) / (k / d["n"])
                        share = m / k
                        if lift >= 1.5 and (best is None or lift > best[0]):
                            best = (lift, fk, fv, m, tot, share)
                if best:
                    _, fk, fv, m, tot, share = best
                    s += (f" It happens mostly when <i>{html.escape(fk)}</i> is <i>{html.escape(fv)}</i>: "
                          f"{m} of {tot} such runs ({m / tot:.0%}, against {k / d['n']:.0%} overall).")
                A["sentences"].append(s)
        if not A["sentences"]:
            A["sentences"].append("No reading mistakes in the cloud-guided version on this set.")
    for arm, conf in A["confusions"].items():
        for (f, t, p), k in conf.most_common(2):
            A["sentences"].append(f"{ARM_LABEL.get(arm, arm)}: answered <b>{html.escape(str(p))}</b> where the answer "
                                  f"was <b>{html.escape(str(t))}</b> ({task.FIELD_LABEL.get(f, f)}) in {k} case(s).")
    return A


def write(out_dir: Path, task, cases, runs_by_arm, final_by_arm, summary):
    A = analyse(task, cases, runs_by_arm, final_by_arm)
    h = []
    h.append("<h2>1. In plain words</h2><ul>" + "".join(f"<li>{s}</li>" for s in A["sentences"]) + "</ul>")
    sel = (summary.get("orchestrated") or {}).get("selective")
    if sel:
        ec, fa = sel["errors_caught"], sel["false_alarms"]
        h.append(f"<p>The <b>needs-a-human flag</b> caught {ec['k']} of {ec['n']} wrong final answers, and sent "
                 f"{fa['k']} of {fa['n']} correct answers to a human unnecessarily.</p>")

    for arm, steps in A["steps"].items():
        h.append(f"<h2>2. Reading mistakes per step – {ARM_LABEL[arm]}</h2><table><tr><th>Step</th>"
                 "<th>Runs</th><th>Runs fully right</th><th>Mistake</th><th>Runs with it</th></tr>")
        for st, d in steps.items():
            ok = summary.get(arm, {}).get("steps", {}).get(st, {}).get("accuracy", {})
            errs = d["errors"].most_common() or [("none", 0)]
            for i, (e, k) in enumerate(errs):
                lead = (f"<td rowspan={len(errs)}>{st}</td><td rowspan={len(errs)}>{d['n']}</td>"
                        f"<td rowspan={len(errs)}>{_pct(ok.get('k', 0), ok.get('n', 0))}</td>") if i == 0 else ""
                h.append(f"<tr>{lead}<td>{html.escape(e)}</td><td>{k} ({_pct(k, d['n'])})</td></tr>")
        h.append("</table>")
        h.append("<h3>Share of runs with a mistake, by kind of report</h3><p class=note>A step that fails much "
                 "more on one kind of report shows what the model does not understand.</p>")
        for st, d in steps.items():
            rows = ""
            for (fk, fv), (bad, tot) in sorted(d["by_feature"].items()):
                rate = bad / tot if tot else 0
                rows += (f"<tr><td>{html.escape(fk)}</td><td>{html.escape(fv)}</td><td>{tot}</td>"
                         f"<td><div class=bar><span style='width:{rate * 100:.0f}%;background:#c0392b'></span></div>"
                         f"{rate:.0%}</td></tr>")
            h.append(f"<details><summary><b>{st}</b></summary><table><tr><th>Feature</th><th>Value</th>"
                     f"<th>Runs</th><th>With a mistake</th></tr>{rows}</table></details>")

    h.append("<h2>3. Confused final answers</h2>")
    for arm, conf in A["confusions"].items():
        rows = "".join(f"<tr><td>{task.FIELD_LABEL.get(f, f)}</td><td>{html.escape(str(t))}</td>"
                       f"<td>{html.escape(str(p))}</td><td>{k}</td></tr>" for (f, t, p), k in conf.most_common(8))
        h.append(f"<h4>{ARM_LABEL.get(arm, arm)}</h4>" + (
            f"<table><tr><th>Field</th><th>Right answer</th><th>Model said</th><th>Cases</th></tr>{rows}</table>"
            if rows else "<p>No mistakes.</p>"))

    for arm, sc in A["selfcheck"].items():
        if arm != "orchestrated":
            continue
        rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{sc['first'][k]}</td><td>{sc['last'].get(k, 0)}</td></tr>"
                       for k in sorted(set(sc["first"]) | set(sc["last"])))
        h.append("<h2>4. What the self-checks caught (no answer key needed)</h2><p class=note>These signals exist "
                 "on real reports too. They are what the private feedback loop sends to the cloud, as counts only."
                 f"</p><table><tr><th>Step: problem</th><th>First try</th><th>After retries</th></tr>{rows}</table>"
                 "<p>Steps asked again: " + ", ".join(f"{s} {n}×" for s, n in sc["retried"].items()) + "</p>")

    h.append("<h2>5. Examples</h2><p class=note>Highlighted: the text the model quoted as its evidence.</p>")
    for (st, e), exs in sorted(A["examples"].items()):
        h.append(f"<h3>{st}: {html.escape(e)}</h3>")
        for x in exs:
            h.append(f"<div class=ex><b>{x['case']}</b> (run {x['run']})"
                     + (f" – self-check: {', '.join(x['issues'])}" if x["issues"] else " – passed the self-checks")
                     + f"<div class=cols><pre>{x['report_html']}</pre><div><h5>Expected</h5><pre>"
                     f"{html.escape(json.dumps(x['expected'], indent=1, ensure_ascii=False))}</pre><h5>Model gave</h5>"
                     f"<pre>{html.escape(json.dumps(x['got'], indent=1, ensure_ascii=False))}</pre></div></div></div>")

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Where the local model fails – {task.TITLE}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1150px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.45}}
table{{border-collapse:collapse;margin:.5rem 0 1.2rem}} td,th{{border:1px solid #ddd;padding:.3rem .55rem;text-align:left;vertical-align:top}}
.bar{{background:#eee;width:120px;height:9px;display:inline-block;margin-right:.4rem}} .bar span{{display:block;height:9px}}
mark{{background:#ffe08a}} pre{{white-space:pre-wrap;font-size:.78rem;margin:0}} .note{{color:#666;font-size:.9rem}}
.ex{{border:1px solid #ddd;padding:.6rem;margin:.6rem 0}} .cols{{display:grid;grid-template-columns:3fr 2fr;gap:1rem;margin-top:.4rem}}
h5{{margin:.3rem 0}}
</style></head><body>
<h1>Where the local model fails – {task.TITLE}</h1>
<p class=note>{len(cases)} made-up reports. Built from <code>raw.jsonl</code> in this folder. Report text stays on this computer.</p>
{''.join(h)}</body></html>"""
    (out_dir / "failure_report.html").write_text(page, encoding="utf-8")


def load_run(out_dir: Path):
    meta = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    task = tasks.load(meta["meta"]["task"])
    cases = P.load_cases(meta["meta"]["split"], task)
    ids = set()
    runs_by_arm = defaultdict(lambda: defaultdict(list))
    for line in (out_dir / "raw.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        runs_by_arm[r["arm"]][r["case"]].append(r)
        ids.add(r["case"])
    cases = [c for c in cases if c["id"] in ids]
    final_by_arm = {arm: {cid: P.decide(task, rs) for cid, rs in by.items()} for arm, by in runs_by_arm.items()}
    return task, cases, runs_by_arm, final_by_arm, meta["summary"]


if __name__ == "__main__":
    d = Path(sys.argv[1])
    write(d, *load_run(d))
    print(f"wrote {d / 'failure_report.html'}")
