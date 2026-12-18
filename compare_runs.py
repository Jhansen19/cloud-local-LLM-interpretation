"""Before / after comparison of two evaluation runs (for the feedback loop).

    python compare_runs.py results/<before run> results/<after run>
    python compare_runs.py results/<before> results/<after> --round results/feedback_rounds/<task>_<time>
    python compare_runs.py ... --arm orchestrated --out results/compare_round1

Both runs must be on the same task and the same reports. Writes comparison.html
and comparison.json (into the after-run folder unless --out is given) and prints
the headline table.

The page shows, for one version of the pipeline (default: orchestrated):
  * accuracy, the human-review flag and consistency, before and after, with 95% CIs
  * per case: how many were fixed and how many were broken, with an exact McNemar test
    (are the changes more than chance on this number of reports?)
  * self-check failures per step, before and after
  * the feedback round: what was sent, practice accuracy per step, kept or rejected
  * the instructions side by side, with changes highlighted
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
from math import comb
from pathlib import Path

import tasks

HERE = Path(__file__).parent


def load_run(d: Path) -> dict:
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    final = {}
    with (d / "final.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            final[r["case"]] = r
    fb = d / "feedback.json"
    return {"dir": d, "meta": s["meta"], "summary": s["summary"], "final": final,
            "feedback": json.loads(fb.read_text(encoding="utf-8")) if fb.exists() else None}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b = fixed, c = broken."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def get(d, *path):
    for k in path:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def rows_for(task, s: dict) -> list[tuple[str, dict | float | int | None, bool]]:
    """(label, value, higher_is_better). Values are prop dicts or plain numbers."""
    r = [("All answers right (full)", s.get("full"), True)]
    for f in task.FIELDS:
        r.append((f"  {getattr(task, 'FIELD_LABEL', {}).get(f, f)}", get(s, "fields", f, "accuracy"), True))
    sel = s.get("selective", {})
    r += [("Answered without a human (coverage)", sel.get("coverage"), True),
          ("Right among those answered", sel.get("accuracy_auto"), True),
          ("Errors caught by the flag", sel.get("errors_caught"), True),
          ("Right answers flagged anyway (false alarms)", sel.get("false_alarms"), False),
          ("No usable answer (cases)", s.get("no_answer"), False),
          ("Mean agreement between runs", get(s, "consistency", "mean_agreement"), True),
          ("All runs identical", get(s, "consistency", "all_runs_identical"), True)]
    for st, d in (s.get("steps") or {}).items():
        r.append((f"Reading step '{st}' right", d.get("accuracy"), True))
        r.append((f"  step '{st}' needed a retry (runs)", d.get("retried"), False))
    for b in s.get("binary", []):
        r.append((f"{b['name']}: sensitivity", b.get("sensitivity"), True))
        r.append((f"{b['name']}: specificity", b.get("specificity"), True))
    return r


def val(x):
    if isinstance(x, dict):
        return x.get("value")
    return x


def fmt(x) -> str:
    if x is None:
        return "–"
    if isinstance(x, dict):
        v = x.get("value")
        if v is None:
            return "–"
        ci = ""
        if x.get("ci_low") is not None:
            ci = f" <span class=ci>({x['ci_low']:.0%}–{x['ci_high']:.0%}, {x['k']}/{x['n']})</span>"
        return f"{v:.0%}{ci}"
    if isinstance(x, float):
        return f"{x:.0%}" if x <= 1 else f"{x:.2f}"
    return str(x)


def change(a, b, higher_better: bool) -> tuple[str, str]:
    va, vb = val(a), val(b)
    if va is None or vb is None:
        return "–", ""
    d = vb - va
    if abs(d) < 1e-9:
        return "same", ""
    good = (d > 0) == higher_better
    is_pct = isinstance(a, dict) or (isinstance(va, float) and va <= 1 and vb <= 1)
    txt = f"{d * 100:+.0f} pts" if is_pct else f"{d:+g}"
    return txt, "good" if good else "bad"


def paired(task, before, after, arm):
    fixed, broken, both_ok, both_bad = [], [], 0, 0
    flag_on, flag_off = 0, 0
    for cid, rb in before["final"].items():
        ra = after["final"].get(cid)
        if ra is None or arm not in rb or arm not in ra:
            continue
        ok_b = all(rb["truth"][f] == rb[arm].get(f) for f in task.FULL_FIELDS)
        ok_a = all(ra["truth"][f] == ra[arm].get(f) for f in task.FULL_FIELDS)
        if ok_b and ok_a:
            both_ok += 1
        elif not ok_b and not ok_a:
            both_bad += 1
        elif ok_a:
            fixed.append(cid)
        else:
            broken.append(cid)
        fb, fa = bool(rb[arm].get("review")), bool(ra[arm].get("review"))
        flag_on += (not fb) and fa
        flag_off += fb and not fa
    return {"fixed": fixed, "broken": broken, "both_right": both_ok, "both_wrong": both_bad,
            "p_value": mcnemar_exact(len(fixed), len(broken)),
            "newly_flagged": flag_on, "no_longer_flagged": flag_off}


def issue_table(before_fb, after_fb) -> list[tuple[str, str, int, int, int, int]]:
    out = []
    if not before_fb or not after_fb:
        return out
    for st in sorted(set(before_fb["steps"]) | set(after_fb["steps"])):
        sb, sa = before_fb["steps"].get(st, {}), after_fb["steps"].get(st, {})
        codes = set(sb.get("issues_first_try", {})) | set(sa.get("issues_first_try", {})) | \
            set(sb.get("issues_after_retries", {})) | set(sa.get("issues_after_retries", {}))
        for code in sorted(codes):
            out.append((st, code, sb.get("issues_first_try", {}).get(code, 0),
                        sa.get("issues_first_try", {}).get(code, 0),
                        sb.get("issues_after_retries", {}).get(code, 0),
                        sa.get("issues_after_retries", {}).get(code, 0)))
    return out


def find_prompts(meta: dict) -> Path | None:
    name = meta.get("prompts")
    if not name:
        return None
    for p in (HERE / "prompts" / name, HERE / name):
        if p.exists():
            return p
    return None


def instructions(p: Path | None) -> dict:
    if p is None or not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: v["instructions"] for k, v in d.items() if isinstance(v, dict) and "instructions" in v}


def sentences(before, after, arm, pr, rows) -> list[str]:
    sb, sa = before["summary"][arm], after["summary"][arm]
    out = []
    fb_, fa_ = val(sb["full"]), val(sa["full"])
    if fb_ is not None and fa_ is not None:
        out.append(f"All answers right: {fb_:.0%} before, {fa_:.0%} after "
                   f"({len(pr['fixed'])} reports fixed, {len(pr['broken'])} broken).")
    if pr["fixed"] or pr["broken"]:
        if pr["p_value"] < 0.05:
            out.append(f"This change is unlikely to be chance (exact McNemar p = {pr['p_value']:.3f}).")
        else:
            out.append(f"On {sb['n']} reports this could still be chance (exact McNemar p = {pr['p_value']:.2f}); "
                       "test on more reports before relying on it.")
    else:
        out.append("No report changed from right to wrong or wrong to right.")
    cb, ca = val(get(sb, "selective", "coverage")), val(get(sa, "selective", "coverage"))
    if cb is not None and ca is not None:
        out.append(f"Answered without a human: {cb:.0%} before, {ca:.0%} after "
                   f"({pr['no_longer_flagged']} no longer flagged, {pr['newly_flagged']} newly flagged).")
    return out


def page(task, before, after, arm, pr, rows, issues, rnd, instr_b, instr_a) -> str:
    e = html.escape
    sb, sa = before["summary"][arm], after["summary"][arm]
    parts = [f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Before / after: {e(task.TITLE)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.4}}
table{{border-collapse:collapse;margin:.5rem 0 1.5rem}} td,th{{border:1px solid #ddd;padding:.3rem .6rem;text-align:left;vertical-align:top}}
th{{background:#f4f4f4}} .ci{{color:#777;font-size:.85em}} .good{{color:#176f2c;font-weight:600}} .bad{{color:#b3261e;font-weight:600}}
.note{{background:#fff8e1;border-left:4px solid #f0b400;padding:.6rem 1rem}} .summary li{{margin:.3rem 0}}
table.diff{{font-family:ui-monospace,monospace;font-size:.8em;width:100%}} .diff_add{{background:#d7f5dd}}
.diff_chg{{background:#fff3b0}} .diff_sub{{background:#fbd5d5}} td.diff_header{{color:#999}} code{{background:#f4f4f4;padding:0 .2rem}}
</style></head><body>
<h1>Before / after: {e(task.TITLE)}</h1>
<p>Version compared: <b>{e(arm)}</b>. Before: <code>{e(before['dir'].name)}</code> (instructions <code>{e(str(before['meta'].get('prompts')))}</code>).
After: <code>{e(after['dir'].name)}</code> (instructions <code>{e(str(after['meta'].get('prompts')))}</code>).
{sb['n']} reports, {e(str(before['meta'].get('runs')))} runs each, local model {e(str(before['meta'].get('model')))}.</p>
<h2>In short</h2><ul class=summary>"""]
    parts += [f"<li>{e(t)}</li>" for t in sentences(before, after, arm, pr, rows)]
    parts.append("</ul>")
    if before["meta"].get("split") == after["meta"].get("split") and rnd is not None:
        parts.append("<p class=note>The feedback counts came from a run on these same reports, so this is an "
                     "optimistic test. Only counts were used, never the reports, but for a fair result also test the "
                     "new instructions on reports the feedback never came from.</p>")

    parts.append("<h2>Results</h2><table><tr><th></th><th>Before</th><th>After</th><th>Change</th></tr>")
    for label, a, b, hb in rows:
        txt, cls = change(a, b, hb)
        parts.append(f"<tr><td>{e(label)}</td><td>{fmt(a)}</td><td>{fmt(b)}</td><td class='{cls}'>{e(txt)}</td></tr>")
    parts.append("</table>")

    parts.append(f"""<h2>Report by report</h2><table>
<tr><td>Right before and after</td><td>{pr['both_right']}</td></tr>
<tr><td>Wrong before, <b>right after</b> (fixed)</td><td class=good>{len(pr['fixed'])}</td></tr>
<tr><td>Right before, <b>wrong after</b> (broken)</td><td class=bad>{len(pr['broken'])}</td></tr>
<tr><td>Wrong before and after</td><td>{pr['both_wrong']}</td></tr>
<tr><td>Exact McNemar p-value (fixed vs broken)</td><td>{pr['p_value']:.3f}</td></tr></table>
<p>Fixed: {e(', '.join(pr['fixed']) or 'none')}<br>Broken: {e(', '.join(pr['broken']) or 'none')}</p>""")

    if issues:
        parts.append("<h2>Self-check failures (runs)</h2><table><tr><th>Step</th><th>Problem</th>"
                     "<th>First try: before</th><th>First try: after</th><th>After retries: before</th>"
                     "<th>After retries: after</th></tr>")
        for st, code, fb1, fa1, fb2, fa2 in issues:
            c1 = "good" if fa1 < fb1 else "bad" if fa1 > fb1 else ""
            c2 = "good" if fa2 < fb2 else "bad" if fa2 > fb2 else ""
            parts.append(f"<tr><td>{e(st)}</td><td>{e(code)}</td><td>{fb1}</td><td class='{c1}'>{fa1}</td>"
                         f"<td>{fb2}</td><td class='{c2}'>{fa2}</td></tr>")
        parts.append("</table>")

    if rnd is not None:
        parts.append(f"<h2>The feedback round</h2><p>Round record: <code>{e(str(rnd['dir']))}</code>, "
                     f"cloud model {e(str(rnd.get('cloud_model')))}, {e(str(rnd.get('time')))}, "
                     f"{e(str(rnd.get('n_practice')))} practice reports. What was sent to Claude is in "
                     "<code>feedback_sent.json</code> and <code>sent_to_claude/</code>.</p>"
                     "<table><tr><th>Step</th><th>Practice before</th><th>Practice after</th><th>Result</th></tr>")
        for st, d in rnd.get("steps", {}).items():
            if "practice_before" in d:
                res = "kept" if d.get("kept") else "rejected (did worse on practice)"
                parts.append(f"<tr><td>{e(st)}</td><td>{d['practice_before']:.0%}</td>"
                             f"<td>{d['practice_after']:.0%}</td><td>{e(res)}</td></tr>")
            else:
                parts.append(f"<tr><td>{e(st)}</td><td colspan=3>not changed: {e(d.get('reason', ''))}</td></tr>")
        parts.append("</table>")

    parts.append("<h2>Instructions</h2>")
    hd = difflib.HtmlDiff(wrapcolumn=80)
    for st in task.STEPS:
        a, b = instr_b.get(st), instr_a.get(st)
        if a is None or b is None:
            parts.append(f"<h3>{e(st)}</h3><p>Instructions file not found.</p>")
        elif a == b:
            parts.append(f"<h3>{e(st)}</h3><p>Unchanged.</p>")
        else:
            parts.append(f"<h3>{e(st)}</h3>" + hd.make_table(a.splitlines(), b.splitlines(), "before", "after",
                                                               context=False))
    parts.append("</body></html>")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--arm", default="orchestrated")
    ap.add_argument("--round", default="", help="results/feedback_rounds/<...> folder from orchestrate_cloud.py")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    before, after = load_run(Path(args.before)), load_run(Path(args.after))
    if before["meta"]["task"] != after["meta"]["task"]:
        raise SystemExit(f"different tasks: {before['meta']['task']} vs {after['meta']['task']}")
    for r in (before, after):
        if args.arm not in r["summary"]:
            raise SystemExit(f"{r['dir']} has no '{args.arm}' results (has: {', '.join(r['summary'])})")
    task = tasks.load(before["meta"]["task"])
    if set(before["final"]) != set(after["final"]):
        print("warning: the two runs are not on the same reports; only the shared ones are compared per report")

    rnd = None
    instr_b = instructions(find_prompts(before["meta"]))
    instr_a = instructions(find_prompts(after["meta"]))
    if args.round:
        rd = Path(args.round)
        rnd = json.loads((rd / "record.json").read_text(encoding="utf-8"))
        rnd["dir"] = rd
        instr_b = instructions(rd / "prompts_before.json") or instr_b
        instr_a = instructions(rd / "prompts_after.json") or instr_a

    rb, ra = rows_for(task, before["summary"][args.arm]), rows_for(task, after["summary"][args.arm])
    ra_d = {lab: v for lab, v, _ in ra}
    rows = [(lab, v, ra_d.get(lab), hb) for lab, v, hb in rb]
    rows += [(lab, None, v, hb) for lab, v, hb in ra if lab not in {r[0] for r in rb}]
    pr = paired(task, before, after, args.arm)
    issues = issue_table(before["feedback"], after["feedback"])

    out = Path(args.out) if args.out else after["dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.html").write_text(page(task, before, after, args.arm, pr, rows, issues, rnd,
                                              instr_b, instr_a), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(
        {"task": task.NAME, "arm": args.arm, "before": str(before["dir"]), "after": str(after["dir"]),
         "round": str(rnd["dir"]) if rnd else None,
         "rows": [{"metric": lab.strip(), "before": a, "after": b} for lab, a, b, _ in rows],
         "per_report": pr, "self_checks": [dict(zip(["step", "issue", "first_before", "first_after",
                                                     "final_before", "final_after"], t)) for t in issues]},
        indent=2, default=str), encoding="utf-8")

    print(f"{task.TITLE}: {args.arm}, before vs after")
    for lab, a, b, hb in rows[:12]:
        txt, _ = change(a, b, hb)
        txt = txt.replace("–", "-")
        sa = "-" if val(a) is None else (f"{val(a):.0%}" if isinstance(a, dict) or isinstance(val(a), float) else str(val(a)))
        sb = "-" if val(b) is None else (f"{val(b):.0%}" if isinstance(b, dict) or isinstance(val(b), float) else str(val(b)))
        print(f"  {lab.strip():<45}{sa:>8}{sb:>8}   {txt}")
    print(f"  fixed {len(pr['fixed'])}, broken {len(pr['broken'])}, exact McNemar p = {pr['p_value']:.3f}")
    print(f"\nComparison page: {out / 'comparison.html'}")


if __name__ == "__main__":
    main()
