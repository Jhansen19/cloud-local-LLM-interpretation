"""Write a self-contained results page (no internet needed to view it)."""
from __future__ import annotations

import html
from pathlib import Path

LABEL = {"local_only": "Local model alone", "local_guideline": "Local model + full guideline",
         "orchestrated": "Local model + cloud-written steps + safety checks",
         "orchestrated_plain": "Local model + cloud-written steps (no checks)"}


def _p(x):
    return "–" if x is None else f"{x:.0%}"


def _ci(d):
    if not d or d.get("value") is None:
        return "–"
    return f"<b>{d['value']:.0%}</b> <span class=ci>({d['ci_low']:.0%}–{d['ci_high']:.0%}; {d['k']}/{d['n']})</span>"


def _bar(v):
    return f'<div class="bar"><span style="width:{(v or 0) * 100:.0f}%"></span></div>'


def write(out_dir: Path, task, cases, final, summary, meta):
    arms = list(final)
    head = "<tr><th></th>" + "".join(f"<th>{LABEL.get(a, a)}</th>" for a in arms) + "</tr>"

    def row(label, fn):
        return f"<tr><th>{label}</th>" + "".join(f"<td>{fn(summary[a])}</td>" for a in arms) + "</tr>"

    acc = row("Full answer (" + " + ".join(task.FIELD_LABEL[f] for f in task.FULL_FIELDS) + ")",
              lambda s: _bar(s["full"]["value"]) + _ci(s["full"]))
    for f in task.FIELDS:
        acc += row(task.FIELD_LABEL[f], lambda s, f=f: _bar(s["fields"][f]["accuracy"]["value"]) + _ci(s["fields"][f]["accuracy"]))
    for f in task.FIELDS:
        acc += row(f"Cohen's kappa, {task.FIELD_LABEL[f]}",
                   lambda s, f=f: "–" if s["fields"][f]["kappa"] is None else f"{s['fields'][f]['kappa']:.2f}")
    for f in task.FIELDS:
        acc += row(f"Macro F1, {task.FIELD_LABEL[f]}",
                   lambda s, f=f: "–" if s["fields"][f]["macro_f1"] is None else f"{s['fields'][f]['macro_f1']:.2f}")
    acc += row("No usable answer (cases)", lambda s: s["no_answer"])

    safe = row("Answered without a human (coverage)", lambda s: _ci(s["selective"]["coverage"]))
    safe += row("Right, among those answered without a human", lambda s: _ci(s["selective"]["accuracy_auto"]))
    safe += row("Wrong answers caught by the flag", lambda s: _ci(s["selective"]["errors_caught"]))
    safe += row("Right answers flagged anyway (false alarms)", lambda s: _ci(s["selective"]["false_alarms"]))
    safe += row("All runs gave the same answer", lambda s: _ci(s["consistency"]["all_runs_identical"]))
    safe += row("Why flagged", lambda s: "<br>".join(f"{html.escape(k)}: {v}" for k, v in s["selective"]["reasons"].items()) or "–")

    clin = ""
    for i, b in enumerate(task.BINARY):
        clin += f"<tr><th colspan={len(arms) + 1} class=sub>{html.escape(b['name'])}</th></tr>"
        for key, lab in (("sensitivity", "Sensitivity (recall)"), ("specificity", "Specificity"),
                         ("ppv", "Precision (PPV)"), ("npv", "Negative predictive value")):
            clin += row(lab, lambda s, i=i, key=key: _ci(s["binary"][i][key]))

    per_class = ""
    for f, order in task.FIELDS.items():
        t = "<tr><th>Class</th>" + "".join(f"<th colspan=4>{LABEL.get(a, a)}</th>" for a in arms) + "</tr><tr><th></th>" + \
            "<th>n</th><th>Precision</th><th>Recall</th><th>F1</th>" * len(arms) + "</tr>"
        for c in order:
            t += f"<tr><th>{html.escape(c)}</th>"
            for a in arms:
                pc = summary[a]["fields"][f]["per_class"][c]
                t += f"<td>{pc['support']}</td><td>{_p(pc['precision'])}</td><td>{_p(pc['recall'])}</td><td>{_p(pc['f1'])}</td>"
            t += "</tr>"
        per_class += f"<h4>{task.FIELD_LABEL[f]}</h4><table class=small>{t}</table>"

    steps = ""
    step_arms = [a for a in arms if summary[a].get("steps")]
    if step_arms:
        steps = "<table><tr><th>Step</th>" + "".join(f"<th>{LABEL.get(a, a)}</th>" for a in step_arms) + "</tr>"
        for st in task.STEPS:
            steps += f"<tr><th>{st}</th>" + "".join(
                f"<td>{_ci(summary[a]['steps'].get(st, {}).get('accuracy'))}"
                + (f"<br><span class=ci>asked again {summary[a]['steps'][st]['retried']}×, "
                   f"{summary[a]['steps'][st]['fixed_by_retry']} passed the checks after</span>"
                   if summary[a]["steps"].get(st, {}).get("retried") else "") + "</td>" for a in step_arms) + "</tr>"
        steps += "</table>"

    conf = ""
    for f in task.FULL_FIELDS:
        order = task.FIELDS[f]
        for a in arms:
            m = summary[a]["fields"][f]["confusion"]
            cols = order + [None]
            t = "<tr><th>truth \\ answer</th>" + "".join(f"<th>{html.escape(c or 'none')}</th>" for c in cols) + "</tr>"
            for tr in order:
                t += f"<tr><th>{html.escape(tr)}</th>" + "".join(
                    f'<td class="{"diag" if c == tr else ""}">{m.get(tr, {}).get(c, 0) or ""}</td>' for c in cols) + "</tr>"
            conf += f'<div class="cm"><h4>{LABEL.get(a, a)} – {task.FIELD_LABEL[f]}</h4><table>{t}</table></div>'

    detail = ""
    for c in cases:
        tr = c["truth"]
        cells = ""
        for a in arms:
            p = final[a][c["id"]]
            ok = all(p.get(f) == tr[f] for f in task.FULL_FIELDS)
            flag = (f"<br><span class=flag>⚑ human review: {html.escape('; '.join(p['reasons']))}</span>"
                    if p.get("review") else "")
            cells += (f'<td class="{"ok" if ok else "bad"}">' + "<br>".join(html.escape(str(p.get(f))) for f in task.FULL_FIELDS)
                      + f"<br><span class=ci>agreement {p.get('agreement', 0):.0%}</span>{flag}</td>")
        detail += (f'<tr><td><details><summary>{c["id"]}</summary><pre>{html.escape(c["report"])}</pre></details></td>'
                   f'<td>' + "<br>".join(html.escape(str(tr[f])) for f in task.FULL_FIELDS) + f'</td>{cells}</tr>')

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(task.TITLE)} – results</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.4}}
table{{border-collapse:collapse;margin:.5rem 0 1.5rem}} td,th{{border:1px solid #ddd;padding:.35rem .6rem;text-align:left;vertical-align:top}}
.small{{font-size:.8rem}} .sub{{background:#f4f6f9}} .ci{{color:#666;font-size:.8rem}} .flag{{color:#a35200;font-size:.8rem}}
.bar{{background:#eee;width:120px;height:10px;display:inline-block;margin-right:.5rem}} .bar span{{display:block;height:10px;background:#3b6fb6}}
.ok{{background:#e8f5e9}} .bad{{background:#fdecea}} .diag{{background:#e3edf9;font-weight:bold}}
.cm{{display:inline-block;margin-right:1rem;vertical-align:top}} .cm table{{font-size:.75rem}} pre{{white-space:pre-wrap;font-size:.8rem}}
.note{{color:#555}}
</style></head><body>
<h1>Cloud-guided local model: {html.escape(task.TITLE)}</h1>
<p>Local model <b>{html.escape(meta['model'])}</b>, {meta['n_cases']} made-up {meta['split']} reports,
majority vote of {meta['runs']} runs, step prompts <code>{html.escape(meta['prompts'])}</code>.
The reports never left this computer; the cloud model only saw the guideline and separate practice cases.
<a href="failure_report.html">Where the local model fails →</a></p>
<p class=note>Percentages with a 95% confidence interval (Wilson) and the count. A missing answer counts as wrong.</p>
<h2>Accuracy and agreement</h2><table>{head}{acc}</table>
<h2>Safety: the needs-a-human flag</h2>
<p class=note>A case goes to a human when the {meta['runs']} runs disagree (fewer than {meta['min_agreement']:.0%} give the same
answer), when there is no usable answer, or when a self-check still fails after retries. None of this uses the answer key.</p>
<table>{head}{safe}</table>
<h2>Clinical yes/no questions</h2><table>{head}{clin}</table>
<h2>Reading steps (cloud-guided versions)</h2>{steps or '<p>Not run.</p>'}
<details><summary><b>Precision, recall and F1 per class</b></summary>{per_class}</details>
<details><summary><b>Confusion tables</b></summary>{conf}</details>
<h2>Every case</h2><table><tr><th>Report</th><th>Correct answer</th>{''.join(f'<th>{LABEL.get(a, a)}</th>' for a in arms)}</tr>{detail}</table>
</body></html>"""
    (out_dir / "results.html").write_text(page, encoding="utf-8")
