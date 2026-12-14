"""Write a self-contained results page (no internet needed to view it)."""
from __future__ import annotations

import html
from pathlib import Path

import pipeline as P

LABEL = {"local_only": "Local model alone", "local_guideline": "Local model + full guideline",
         "orchestrated": "Local model + cloud-written steps"}
FIELD_LABEL = {"acc_full_staging": "Full staging (G + A + CKD status)", "acc_g_category": "GFR category (G)",
               "acc_a_category": "Albuminuria category (A)", "acc_ckd_status": "CKD status (3-month rule)",
               "acc_risk": "Risk (heat map)"}


def _pct(x):
    return "–" if x is None else f"{x:.0%}"


def write(out_dir: Path, cases, final, summary, meta):
    arms = list(final)
    rows = ""
    for key, label in FIELD_LABEL.items():
        cells = ""
        for arm in arms:
            v = summary[arm][key] or 0
            cells += (f'<td><div class="bar"><span style="width:{v * 100:.0f}%"></span></div>'
                      f'<b>{_pct(summary[arm][key])}</b></td>')
        rows += f"<tr><th>{label}</th>{cells}</tr>"

    conf = ""
    for f, order in (("g_category", P.K.G_ORDER), ("ckd_status", P.K.STATUS_ORDER)):
        for arm in arms:
            m = summary[arm][f"confusion_{f}"]
            cols = order + [None]
            t = "<tr><th>truth \\ answer</th>" + "".join(f"<th>{c or 'none'}</th>" for c in cols) + "</tr>"
            for tr in order:
                t += f"<tr><th>{tr}</th>" + "".join(
                    f'<td class="{"diag" if c == tr else ""}">{m.get(tr, {}).get(c, 0) or ""}</td>' for c in cols) + "</tr>"
            conf += f'<div class="cm"><h4>{LABEL[arm]} – {f}</h4><table>{t}</table></div>'

    detail = ""
    for c in cases:
        tr = c["truth"]
        cells = ""
        for arm in arms:
            p = final[arm][c["id"]]
            ok = all(p[f] == tr[f] for f in ("g_category", "a_category", "ckd_status"))
            cells += f'<td class="{"ok" if ok else "bad"}">{p["g_category"]} {p["a_category"]}<br>{p["ckd_status"]}</td>'
        detail += (f'<tr><td><details><summary>{c["id"]}</summary><pre>{html.escape(c["report"])}</pre></details></td>'
                   f'<td>{tr["g_category"]} {tr["a_category"]} (eGFR {tr["egfr"]})<br>{tr["ckd_status"]}</td>{cells}</tr>')

    head = "".join(f"<th>{LABEL[a]}</th>" for a in arms)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>KDIGO demo results</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;margin:.5rem 0 1.5rem}} td,th{{border:1px solid #ddd;padding:.35rem .6rem;text-align:left;vertical-align:top}}
.bar{{background:#eee;width:140px;height:10px;display:inline-block;margin-right:.5rem}} .bar span{{display:block;height:10px;background:#3b6fb6}}
.ok{{background:#e8f5e9}} .bad{{background:#fdecea}} .diag{{background:#e3edf9;font-weight:bold}}
.cm{{display:inline-block;margin-right:1rem;vertical-align:top}} .cm table{{font-size:.8rem}} pre{{white-space:pre-wrap;font-size:.8rem}}
</style></head><body>
<h1>Cloud-guided local model: KDIGO kidney staging</h1>
<p>Local model <b>{html.escape(meta['model'])}</b>, {meta['n_cases']} made-up {meta['split']} reports,
majority vote of {meta['runs']} runs, step prompts <code>{html.escape(meta['prompts'])}</code>.
The reports never left this computer; the cloud model only saw the guideline and separate practice cases.</p>
<h2>Accuracy</h2><table><tr><th></th>{head}</tr>{rows}</table>
<h2>Where the errors are</h2>{conf}
<h2>Every case</h2><table><tr><th>Report</th><th>Correct answer</th>{head}</tr>{detail}</table>
</body></html>"""
    (out_dir / "results.html").write_text(page, encoding="utf-8")
