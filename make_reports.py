"""Generate made-up lab reports with a known correct KDIGO answer.

Writes data/dev.jsonl (practice set: the cloud model may see it) and
data/test.jsonl (held-out set: plays the role of private patient data; only
the local model ever reads it).

Every case stores the report text, the structured values used to write it
(the per-step answer key), and the final classification from kdigo_rules.
No real patient data is used anywhere.

    python make_reports.py --dev 30 --test 50 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

import kdigo_rules as K

FIRST = {"female": ["Anna", "Maria", "Ingrid", "Sofia", "Hanne", "Karin", "Lena", "Birgit", "Eva", "Ida"],
         "male": ["Lars", "Peter", "Jens", "Erik", "Ole", "Mikkel", "Henrik", "Thomas", "Niels", "Søren"]}
LAST = ["Jensen", "Nielsen", "Hansen", "Pedersen", "Andersen", "Larsen", "Berg", "Holm",
        "Lund", "Dahl", "Moller", "Krag", "Vestergaard", "Bech", "Juhl"]

G_RANGES = {"G1": (93, 118), "G2": (63, 87), "G3a": (47, 57), "G3b": (32, 43), "G4": (17, 28), "G5": (7, 13)}
# ACR ranges in mg/mmol, kept away from the thresholds (3 and 30)
A_RANGES_MGMMOL = {"A1": (0.4, 2.4), "A2": (4.5, 25.0), "A3": (38.0, 160.0)}


def fmt_date(d: date, style: str) -> str:
    if style == "iso":
        return d.isoformat()
    if style == "dot":
        return d.strftime("%d.%m.%Y")
    return f"{d.day} {d.strftime('%b %Y')}"


def pick_targets(rng: random.Random) -> tuple[str, str, str]:
    """Choose the final answer first so the test set covers every class."""
    status = rng.choices(["CKD", "possible", "none"], weights=[5, 3, 2])[0]
    if status == "none":
        return rng.choice(["G1", "G2"]), "A1", status
    while True:
        g = rng.choices(K.G_ORDER, weights=[1, 2, 3, 3, 2, 1])[0]
        a = rng.choices(K.A_ORDER, weights=[3, 3, 2])[0]
        if K.G_ORDER.index(g) >= 2 or a != "A1":
            return g, a, status


def make_case(rng: random.Random, idx: int) -> dict:
    sex = rng.choice(["female", "male"])
    g, a, status = pick_targets(rng)
    # eGFR >= 90 is not realistic in old age, so G1 cases are younger
    age = rng.randint(28, 60) if g == "G1" else rng.randint(40, 88)
    report_day = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    latest = report_day - timedelta(days=rng.randint(1, 6))

    def creat_for(gcat: str, day: date) -> dict:
        if gcat == "G1" and age > 60:
            gcat = "G2"
        lo, hi = G_RANGES[gcat]
        target = rng.uniform(lo, hi)
        age_then = age - (latest - day).days / 365.25
        mgdl = K.creat_for_egfr(target, age_then, sex)
        return {"date": day, "mgdl": mgdl}

    def acr_for(acat: str, day: date) -> dict:
        return {"date": day, "mgmmol": rng.uniform(*A_RANGES_MGMMOL[acat])}

    creats = [creat_for(g, latest)]
    acrs = [acr_for(a, latest)]

    # history, built so that the chronicity answer comes out as intended
    if status == "CKD":
        back = latest - timedelta(days=rng.randint(100, 500))
        # earlier abnormality in the same marker that is abnormal now
        if K.G_ORDER.index(g) >= 2 and (a == "A1" or rng.random() < 0.5):
            creats.append(creat_for(rng.choice(["G3a", "G3b"]) if g in ("G3a", "G3b") else g, back))
        else:
            acrs.append(acr_for(a, back))
    elif status == "possible":
        kind = rng.choice(["no_history", "normal_before", "too_recent"])
        if kind == "normal_before":
            back = latest - timedelta(days=rng.randint(120, 600))
            creats.append(creat_for(rng.choice(["G1", "G2"]), back))
            acrs.append(acr_for("A1", back))
        elif kind == "too_recent":  # abnormal before, but less than 3 months ago
            back = latest - timedelta(days=rng.randint(25, 70))
            if K.G_ORDER.index(g) >= 2:
                creats.append(creat_for(g, back))
            else:
                acrs.append(acr_for(a, back))
    else:  # no CKD now; sometimes an old abnormal value as a trap
        if rng.random() < 0.5:
            back = latest - timedelta(days=rng.randint(150, 700))
            creats.append(creat_for(rng.choice(["G3a", "G2"]), back))

    # how values are written
    c_unit = "umol/L" if rng.random() < 0.6 else "mg/dL"
    acr_style = rng.choices(["mg/mmol", "mg/g", "parts"], weights=[4, 3, 2])[0]
    date_style = rng.choice(["iso", "dot", "long"])
    template = rng.choice(["table", "letter", "portal", "discharge"])

    c_rows = []
    for c in creats:
        v = round(c["mgdl"] * K.CREAT_UMOL_PER_MGDL) if c_unit == "umol/L" else round(c["mgdl"], 2)
        c_rows.append({"date": c["date"], "value": v, "unit": c_unit})
    parts_in_mmol = rng.random() < 0.5
    a_rows = []
    for x in acrs:
        if acr_style == "mg/mmol":
            a_rows.append({"date": x["date"], "acr": round(x["mgmmol"], 1), "unit": "mg/mmol", "shown": "acr"})
        elif acr_style == "mg/g":
            a_rows.append({"date": x["date"], "acr": round(x["mgmmol"] * K.ACR_MGG_PER_MGMMOL), "unit": "mg/g", "shown": "acr"})
        else:
            ucr_mmol = round(rng.uniform(4.0, 16.0), 1)
            alb = round(x["mgmmol"] * ucr_mmol, 1)
            if parts_in_mmol:
                acr, unit = K.acr_from_parts(alb, ucr_mmol, "mmol/L")
                a_rows.append({"date": x["date"], "acr": acr, "unit": unit, "shown": "parts",
                               "alb": alb, "ucr": ucr_mmol, "ucr_unit": "mmol/L"})
            else:
                ucr_mgdl = round(ucr_mmol * 11.31, 1)
                acr, unit = K.acr_from_parts(alb, ucr_mgdl, "mg/dL")
                a_rows.append({"date": x["date"], "acr": acr, "unit": unit, "shown": "parts",
                               "alb": alb, "ucr": ucr_mgdl, "ucr_unit": "mg/dL"})

    truth = K.classify(age, sex,
                       [{k: r[k] for k in ("date", "value", "unit")} for r in c_rows],
                       [{k: r[k] for k in ("date", "acr", "unit")} for r in a_rows])

    name = f"{rng.choice(FIRST[sex])} {rng.choice(LAST)}"
    text = render(rng, template, date_style, name, age, sex, report_day, c_rows, a_rows,
                  egfr_shown=truth["egfr"] if rng.random() < 0.5 else None)

    return {
        "id": f"case{idx:03d}",
        "report": text,
        "steps_truth": {
            "patient": {"age": age, "sex": sex},
            "creatinine": [{"date": r["date"].isoformat(), "value": r["value"], "unit": r["unit"]} for r in c_rows],
            "albuminuria": [{"date": r["date"].isoformat(), "acr": round(r["acr"], 2), "unit": r["unit"]} for r in a_rows],
        },
        "truth": truth,
        "meta": {"template": template, "creat_unit": c_unit, "acr_style": acr_style, "date_style": date_style},
    }


def distractors(rng: random.Random) -> list[tuple[str, str, str]]:
    pool = [
        ("Sodium", f"{rng.randint(134, 144)}", "mmol/L"),
        ("Potassium", f"{rng.uniform(3.6, 5.6):.1f}", "mmol/L"),
        ("Haemoglobin", f"{rng.uniform(10.5, 15.5):.1f}", "g/dL"),
        ("HbA1c", f"{rng.randint(36, 70)}", "mmol/mol"),
        ("LDL cholesterol", f"{rng.uniform(1.8, 4.6):.1f}", "mmol/L"),
        ("Urea", f"{rng.uniform(4.0, 18.0):.1f}", "mmol/L"),
        ("Albumin (serum)", f"{rng.randint(32, 46)}", "g/L"),
        ("CRP", f"{rng.randint(1, 30)}", "mg/L"),
        ("TSH", f"{rng.uniform(0.6, 4.2):.2f}", "mIU/L"),
        ("Urine dipstick protein", rng.choice(["negative", "trace", "+", "++"]), ""),
    ]
    rng.shuffle(pool)
    return pool[: rng.randint(3, 6)]


def render(rng, template, ds, name, age, sex, report_day, c_rows, a_rows, egfr_shown) -> str:
    d = lambda x: fmt_date(x, ds)
    cu = "µmol/L" if c_rows[0]["unit"] == "umol/L" else "mg/dL"
    latest_c = max(c_rows, key=lambda r: r["date"])
    newest_first = rng.random() < 0.5
    c_sorted = sorted(c_rows, key=lambda r: r["date"], reverse=newest_first)
    a_sorted = sorted(a_rows, key=lambda r: r["date"], reverse=newest_first)
    extra = distractors(rng)

    def acr_lines(fmt_row):
        out = []
        for r in a_sorted:
            if r["shown"] == "acr":
                out.append(fmt_row(d(r["date"]), "Urine albumin/creatinine ratio (ACR)", f"{r['acr']}", r["unit"]))
            else:
                out.append(fmt_row(d(r["date"]), "Urine albumin", f"{r['alb']}", "mg/L"))
                out.append(fmt_row(d(r["date"]), "Urine creatinine", f"{r['ucr']}", r["ucr_unit"]))
        return out

    sex_word = "F" if sex == "female" else "M"
    if template == "table":
        row = lambda dt, test, val, unit: f"{dt:<12} {test:<40} {val:>8} {unit}"
        lines = [f"LABORATORY REPORT          Printed: {d(report_day)}",
                 f"Patient: {name}   Sex: {sex_word}   Age: {age} y", "",
                 f"{'Date':<12} {'Test':<40} {'Result':>8} Unit", "-" * 70]
        for r in c_sorted:
            lines.append(row(d(r["date"]), "Creatinine (serum)", f"{r['value']}", cu))
            if egfr_shown and r is latest_c:
                lines.append(row(d(r["date"]), "eGFR (CKD-EPI 2021)", f"{egfr_shown}", "mL/min/1.73m²"))
        lines += acr_lines(row)
        for t, v, u in extra:
            lines.append(row(d(latest_c["date"]), t, v, u))
        return "\n".join(lines)

    if template == "portal":
        lines = [f"MyHealth portal export – {name} ({sex}, {age})", f"Exported {d(report_day)}", ""]
        for t, v, u in extra[:2]:
            lines.append(f"{t}: {v} {u}  (ref: see lab)")
        for r in c_sorted:
            flag = "H" if (r["value"] > (90 if cu.startswith("µ") else 1.02)) else ""
            lines.append(f"[{d(r['date'])}] Creatinine | {r['value']} {cu} | {flag}")
        if egfr_shown:
            lines.append(f"[{d(latest_c['date'])}] eGFR | {egfr_shown} mL/min/1.73m² |")
        lines += acr_lines(lambda dt, test, val, unit: f"[{dt}] {test} | {val} {unit} |")
        for t, v, u in extra[2:]:
            lines.append(f"[{d(latest_c['date'])}] {t} | {v} {u} |")
        return "\n".join(lines)

    # prose templates
    pron = "She" if sex == "female" else "He"
    parts = []
    for r in c_sorted:
        parts.append(f"serum creatinine was {r['value']} {cu} on {d(r['date'])}")
    c_text = "; ".join(parts)
    a_parts = []
    for r in a_sorted:
        if r["shown"] == "acr":
            a_parts.append(f"urine ACR {r['acr']} {r['unit']} ({d(r['date'])})")
        else:
            a_parts.append(f"urine albumin {r['alb']} mg/L with urine creatinine {r['ucr']} {r['ucr_unit']} ({d(r['date'])})")
    a_text = ", and ".join(a_parts)
    ex_text = ", ".join(f"{t.lower()} {v} {u}".strip() for t, v, u in extra)
    egfr_text = f" The lab reported an eGFR of {egfr_shown} mL/min/1.73m² with the latest sample." if egfr_shown else ""
    if template == "letter":
        return (f"Dear colleague,\n\nRe: {name}, {age}-year-old {'woman' if sex == 'female' else 'man'}, "
                f"letter dated {d(report_day)}.\n\n{pron} was seen for a routine review of hypertension. "
                f"Recent bloods: {c_text}.{egfr_text} Urine testing showed {a_text}. "
                f"Other results: {ex_text}.\n\nPlease review kidney function at your discretion.\n\nKind regards,\nDr. Example")
    return (f"DISCHARGE SUMMARY ({d(report_day)})\nPatient: {name}, {sex_word}, {age} years\n\n"
            f"Admitted with a chest infection, treated with oral antibiotics. Labs during and before admission: "
            f"{c_text}.{egfr_text} Urine: {a_text}. Also: {ex_text}.\n"
            f"Plan: GP follow-up of kidney function.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=30)
    ap.add_argument("--test", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    for split, n, start in (("dev", args.dev, 0), ("test", args.test, 500)):
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps(make_case(rng, start + i), ensure_ascii=False) + "\n")
        print(f"wrote {n} cases to data/{split}.jsonl")


if __name__ == "__main__":
    main()
