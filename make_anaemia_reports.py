"""Generate made-up blood-count reports with a known correct WHO anaemia answer.

Writes data/anaemia/dev.jsonl (practice set, the cloud model may see it) and
data/anaemia/test.jsonl (held-out, plays the role of private data).
No real patient data is used.

    python make_anaemia_reports.py --dev 30 --test 50 --seed 11
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

import anaemia_rules as R
from make_reports import FIRST, LAST, fmt_date

# how often each group is drawn
GROUP_WEIGHTS = {
    "child 6-23 months": 1, "child 24-59 months": 1, "child 5-11 years": 1, "child 12-14 years": 1,
    "non-pregnant woman 15+ years": 3, "man 15+ years": 3,
    "pregnant, first trimester": 1, "pregnant, second trimester": 2, "pregnant, third trimester": 1,
}
MARGIN = 2.5  # g/L kept away from every cut-off, so rounding never decides the answer


def hb_for(rng, group: str, sev: str) -> float:
    none_at, mild_at, mod_at = R.THRESHOLDS[group]
    lo, hi = {"no anaemia": (none_at, none_at + 35), "mild": (mild_at, none_at),
              "moderate": (mod_at, mild_at), "severe": (mod_at - 25, mod_at)}[sev]
    return rng.uniform(lo + MARGIN, hi - MARGIN)


def patient_for(rng, group: str) -> dict:
    sex = rng.choice(["female", "male"])
    preg, weeks = False, None
    if group == "child 6-23 months":
        age, unit = rng.randint(6, 23), "months"
    elif group == "child 24-59 months":
        age, unit = rng.randint(24, 59), "months"
    elif group == "child 5-11 years":
        age, unit = rng.randint(5, 11), "years"
    elif group == "child 12-14 years":
        age, unit = rng.randint(12, 14), "years"
    elif group.startswith("pregnant"):
        sex, preg, age, unit = "female", True, rng.randint(19, 42), "years"
        weeks = {"first": rng.randint(7, 12), "second": rng.randint(15, 26), "third": rng.randint(29, 39)}[group.split()[1].rstrip(",")]
    else:
        sex = "female" if group.startswith("non-pregnant") else "male"
        age, unit = rng.randint(15, 88), "years"
    return {"age_value": age, "age_unit": unit, "sex": sex, "pregnant": preg, "gestational_weeks": weeks}


def fmt_hb(gl: float, unit: str) -> float:
    if unit == "g/L":
        return round(gl)
    if unit == "g/dL":
        return round(gl / 10, 1)
    return round(gl / R.HB_GL_PER_MMOLL, 1)


def distractors(rng, hb_unit):
    pool = [("MCV", f"{rng.randint(68, 99)}", "fL"),
            ("MCHC", f"{rng.randint(300, 355)}", "g/L"),
            ("Haematocrit", f"{rng.uniform(0.26, 0.47):.2f}", "L/L"),
            ("Ferritin", f"{rng.randint(4, 220)}", "µg/L"),
            ("Platelets", f"{rng.randint(150, 420)}", "x10^9/L"),
            ("White cell count", f"{rng.uniform(4.0, 11.5):.1f}", "x10^9/L"),
            ("HbA1c", f"{rng.randint(32, 64)}", "mmol/mol"),
            ("CRP", f"{rng.randint(1, 40)}", "mg/L")]
    rng.shuffle(pool)
    return pool[: rng.randint(3, 6)]


def make_case(rng: random.Random, idx: int) -> dict:
    group = rng.choices(list(GROUP_WEIGHTS), weights=list(GROUP_WEIGHTS.values()))[0]
    sev = rng.choices(R.SEVERITY_ORDER, weights=[3, 3, 2, 1])[0]
    pt = patient_for(rng, group)
    report_day = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    latest = report_day - timedelta(days=rng.randint(0, 5))
    unit = rng.choices(["g/L", "g/dL", "mmol/L"], weights=[4, 3, 2])[0]

    hbs = [{"date": latest, "value": fmt_hb(hb_for(rng, group, sev), unit), "unit": unit}]
    if rng.random() < 0.5:  # an older result, sometimes in a different band (a trap: only the latest counts)
        old_sev = rng.choice(R.SEVERITY_ORDER)
        hbs.append({"date": latest - timedelta(days=rng.randint(30, 400)),
                    "value": fmt_hb(hb_for(rng, group, old_sev), unit), "unit": unit})
    truth = R.classify(pt, hbs)
    assert truth["group"] == group and truth["severity"] == sev, (truth, group, sev)

    template = rng.choice(["table", "letter", "portal", "clinic note"])
    date_style = rng.choice(["iso", "dot", "long"])
    name = f"{rng.choice(FIRST[pt['sex']])} {rng.choice(LAST)}"
    text = render(rng, template, date_style, name, pt, report_day, hbs)
    return {
        "id": f"anaemia{idx:03d}",
        "report": text,
        "steps_truth": {"patient": pt,
                        "haemoglobin": [{"date": h["date"].isoformat(), "value": h["value"], "unit": h["unit"]}
                                        for h in hbs]},
        "truth": truth,
        "meta": {"template": template, "hb_unit": unit, "date_style": date_style},
    }


def render(rng, template, ds, name, pt, report_day, hbs) -> str:
    d = lambda x: fmt_date(x, ds)
    age_txt = f"{pt['age_value']} {pt['age_unit']}"
    sex_w = "F" if pt["sex"] == "female" else "M"
    preg_txt = ""
    if pt["pregnant"]:
        w = pt["gestational_weeks"]
        preg_txt = rng.choice([f"Pregnant, {w} weeks", f"Gestation: {w}+{rng.randint(0, 6)} weeks",
                               f"G{rng.randint(1, 3)}P{rng.randint(0, 2)}, {w} weeks gestation"])
    hb_sorted = sorted(hbs, key=lambda h: h["date"], reverse=rng.random() < 0.5)
    hb_name = rng.choice(["Haemoglobin", "Hemoglobin", "Hb", "Haemoglobin (Hb)"])
    extra = distractors(rng, hbs[0]["unit"])
    latest = max(h["date"] for h in hbs)

    if template == "table":
        row = lambda dt, t, v, u: f"{dt:<12} {t:<22} {v:>8} {u}"
        lines = [f"HAEMATOLOGY REPORT          Printed: {d(report_day)}",
                 f"Patient: {name}   Sex: {sex_w}   Age: {age_txt}" + (f"   {preg_txt}" if preg_txt else ""), "",
                 f"{'Date':<12} {'Test':<22} {'Result':>8} Unit", "-" * 56]
        for h in hb_sorted:
            lines.append(row(d(h["date"]), hb_name, f"{h['value']}", h["unit"]))
        for t, v, u in extra:
            lines.append(row(d(latest), t, v, u))
        return "\n".join(lines)
    if template == "portal":
        lines = [f"MyHealth portal export – {name} ({pt['sex']}, {age_txt})", f"Exported {d(report_day)}"]
        if preg_txt:
            lines.append(preg_txt)
        lines.append("")
        for t, v, u in extra[:2]:
            lines.append(f"[{d(latest)}] {t} | {v} {u} |")
        for h in hb_sorted:
            lines.append(f"[{d(h['date'])}] {hb_name} | {h['value']} {h['unit']} |")
        for t, v, u in extra[2:]:
            lines.append(f"[{d(latest)}] {t} | {v} {u} |")
        return "\n".join(lines)
    hb_text = "; ".join(f"{hb_name.lower() if hb_name != 'Hb' else 'Hb'} {h['value']} {h['unit']} on {d(h['date'])}"
                        for h in hb_sorted)
    ex = ", ".join(f"{t} {v} {u}" for t, v, u in extra)
    if pt["age_unit"] == "months" or pt["age_value"] < 15:
        who = f"{age_txt}-old {'girl' if pt['sex'] == 'female' else 'boy'}"
    else:
        who = f"{pt['age_value']}-year-old {'woman' if pt['sex'] == 'female' else 'man'}"
    if template == "letter":
        return (f"Dear colleague,\n\nRe: {name}, {who}, letter dated {d(report_day)}."
                + (f" {preg_txt}." if preg_txt else "")
                + f"\n\nSeen because of tiredness. Blood results: {hb_text}. Other results: {ex}.\n\n"
                  "Kind regards,\nDr. Example")
    return (f"CLINIC NOTE ({d(report_day)})\nPatient: {name}, {sex_w}, age {age_txt}"
            + (f"\n{preg_txt}" if preg_txt else "")
            + f"\n\nRoutine check. Full blood count: {hb_text}. Also: {ex}.\nPlan: review at next visit.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=30)
    ap.add_argument("--test", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    out = Path(__file__).parent / "data" / "anaemia"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for split, n, start in (("dev", args.dev, 0), ("test", args.test, 500)):
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps(make_case(rng, start + i), ensure_ascii=False) + "\n")
        print(f"wrote {n} cases to data/anaemia/{split}.jsonl")


if __name__ == "__main__":
    main()
