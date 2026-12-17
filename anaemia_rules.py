"""WHO 2024 haemoglobin cut-offs for anaemia, written as plain code.

This is the answer key for the anaemia task and its combining rules: the
local model only reads values out of the report; this code converts units,
picks the WHO population group and looks up the severity.

Source (public, CC BY-NC-SA 3.0 IGO): WHO. Guideline on haemoglobin cutoffs to
define anaemia in individuals and populations. Geneva: WHO; 2024.
ISBN 978-92-4-008854-2.

!! The numbers in THRESHOLDS were written from knowledge of that guideline,
!! not copied from the PDF (WHO's server refused the automated download).
!! Check them against the PDF before any use beyond this demo.
"""
from __future__ import annotations

from datetime import date

HB_GL_PER_MMOLL = 16.114   # haemoglobin (monomer): 1 mmol/L = 16.114 g/L

GROUP_ORDER = [
    "child 6-23 months", "child 24-59 months", "child 5-11 years", "child 12-14 years",
    "non-pregnant woman 15+ years", "man 15+ years",
    "pregnant, first trimester", "pregnant, second trimester", "pregnant, third trimester",
]
SEVERITY_ORDER = ["no anaemia", "mild", "moderate", "severe"]

# group: (no anaemia at or above, mild at or above, moderate at or above), all g/L; severe is below the last
THRESHOLDS = {
    "child 6-23 months": (105, 95, 70),
    "child 24-59 months": (110, 100, 70),
    "child 5-11 years": (115, 110, 80),
    "child 12-14 years": (120, 110, 80),
    "non-pregnant woman 15+ years": (120, 110, 80),
    "man 15+ years": (130, 110, 80),
    "pregnant, first trimester": (110, 100, 70),
    "pregnant, second trimester": (105, 95, 70),
    "pregnant, third trimester": (110, 100, 70),
}


def hb_to_gl(value: float, unit: str) -> float:
    u = unit.strip().lower().replace(" ", "")
    if u == "g/l":
        return value
    if u == "g/dl":
        return value * 10
    if u == "mmol/l":
        return value * HB_GL_PER_MMOLL
    raise ValueError(f"unknown haemoglobin unit {unit!r}")


def age_in_months(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u.startswith("month"):
        return value
    if u.startswith("year"):
        return value * 12
    raise ValueError(f"unknown age unit {unit!r}")


def trimester(weeks: int) -> int:
    if weeks < 14:
        return 1
    if weeks < 28:
        return 2
    return 3


def population_group(age_value: float, age_unit: str, sex: str, pregnant: bool, gestational_weeks: int | None) -> str:
    months = age_in_months(age_value, age_unit)
    if months < 6:
        raise ValueError("WHO cut-offs start at 6 months of age")
    if pregnant and sex == "female":
        if gestational_weeks is None:
            raise ValueError("pregnant but no gestational age")
        return ["pregnant, first trimester", "pregnant, second trimester", "pregnant, third trimester"][
            trimester(int(gestational_weeks)) - 1]
    if months < 24:
        return "child 6-23 months"
    if months < 60:
        return "child 24-59 months"
    years = months / 12
    if years < 12:
        return "child 5-11 years"
    if years < 15:
        return "child 12-14 years"
    return "non-pregnant woman 15+ years" if sex == "female" else "man 15+ years"


def severity(hb_gl: float, group: str) -> str:
    none_at, mild_at, moderate_at = THRESHOLDS[group]
    if hb_gl >= none_at:
        return "no anaemia"
    if hb_gl >= mild_at:
        return "mild"
    if hb_gl >= moderate_at:
        return "moderate"
    return "severe"


def classify(patient: dict, haemoglobin: list[dict]) -> dict:
    """patient: age_value, age_unit, sex, pregnant, gestational_weeks
    haemoglobin: [{"date": date, "value": float, "unit": "g/L"|"g/dL"|"mmol/L"}]; the most recent one counts."""
    if not haemoglobin:
        raise ValueError("need at least one haemoglobin result")
    group = population_group(patient["age_value"], patient["age_unit"], patient["sex"],
                             bool(patient.get("pregnant")), patient.get("gestational_weeks"))
    latest = max(haemoglobin, key=lambda h: h["date"])
    hb = hb_to_gl(float(latest["value"]), latest["unit"])
    return {"hb_g_per_L": round(hb, 1), "group": group, "severity": severity(hb, group)}


def parse_date(s: str) -> date:
    y, m, d = (int(x) for x in s.strip()[:10].split("-"))
    return date(y, m, d)
