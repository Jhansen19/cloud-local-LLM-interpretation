"""KDIGO 2024 CKD classification written as plain code.

This is the answer key. It is also the "combining rules" that the cloud model
hands to the local side in the MedOrchestra setup: the local model only reads
values out of the report, and this code does the arithmetic and the lookups.

Sources (public): KDIGO 2024 Clinical Practice Guideline for the Evaluation and
Management of CKD (Kidney Int 2024;105(4S):S117-S314), and the CKD-EPI 2021
race-free creatinine equation (Inker et al., NEJM 2021).
"""
from __future__ import annotations

import math
from datetime import date

CREAT_UMOL_PER_MGDL = 88.4
ACR_MGG_PER_MGMMOL = 8.84
CHRONIC_DAYS = 91  # "more than 3 months"

G_ORDER = ["G1", "G2", "G3a", "G3b", "G4", "G5"]
A_ORDER = ["A1", "A2", "A3"]
RISK_ORDER = ["low", "moderate", "high", "very high"]
STATUS_ORDER = ["no CKD", "possible CKD (repeat test)", "CKD"]


def creat_to_mgdl(value: float, unit: str) -> float:
    unit = unit.strip().lower().replace("µ", "u").replace("μ", "u")
    if unit.startswith("umol"):
        return value / CREAT_UMOL_PER_MGDL
    if unit.startswith("mg"):
        return value
    raise ValueError(f"unknown creatinine unit {unit!r}")


def egfr_ckd_epi_2021(scr_mgdl: float, age: float, sex: str) -> float:
    female = sex.lower().startswith("f")
    kappa = 0.7 if female else 0.9
    alpha = -0.241 if female else -0.302
    ratio = scr_mgdl / kappa
    egfr = 142 * min(ratio, 1) ** alpha * max(ratio, 1) ** -1.200 * 0.9938 ** age
    if female:
        egfr *= 1.012
    return egfr


def creat_for_egfr(target: float, age: float, sex: str) -> float:
    """Inverse of the equation (bisection), used by the report generator."""
    lo, hi = 0.1, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if egfr_ckd_epi_2021(mid, age, sex) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def g_category(egfr: float) -> str:
    e = round(egfr)
    if e >= 90:
        return "G1"
    if e >= 60:
        return "G2"
    if e >= 45:
        return "G3a"
    if e >= 30:
        return "G3b"
    if e >= 15:
        return "G4"
    return "G5"


def a_category(acr: float, unit: str) -> str:
    """unit is 'mg/mmol' or 'mg/g'; thresholds are taken in the unit given."""
    if unit == "mg/mmol":
        lo, hi = 3, 30
    elif unit == "mg/g":
        lo, hi = 30, 300
    else:
        raise ValueError(f"unknown ACR unit {unit!r}")
    if acr < lo:
        return "A1"
    if acr <= hi:
        return "A2"
    return "A3"


def acr_from_parts(alb_mg_l: float, ucreat: float, ucreat_unit: str) -> tuple[float, str]:
    """Urine albumin (mg/L) + urine creatinine -> (ACR, unit)."""
    u = ucreat_unit.strip().lower()
    if u.startswith("mmol"):
        return alb_mg_l / ucreat, "mg/mmol"
    if u.startswith("mg"):  # mg/dL -> g/L is x0.01
        return alb_mg_l / (ucreat * 0.01), "mg/g"
    raise ValueError(f"unknown urine creatinine unit {ucreat_unit!r}")


# KDIGO "heat map": prognosis by G and A category
_HEAT = {
    "G1": ["low", "moderate", "high"],
    "G2": ["low", "moderate", "high"],
    "G3a": ["moderate", "high", "very high"],
    "G3b": ["high", "very high", "very high"],
    "G4": ["very high", "very high", "very high"],
    "G5": ["very high", "very high", "very high"],
}


def risk(g: str, a: str) -> str:
    return _HEAT[g][A_ORDER.index(a)]


def _abnormal(g: str | None, a: str | None) -> bool:
    return (g is not None and G_ORDER.index(g) >= 2) or (a is not None and a != "A1")


def classify(age: int, sex: str, creatinine: list[dict], albuminuria: list[dict]) -> dict:
    """Full classification from structured values.

    creatinine: [{"date": date, "value": float, "unit": "umol/L"|"mg/dL"}]
    albuminuria: [{"date": date, "acr": float, "unit": "mg/mmol"|"mg/g"}]
    `age` is the age on the most recent date in the report.
    """
    if not creatinine or not albuminuria:
        raise ValueError("need at least one creatinine and one albuminuria result")
    latest_day = max([c["date"] for c in creatinine] + [a["date"] for a in albuminuria])

    events = []  # (date, g or None, a or None)
    for c in creatinine:
        age_then = age - (latest_day - c["date"]).days / 365.25
        e = egfr_ckd_epi_2021(creat_to_mgdl(c["value"], c["unit"]), age_then, sex)
        events.append((c["date"], g_category(e), None, e))
    for a in albuminuria:
        events.append((a["date"], None, a_category(a["acr"], a["unit"]), None))

    last_c = max(creatinine, key=lambda c: c["date"])
    last_a = max(albuminuria, key=lambda a: a["date"])
    egfr_now = egfr_ckd_epi_2021(creat_to_mgdl(last_c["value"], last_c["unit"]), age - (latest_day - last_c["date"]).days / 365.25, sex)
    g_now = g_category(egfr_now)
    a_now = a_category(last_a["acr"], last_a["unit"])

    if not _abnormal(g_now, a_now):
        status = "no CKD"
    else:
        # abnormal now: chronic if an abnormal marker was also present >3 months
        # before the most recent abnormal result
        recent_abn = max(d for d, g, a, _ in events if _abnormal(g, a))
        earlier = [d for d, g, a, _ in events if _abnormal(g, a) and (recent_abn - d).days >= CHRONIC_DAYS]
        status = "CKD" if earlier else "possible CKD (repeat test)"

    return {
        "egfr": round(egfr_now),
        "g_category": g_now,
        "a_category": a_now,
        "ckd_status": status,
        "risk": risk(g_now, a_now),
    }


def parse_date(s: str) -> date:
    """Accepts YYYY-MM-DD (what the step prompts ask for)."""
    y, m, d = (int(x) for x in s.strip()[:10].split("-"))
    return date(y, m, d)
