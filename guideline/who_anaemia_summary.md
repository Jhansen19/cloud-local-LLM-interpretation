# WHO 2024 haemoglobin cut-offs for anaemia (summary)

Summarised from the public WHO *Guideline on haemoglobin cutoffs to define anaemia in individuals and populations* (Geneva: World Health Organization; 2024; ISBN 978-92-4-008854-2; licence CC BY-NC-SA 3.0 IGO). This is the text the "local model + guideline" baseline gets, and the text the cloud model reads.

> **Check before use.** The cut-off values below were written from knowledge of the guideline, not copied from the PDF (WHO's server refused the automated download). They must be checked against the original before any use beyond this demo. The same numbers are in `anaemia_rules.py` (`THRESHOLDS`).

## 1. What to classify
Anaemia is a haemoglobin (Hb) concentration below the cut-off for the person's population group. Use the **most recent** haemoglobin result. Older results do not change the classification.

## 2. Units
The cut-offs are in grams per litre (g/L).
- g/dL × 10 = g/L
- mmol/L × 16.114 = g/L (haemoglobin reported in mmol/L, as in some European countries)

Other blood-count values that look similar are **not** haemoglobin: MCHC (mean corpuscular haemoglobin concentration, also in g/L, usually 300–360), MCH, haematocrit, HbA1c (a diabetes test, in mmol/mol or %).

## 3. Population group
| Group | Who |
|---|---|
| Child 6–23 months | age 6 to 23 months |
| Child 24–59 months | age 24 to 59 months |
| Child 5–11 years | age 5 to 11 years |
| Child 12–14 years | age 12 to 14 years |
| Non-pregnant woman 15+ years | female, 15 years or older, not pregnant |
| Man 15+ years | male, 15 years or older |
| Pregnant, first trimester | pregnant, gestational age below 14 weeks |
| Pregnant, second trimester | pregnant, 14 to 27 weeks |
| Pregnant, third trimester | pregnant, 28 weeks or more |

The guideline does not apply below 6 months of age. Pregnancy decides the group whatever the age.

## 4. Cut-offs and severity (g/L)
| Group | No anaemia | Mild | Moderate | Severe |
|---|---|---|---|---|
| Child 6–23 months | ≥ 105 | 95–104 | 70–94 | < 70 |
| Child 24–59 months | ≥ 110 | 100–109 | 70–99 | < 70 |
| Child 5–11 years | ≥ 115 | 110–114 | 80–109 | < 80 |
| Child 12–14 years | ≥ 120 | 110–119 | 80–109 | < 80 |
| Non-pregnant woman 15+ years | ≥ 120 | 110–119 | 80–109 | < 80 |
| Man 15+ years | ≥ 130 | 110–129 | 80–109 | < 80 |
| Pregnant, first trimester | ≥ 110 | 100–109 | 70–99 | < 70 |
| Pregnant, second trimester | ≥ 105 | 95–104 | 70–94 | < 70 |
| Pregnant, third trimester | ≥ 110 | 100–109 | 70–99 | < 70 |

## 5. Adjustments not covered here
The guideline also describes adjusting haemoglobin for altitude of residence and for smoking. This demo's reports are all from people living near sea level and do not mention smoking, so no adjustment is applied.

Report the result as the population group and the severity, e.g. "pregnant, second trimester: mild anaemia".
