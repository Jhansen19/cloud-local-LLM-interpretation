# Cloud-guided local model demo: KDIGO project overview

Dec 14, 2026 · @Jon

## Summary

On 50 made-up test reports, MedGemma 4B got the full kidney staging right in 90% of cases when it followed the cloud-written steps, against 6% on its own and 14% with the guideline pasted in. It is a small runnable copy of the MedOrchestra idea, applied to lab results instead of radiology reports.

**The problem it solves.** Private medical data, such as your lab results, should not be sent to a cloud AI. A small model that runs on your own PC keeps the data private, but it is too weak to apply a long medical rulebook correctly by itself. The demo tests whether a strong cloud model can make the small local model better without ever seeing the private data.

**How.** The cloud model (Claude) reads only the public rulebook, the KDIGO kidney guideline. It turns the guideline into short reading instructions for the local model, plus a few lines of fixed rules written as code. The local model (MedGemma 4B, the largest MedGemma that fits in the 8 GB of Jon's RTX 3070 Ti) reads the reports and follows those instructions. The same local model is also tested alone, on the same reports, and the two scores are compared.

**Status as of today.** The code, 80 made-up reports and the first set of instructions are done. The full run (50 test reports, 5 runs each, majority vote) is done; the numbers and their limits are under "Results on the 50 test reports". The cloud refinement loop has not been run yet, so these results use the first-draft step prompts.

## Architecture

*Diagram: Test reports stay on the PC; the cloud sees only public and made-up data (architecture · cloud side and PC side)*

Only two kinds of data cross to the cloud: the public guideline and answers to made-up practice cases. The test reports, which stand in for private lab results, are read only by MedGemma on the PC. Version 1 is MedGemma alone, version 2 is MedGemma with the full guideline, and version 3 is MedGemma with the step prompts plus the rules code.

| Piece | File |
| --- | --- |
| Guideline summary | `guideline/kdigo_ckd_summary.md` |
| Rules code and answer key | `kdigo_rules.py` |
| Made-up reports | `make_reports.py` → `data/dev.jsonl`, `data/test.jsonl` |
| Step prompts | `prompts/steps_v0.json` |
| Cloud refinement loop | `orchestrate_cloud.py` |
| Three versions and scoring | `pipeline.py`, `run_eval.py`, `make_page.py` |

## What happens at each step

In the guided version, MedGemma only reads values out of the text. Every calculation, conversion and table lookup is done by code. In versions 1 and 2, MedGemma has to do all of it in its head.

| # | Step | Done by | In → out | Maths involved |
| --- | --- | --- | --- | --- |
| 1 | Make the reports (once) | Code, `make_reports.py` | Chosen correct answer → report text with matching lab values | Works backwards from a target eGFR to a creatinine value (inverse of the formula), converts units, rounds values the way a lab prints them |
| 2 | Write the step prompts (once) | Claude, in the cloud | Public guideline → 3 short instructions | None |
| 3 | Refine the prompts (optional) | Claude + MedGemma, on the 30 practice reports only | Step mistakes → rewritten instruction | Per-step accuracy = correct ÷ total; repeat until 90% or 4 rounds |
| 4 | Read age and sex | MedGemma | Report → age, sex | None |
| 5 | Read blood creatinine | MedGemma | Report → list of date, value, unit | None (only rewrites dates as YYYY-MM-DD) |
| 6 | Read urine albumin | MedGemma | Report → ratio as printed, or urine albumin and urine creatinine as two numbers | None: it does not divide |
| 7 | Combine | Code, `kdigo_rules.py` | Values → G, A, CKD status, risk | All of the maths below |
| 8 | Repeat and vote | Code | 5 answers per case → 1 | Most common answer per field; a tie goes to the more severe answer |
| 9 | Score | Code | Answers vs answer key | Accuracy, Cohen's kappa (agreement beyond chance), error tables |

### The maths in step 7, in order

1. **Creatinine units.** µmol/L ÷ 88.4 = mg/dL.
2. **Age at each sample.** Age on the report minus (days between the sample and the latest sample ÷ 365.25).
3. **eGFR, kidney filtering rate.** CKD-EPI 2021 formula, with Scr = creatinine in mg/dL, κ = 0.7 for women and 0.9 for men, α = −0.241 for women and −0.302 for men:

> **eGFR = 142 × min(Scr/κ, 1)^α × max(Scr/κ, 1)^−1.200 × 0.9938^age × 1.012 (the last factor for women only)**

4. **G category.** Round eGFR to a whole number, then: 90 or more = G1, 60–89 = G2, 45–59 = G3a, 30–44 = G3b, 15–29 = G4, below 15 = G5. Uses the most recent sample.
5. **ACR, urine albumin-to-creatinine ratio.** If the lab printed it, use it. If not: urine albumin (mg/L) ÷ urine creatinine (mmol/L) = mg/mmol, or urine albumin ÷ (urine creatinine in mg/dL × 0.01) = mg/g.
6. **A category.** In mg/mmol: below 3 = A1, 3–30 = A2, above 30 = A3. In mg/g: below 30, 30–300, above 300. The cut-offs of the unit given are used. Uses the most recent sample.
7. **CKD status, the 3-month rule.** Latest eGFR 60 or more and latest ACR in A1 = no CKD. Otherwise, if an abnormal result (eGFR below 60 or ACR A2 or higher) also exists at least 91 days before the most recent abnormal one = CKD. Otherwise = possible CKD, repeat the test.
8. **Risk.** Look up G and A in the KDIGO heat map (low, moderate, high, very high).

**Worked example (example report, case003, woman aged 77).** Creatinine 76 µmol/L ÷ 88.4 = 0.86 mg/dL → eGFR 70 → G2. Urine albumin 108.6 mg/L ÷ urine creatinine 14.5 mmol/L = 7.5 mg/mmol → A2. An earlier sample 373 days before gives 185.9 ÷ 15.4 = 12.1 mg/mmol, also A2 → abnormal for more than 3 months → CKD. G2 + A2 → moderate risk.

## How it answers the demo idea

The demo idea was: *a public guideline and a few made-up lab or radiology reports. Let the cloud model write the instructions and the local model apply them, and compare with the local model alone.* Each part maps to a piece of the demo.

| Part of the idea | What the demo has |
| --- | --- |
| A public guideline | KDIGO 2024 kidney disease guideline: kidney function stage (G1 to G5), urine protein stage (A1 to A3), the "more than 3 months" rule, and a risk table. File: `guideline/kdigo_ckd_summary.md` |
| A few made-up lab reports | 80 synthetic reports: 30 for practice and 50 for the test. Four styles: lab printout, patient portal, GP letter, discharge note. Each has a known correct answer. |
| The cloud model writes the instructions | Claude wrote three short step prompts: read age and sex, list blood creatinine results, list urine albumin results. Optionally, `orchestrate_cloud.py` lets Claude test and rewrite them against the local model on the practice reports. |
| The local model applies them | MedGemma 4B in Ollama reads each test report with those prompts. A short rules script then does the formula, unit conversions and table lookups. |
| Compare with the local model alone | Three versions on the same 50 reports: local model alone, local model with the full guideline pasted in, and local model with the cloud-written steps. Each case runs 5 times and the majority answer counts. |

The main score is **full staging**: the kidney function stage, the urine protein stage and the CKD status all correct. Results are written to a page you can open in a browser, with the error tables and every case side by side.

## How the answers are scored

Each report gets a four-part answer, for example "CKD, G2 A2, moderate risk". This is a staging by the guideline, not a full diagnosis. Each part is compared with the answer key and scored separately.

The results table has five score columns, in this order: full, G, A, status, risk. Four of them score one part of the answer each. **Full** combines three of those parts into one strict score.

| Column | What it means in plain words | Possible values | Worked out from | Example (case003) |
| --- | --- | --- | --- | --- |
| **full** | The whole staging is right: G, A and status are all correct at once. Risk is left out because it follows directly from G and A; if those two are right, risk is right too. | right or wrong | G + A + status | G2, A2 and CKD all right → right |
| **G** | How well the kidneys filter the blood. G1 is normal, G5 is kidney failure. | G1, G2, G3a, G3b, G4, G5 | Latest blood creatinine, age and sex, through the eGFR formula | eGFR 70 → G2 (mildly reduced) |
| **A** | How much protein (albumin) leaks into the urine, a sign of kidney damage. A1 is normal, A3 is severe. | A1, A2, A3 | Latest urine albumin-to-creatinine ratio | 7.5 mg/mmol → A2 (moderately raised) |
| **status** | Whether it counts as chronic kidney disease. One bad result is not enough: it must stay abnormal for more than 3 months. | CKD; possible CKD (repeat test); no CKD | Abnormal now, and also abnormal more than 3 months earlier? | Raised urine protein 373 days apart → CKD |
| **risk** | How likely the kidney disease is to cause problems later. | low, moderate, high, very high | G and A looked up together in the KDIGO risk table | G2 + A2 → moderate |

The results also show **no answer**: the number of cases where the model gave an empty or broken answer. These count as wrong in every column.

## Results on the 50 test reports

With the cloud-written steps, MedGemma 4B got the full staging right in 45 of 50 reports (90%). On its own it got 3 (6%), and with the full guideline pasted in it got 7 (14%). Run on 14 December 2026 on Jon's RTX 3070 Ti: 50 made-up test reports, 5 runs each, majority vote, first-draft step prompts (no cloud refinement yet).

| Score | Local model alone | Local model + full guideline | Local model + cloud-written steps |
| --- | --- | --- | --- |
| **full** (G + A + status) | 6% | 14% | **90%** |
| G (kidney filtering) | 40% | 46% | 92% |
| A (urine protein) | 34% | 38% | 90% |
| status (CKD or not) | 58% | 54% | 92% |
| risk | 20% | 54% | 92% |
| no answer (cases) | 0 | 0 | 4 |
| Cohen's kappa, G | 0.26 | 0.33 | 0.90 |
| Cohen's kappa, status | 0.14 | 0.03 | 0.87 |

**What the numbers say.**

- **The model alone and with the guideline mostly guess.** Their status scores (58% and 54%) look reasonable, but 28 of the 50 reports are CKD and both versions call almost everything CKD. The kappa close to 0 shows that this is barely better than chance. Of the 11 "possible CKD" reports, the model alone got 1 right and the guideline version 0.
- **Pasting in the guideline helps little.** It mainly improves risk (20% to 54%), because the risk table is in the text. Staging barely changes, because the model still has to do the eGFR formula and the 3-month rule in its head.
- **The guided version's mistakes are mostly empty answers.** Of its 5 wrong reports, 4 were "no answer": in all 5 runs of those reports, the urine albumin step returned an empty value where a number was needed, so the rules code could not finish. Only 1 report got a wrong stage (A3 instead of A2). A check that asks the model again when a step comes back empty would likely fix most of these.

**Limits to keep in mind.**

- **The test is partly circular.** The same rules code made the correct answers and does the maths in the guided version. A perfect reading step therefore gives a perfect score by construction, and the 90% mostly measures how well MedGemma reads values out of text.
- **The maths is done by code only in the guided version.** The other two versions must calculate in the model's head. That is the point of the method, but it means the gap is not only better prompts.
- **Made-up reports.** They are cleaner and more regular than real ones; real reports would likely score lower.
- **Small sample.** With 50 reports, each report is 2 percentage points. A difference of a few points means little; the gap between 6% and 90% is far larger than chance.
- **Sensitivity is not reported yet.** For a medical tool, the share of true CKD cases that are caught matters more than overall accuracy. It is a planned addition (see "What is still missing").

The percentages are the share of test reports scored correct, after the 5-run majority vote. For example, "full 100%" on 5 cases means that, for all 5 reports, G, A and the CKD status all matched the answer key. The results page also shows Cohen's kappa, which measures agreement beyond what guessing would give, and error tables showing which stages get confused.

## Differences from MedOrchestra

The idea is the same; the setting is smaller and the answers are exact.

|  | MedOrchestra paper | This demo |
| --- | --- | --- |
| Medical task | Pancreatic cancer staging (4 classes) | Kidney disease staging (G, A, CKD status, risk) |
| Guideline | NCCN cancer guideline | KDIGO 2024 kidney guideline |
| Input data | 100 real radiology reports in one hospital | 80 made-up lab reports |
| Correct answers | Doctors' labels, sometimes unclear | Computed exactly by code |
| Cloud model | Gemini 2.5 Pro | Claude |
| Local model | Gemma 3 27B on a 48 GB GPU | MedGemma 4B on an 8 GB GPU |
| Who makes the practice cases | The cloud model | A script, so every case has an exact answer |
| What the cloud model writes | The steps, the prompts and the combining rules | The prompt text. The step list and combining code were written once in this chat |
| Comparison with doctors | Yes, three specialists | No |
| Result | 49% alone, 57% with guideline, 70% with cloud help | 6% alone, 14% with guideline, 90% with cloud help (full staging, 50 made-up reports) |

Two consequences matter. Scoring here is exact, which the paper could not have. But the cloud side here is less automatic: the paper's cloud model decided the steps itself each time, while this demo fixed them once.

## Problems, decisions and trade-offs

| Problem or choice | Decision | Trade-off |
| --- | --- | --- |
| Which guideline | KDIGO kidney staging, chosen by Jon over a lung-nodule radiology guideline | Fits "lab results at home" and has exact answers, but is further from the paper's radiology setting |
| Only 8 GB of graphics memory | MedGemma 4B as the main model; MedGemma 2 (26B) as an optional slow extra using the 32 GB of RAM | A hardware limit, not a design choice. A 4B model is much weaker than the paper's 27B, so the cloud-written steps and the rules code have more to make up for. A bigger GPU would allow a fairer comparison with the paper |
| Small models are bad at arithmetic | The local model only reads values; code does the eGFR formula, unit conversions and lookups | Fair to the paper (its cloud model also wrote fixed rules), but it means part of the gain comes from code, not from better prompts |
| Reports need a known correct answer | A script makes the reports and computes the answer with the same rules code | Exact scoring, but the reports are cleaner and more regular than real ones |
| Make the test hard enough | Reports mix units (µmol/L and mg/dL; mg/mmol and mg/g), add unrelated tests, list old results, and include traps such as serum albumin and abnormal results only 6 weeks apart | More realistic, but these traps were chosen by us and may not match what goes wrong in real reports |
| Borderline values | Generated values stay away from the stage cut-offs | Avoids arguing about rounding, but makes the task a little easier than reality |
| Keeping test data private | Claude sees only the 30 practice reports; the 50 test reports go only to the local model | The same split a real user would need |
| Small models answer in messy formats | The local model must answer in a fixed JSON format (enforced by Ollama) | Fewer broken answers, but a fixed format can slightly hurt reasoning |
| Random variation between runs | Each case runs 5 times with a majority vote; ties go to the more severe answer, as in the paper | 5 times the run time (about 1 to 2 hours for the full test, estimated) |
| No GPU or API key here | Tested with a stand-in model only; the Claude refinement loop could not be run | The code paths are checked, but real accuracy is still unknown |

## What is still missing

The biggest gap is the test itself: the reports are made-up and scored by the same rules code the guided version uses, so the next steps aim at a fairer and harder test.

- [ ] Sensitivity per class (of the reports that truly are CKD, how many are called CKD) and the same for "possible CKD" and "no CKD"
- [ ] Ask the model again when a step returns an empty value (caused 4 of the 5 wrong answers in the guided version)
- [ ] Run the Claude refinement loop (`orchestrate_cloud.py`); needs an Anthropic API key or `ant auth login`
- [ ] A fourth version that separates the two effects: local model + cloud-written steps, but no rules code. This shows how much of the gain comes from the prompts and how much from the code
- [ ] Let Claude also choose the steps and write its own practice cases, as in the paper
- [ ] Try the bigger MedGemma 2 (26B) once, to see whether the gap shrinks with a stronger local model
- [ ] Messier reports: typos, missing units, other languages, scanned text
- [ ] A check by a doctor of the guideline summary and some reports; today nobody medical has reviewed them
- [ ] A radiology version (lung-nodule guideline), closer to the paper

## Sources

- [MedOrchestra paper, arXiv 2505.23806](https://arxiv.org/abs/2505.23806)
- [MedGemma 27B text model](https://huggingface.co/google/medgemma-27b-text-it)
- [MedGemma 2 announcement](https://blog.google/innovation-and-ai/technology/health/medgemma-2/)
- KDIGO 2024 CKD guideline, Kidney International 2024;105(4S):S117–S314
