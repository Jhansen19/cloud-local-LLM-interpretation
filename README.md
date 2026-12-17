# Cloud-guided local model: guideline staging with a safety layer

A runnable version of the MedOrchestra idea (arXiv 2505.23806) for lab results, extended towards safe use:
the local model must show where it read each value, the system says when it is unsure, it improves from
private runs without seeing private text, and the cloud model can turn a new guideline into a task by itself.
Two guidelines are built in: KDIGO kidney staging and WHO anaemia.

- **Cloud model (Claude)** reads the public KDIGO guideline, splits the job into small reading steps, and writes and tests a prompt for each step on **made-up practice reports**. It never sees the test reports.
- **Local model (MedGemma 4B in Ollama)** runs those step prompts on the test reports on your PC. Plain code (`kdigo_rules.py`) then does the eGFR formula, unit conversions, category lookups and the 3-month rule.
- The same local model is also scored **alone** and **with the full guideline pasted in**, on the same reports.

All reports are synthetic. No real patient data is used.

## What's in the folder

| File | What it does |
|---|---|
| `guideline/kdigo_ckd_summary.md` | The public guideline (summary of KDIGO 2024 ch. 1) |
| `kdigo_rules.py` | The guideline as code: the answer key and the combining rules |
| `make_reports.py` | Makes the made-up reports: `data/dev.jsonl` (30 practice) and `data/test.jsonl` (50 test) |
| `prompts/steps_v0.json` | Step prompts written by Claude (in the chat, from the guideline) |
| `orchestrate_cloud.py` | Optional: Claude tests and rewrites the step prompts against your local model |
| `run_eval.py` | Runs the arms, 5 runs per case with a majority vote, and scores them |
| `make_page.py` | Writes `results/<run>/results.html` (all statistics) |
| `make_example_pdf.py` | Lays out one made-up report as a lab-sheet PDF for slides (`pip install reportlab`) |
| `report/project_overview.pdf`, `.md` | Project overview: what the demo does, the maths, scoring, results and limits |
| `report/test_results_medgemma_4b.html` (+ `_summary.json`) | Results page of the full run (50 test reports, 5 runs each) |
| `report/example_lab_report_case003.pdf` | One made-up lab report laid out as a lab sheet, with its worked answer |
| `tasks/kdigo.py`, `tasks/anaemia.py` | One file per guideline: reading steps, schemas, combining rules, checks |
| `guideline/who_anaemia_summary.md` | Second guideline: WHO 2024 haemoglobin cut-offs (**values to be checked against the WHO PDF**) |
| `anaemia_rules.py`, `make_anaemia_reports.py` | Anaemia answer key and made-up reports (`data/anaemia/`) |
| `prompts/anaemia_steps_v0.json` | Anaemia step prompts |
| `checks.py` | Safety layer 1: evidence check and retry |
| `pipeline.py` | Runs the arms; `decide()` is safety layer 2, the needs-a-human flag |
| `metrics.py` | Accuracy with 95% CIs, precision, recall, specificity, F1, kappa, consistency, flag performance |
| `failure_report.py` | Writes `results/<run>/failure_report.html`: where the local model fails and why |
| `feedback.py` | Safety layer 3: privacy-safe error counts from private runs (counts only, fixed vocabulary) |
| `compare_runs.py` | Before/after page for a feedback round: results, reports fixed and broken, McNemar test, instruction diff |
| `compile_guideline.py`, `tasks/generated.py` | Claude turns a guideline into a task: steps, rules code, practice cases |

## Setup (Windows, once)

1. Install Python 3.10 or newer from python.org (tick "Add to PATH").
2. Install Ollama from https://ollama.com/download and start it.
3. In a terminal, in this folder:
   ```
   ollama pull medgemma:4b
   pip install -r requirements.txt
   ```

## Run

```
python run_eval.py --runs 1 --limit 5     # quick check, a minute or two
python run_eval.py                        # full run: 50 cases x 3 arms x 5 runs
```
Then open `results\medgemma_4b_test_steps_v0\results.html`. The run can be stopped and restarted; finished work is kept.

## Optional: let Claude refine the prompts against your local model

Needs Anthropic API access: `ant auth login` (or set `ANTHROPIC_API_KEY`). Only the made-up practice reports and the local model's answers to them are sent to Claude.
```
python orchestrate_cloud.py                  # refine steps_v0 until 90% on the practice set
python orchestrate_cloud.py --from-scratch   # Claude also writes the first draft
python run_eval.py --prompts prompts/steps_refined.json
```

## Bigger model (optional, slow on 8 GB VRAM)

```
ollama pull hf.co/ggml-org/medgemma-2-26B-A4B-it-GGUF:Q4_K_M
python run_eval.py --model hf.co/ggml-org/medgemma-2-26B-A4B-it-GGUF:Q4_K_M --runs 1
```
About 17 GB at Q4, so part of it runs from system RAM.

## How it is scored

- **Full staging**: G category, A category and CKD status all right (the headline number).
- Also accuracy and Cohen's kappa per field, and confusion matrices for G and CKD status.
- Each case runs 5 times. The majority answer counts, and ties go to the more severe answer, as in the paper.

## Differences from the paper

- The paper's cloud model also made its own synthetic cases. Here a script makes them, so every case has an exact correct answer.
- The step outputs and the combining code are fixed. Claude writes and refines the instruction text.

## The safety layer (new)

1. **Evidence check** (`checks.py`). Every value the local model reads comes with the exact words it copied from the
   report. Code checks that the words are really in the report and that the number is in them. A failed step is asked
   again (up to 2 times) with a note on what was wrong. A row that carries no value and only repeats another row's
   evidence is dropped.
2. **Needs-a-human flag** (`pipeline.decide`). A case goes to a human when the 5 runs disagree (fewer than 4 give the
   same answer), when there is no usable answer, or when a self-check still fails. It uses no answer key, so it works on
   real data. The results page reports coverage, accuracy on the cases answered alone, errors caught and false alarms.
3. **Private feedback loop** (`feedback.py`, `orchestrate_cloud.py --feedback`). After a run on private reports, only
   counts of self-check failures, broken down by report-format features computed locally, may go to the cloud.
   `assert_safe` refuses any text outside a fixed vocabulary and any non-count number; cells under 3 are suppressed.
   Claude revises the failing steps; a revision is kept only if it does at least as well on the practice set.
4. **Any guideline** (`compile_guideline.py`). Claude writes the reading steps, the rules code and practice cases from
   the guideline text alone. The script checks the code statically (only `math`, `datetime`, `re`) and checks that the
   rules reproduce Claude's own answers. The pipeline refuses the task until a person has read `rules.py` and set
   `"reviewed": true` in `spec.json`.

The arm `orchestrated_plain` is the original method without the safety layer, kept to measure what the layer adds.

```
python run_eval.py --task anaemia                      # second guideline
python run_eval.py --arms local_only,local_guideline,orchestrated,orchestrated_plain
python feedback.py results/<run>                       # what would leave the machine
python orchestrate_cloud.py --task anaemia --feedback results/<run>/feedback.json
    # saves results/feedback_rounds/<task>_<time>/ (what was sent, instructions before/after, practice scores)
    # and new instructions in prompts/<task>_steps_fb<time>.json; the old file is kept
python run_eval.py --task anaemia --prompts prompts/anaemia_steps_fb<time>.json --arms orchestrated
python compare_runs.py results/<before run> results/<after run> --round results/feedback_rounds/<task>_<time>
python compile_guideline.py guideline/who_anaemia_summary.md --name anaemia_auto --fields-from anaemia
```
Each run writes `results.html` (statistics), `failure_report.html` (where the model fails, in plain words, with
examples and the quoted evidence highlighted) and `feedback.json`.
