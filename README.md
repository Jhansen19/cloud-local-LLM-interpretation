# Cloud-guided local model: KDIGO kidney staging demo

A small, runnable version of the MedOrchestra idea (arXiv 2505.23806) for lab results.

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
| `run_eval.py` | Runs the three arms, 5 runs per case with a majority vote, and scores them |
| `make_page.py` | Writes `results/<run>/results.html` |
| `make_example_pdf.py` | Lays out one made-up report as a lab-sheet PDF for slides (`pip install reportlab`) |
| `report/project_overview.pdf`, `.md` | Project overview: what the demo does, the maths, scoring, results and limits |
| `report/test_results_medgemma_4b.html` (+ `_summary.json`) | Results page of the full run (50 test reports, 5 runs each) |
| `report/example_lab_report_case003.pdf` | One made-up lab report laid out as a lab sheet, with its worked answer |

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
