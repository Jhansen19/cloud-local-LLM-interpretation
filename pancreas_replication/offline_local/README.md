# Offline side (no internet)

Everything in this folder ran on a Mac kept offline. No patient report ever left this machine.

- Local model: Gemma 3 12B (gemma3:12b-it-qat) in Ollama
- Local_model.ipynb: runs the local model on the reports
- Radiology_reports.ipynb: builds the 100-patient sample
- baseline_prompts.json: prompts for the local-only baselines
- data/dataset.csv: 100 pancreatic cases from AbdomenAtlas 3.0

Data: AbdomenAtlas 3.0, licensed CC BY-NC-SA 4.0. Redistributed here under the same licence.
The NCCN guideline is not included (copyrighted).
