# Online side (cloud, internet)

Ran on a separate Mac with internet. Claude Opus 5.5 (Anthropic API) read the NCCN guideline,
split the task into subtasks, and wrote the step prompts and outcome logic (prompts_v1.json)
for the offline local model. This side never saw the patient reports in offline_local/data/.

- Claude_connection.ipynb: connects to the API and runs the planning steps
- prompts_v1.json: subtasks, step prompts and outcome logic

The NCCN guideline is not included (copyrighted).
