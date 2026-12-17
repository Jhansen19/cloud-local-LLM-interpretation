"""Guideline tasks. Each module defines what the local model reads for one
guideline and how plain code turns the readings into the answer.

    import tasks
    task = tasks.load("kdigo")      # or "anaemia", or "generated:<name>"
"""
from __future__ import annotations

import importlib
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BUILT_IN = ["kdigo", "anaemia"]


def load(name: str):
    if name.startswith("generated:"):
        from tasks import generated
        return generated.load(name.split(":", 1)[1])
    if name not in BUILT_IN:
        raise ValueError(f"unknown task {name!r}; built in: {BUILT_IN}, or generated:<name>")
    t = importlib.import_module(f"tasks.{name}")
    if not hasattr(t, "GUIDELINE"):
        t.GUIDELINE = (HERE / t.GUIDELINE_FILE).read_text(encoding="utf-8")
    return t
