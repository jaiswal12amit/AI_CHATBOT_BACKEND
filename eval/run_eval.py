"""Fills the Level 1 table. Start the API, upload your documents, then run:
python eval/run_eval.py"""
import json
import os
from pathlib import Path

import requests
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

API = os.getenv("API_URL", "http://localhost:8000")
MODES = {"Vector only": ("vector", False), "Keyword only": ("keyword", False),
         "Hybrid": ("hybrid", False), "Hybrid + reranker": ("hybrid", True)}

judge = GeminiModel(model=os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite"),
                    api_key=os.environ["GOOGLE_API_KEY"])
questions = json.loads(Path(__file__).with_name("questions.json").read_text())
print("| Mode | Contextual Precision | Contextual Recall |\n|---|---|---|")
for label, (mode, use_rerank) in MODES.items():
    totals = [0.0, 0.0]
    for q in questions:
        r = requests.post(f"{API}/api/search", timeout=300, json={
            "question": q["question"], "mode": mode, "rerank": use_rerank})
        r.raise_for_status()
        case = LLMTestCase(input=q["question"], actual_output=q["expected"],
                           expected_output=q["expected"],
                           retrieval_context=[c["text"] for c in r.json()] or ["nothing"])
        for i, metric in enumerate((ContextualPrecisionMetric(model=judge),
                                    ContextualRecallMetric(model=judge))):
            metric.measure(case)
            totals[i] += metric.score
    print(f"| {label} | {totals[0]/len(questions):.2f} | {totals[1]/len(questions):.2f} |")
