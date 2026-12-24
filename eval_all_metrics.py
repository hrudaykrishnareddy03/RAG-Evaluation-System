import json
import os

# Local models are slow, so turn off DeepEval's time limits (set before importing deepeval)
os.environ["DEEPEVAL_DISABLE_TIMEOUTS"] = "true"

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

judge = OllamaModel(model="qwen3:4b", temperature=0)

# async_mode=False sends one request at a time, which suits a 6 GB GPU
options = {"model": judge, "threshold": 0.7, "async_mode": True}

metrics = {
    "answer_relevancy": AnswerRelevancyMetric(**options),
    "faithfulness": FaithfulnessMetric(**options),
    "context_relevancy": ContextualRelevancyMetric(**options),
    "correctness": GEval(
        name="Correctness",
        criteria="Determine whether the actual output is factually correct based on the expected output.",
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        **options,
    ),
}

with open("results.jsonl", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

scores = {name: [] for name in metrics}

with open("evaluated_results.jsonl", "w", encoding="utf-8") as out:
    for i, result in enumerate(results):
        print(f"\nEvaluating result {i + 1}/{len(results)}...", flush=True)

        test_case = LLMTestCase(
            input=result["question"],
            actual_output=result["actual_answer"],
            expected_output=result["expected_answer"],
            retrieval_context=result["retrieval_context"],
        )

        row = dict(result)
        for name, metric in metrics.items():
            try:
                metric.measure(test_case)
                row[name] = metric.score
                scores[name].append(metric.score)
            except Exception as error:  # a small model can return invalid JSON
                row[name] = None
                print(f"{name} failed: {error}")
            print(f"{name}: {row[name]}", flush=True)

        out.write(json.dumps(row) + "\n")
        out.flush()

print("\nAverages")
for name, values in scores.items():
    if values:
        print(f"{name}: {sum(values) / len(values):.2f} ({len(values)}/{len(results)} scored)")
    else:
        print(f"{name}: no scores")