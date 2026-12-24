import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)  # read GOOGLE_API_KEY from .env

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

MODEL = "gemini-3.5-flash-lite"
SCORES = Path("eval_scores.json")  # progress is kept here between runs

if not os.getenv("GOOGLE_API_KEY"):
    sys.exit("Add GOOGLE_API_KEY=your_key to the .env file first.")

judge = GeminiModel(model=MODEL, api_key=os.environ["GOOGLE_API_KEY"], temperature=0)
options = {"model": judge, "threshold": 0.7, "async_mode": False}

metrics = {
    "answer_relevancy": AnswerRelevancyMetric(include_reason=False, **options),
    "faithfulness": FaithfulnessMetric(include_reason=False, **options),
    "context_relevancy": ContextualRelevancyMetric(include_reason=False, **options),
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


def is_rate_limit(error):
    # DeepEval may wrap the real API error after its own retries
    last = getattr(error, "last_attempt", None)
    text = repr(error) + (repr(last.exception()) if last else "")
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def save(scores):
    SCORES.write_text(json.dumps(scores, indent=2), encoding="utf-8")


def measure(metric, test_case):
    for attempt in range(3):
        try:
            metric.measure(test_case)
            return metric.score
        except Exception as error:
            if not is_rate_limit(error):
                raise
            if attempt < 2:
                print("  rate limited, waiting 60 seconds...", flush=True)
                time.sleep(60)
    sys.exit("\nQuota used up. Progress is saved. Run the same command again later.")


with open("results.jsonl", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

scores = json.loads(SCORES.read_text(encoding="utf-8")) if SCORES.exists() else {}

for i, result in enumerate(results):
    question = result["question"]
    done = scores.setdefault(question, {})
    test_case = LLMTestCase(
        input=question,
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=result["retrieval_context"],
    )
    print(f"\nQuestion {i + 1}/{len(results)}", flush=True)

    for name, metric in metrics.items():
        if name not in done:  # finished scores are never requested again
            try:
                done[name] = measure(metric, test_case)
                save(scores)
            except Exception as error:
                print(f"  {name} failed, will retry next run: {error}")
                continue
        print(f"  {name}: {done[name]}", flush=True)

# Write the final files from whatever has been scored so far
with open("evaluated_results.jsonl", "w", encoding="utf-8") as out:
    for result in results:
        out.write(json.dumps({**result, **scores.get(result["question"], {})}) + "\n")

print("\nAverages")
for name in metrics:
    values = [s[name] for s in scores.values() if name in s]
    if values:
        print(f"{name}: {sum(values) / len(values):.2f} ({len(values)}/{len(results)} scored)")