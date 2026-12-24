import json

from RAG1.agent import ask_question

with open("eval_dataset.jsonl", encoding="utf-8") as f:
    test_cases = [json.loads(line) for line in f if line.strip()]


with open("results.jsonl", "w", encoding="utf-8") as out:
    for case in test_cases:
        question = case["question"]
        print(f"Question: {question}", flush=True)

        rag = json.loads(ask_question(question))
        print(f"Answer: {rag['answer']}\n", flush=True)

        out.write(json.dumps({
            "question": question,
            "expected_answer": case["expected_answer"],
            "actual_answer": rag["answer"],
            "retrieval_context": rag["context"],
        }) + "\n")
        out.flush()

print("Done")