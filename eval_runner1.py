from RAG1.agent import ask_question
import json

with open("eval_dataset.jsonl", "r", encoding="utf-8") as file:
    test_cases = [json.loads(line) for line in file]

    results = []
    for test_case in test_cases:
        question = test_case["question"]
        expected_answer = test_case["expected_answer"]

        answer = ask_question(question)

        print(f"Question: {question}")
        rag_result = ask_question(question)
        rag_result = json.loads(rag_result)
        result = {
            "question": question,
            "expected_answer": expected_answer,
            "actual_answer": rag_result["context"],
        }
        results.append(result)
        print(f"Answer: {rag_result['answer']}")

with open("results.jsonl", "w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result) + "\n")

print("\nDone! Results saved to results.jsonl.")