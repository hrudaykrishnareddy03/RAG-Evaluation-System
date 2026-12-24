# RAG Evaluation System

A tool-calling RAG agent that answers questions from a PDF, with an evaluation pipeline that scores its answers using DeepEval.

## How it works

1. PyMuPDF extracts paragraphs from the PDF.
2. `all-MiniLM-L6-v2` embeds them into an in-memory vector store.
3. A LangChain agent running `qwen3:4b` on Ollama calls a retrieval tool (top 3 chunks) and answers from them.
4. `eval_runner1.py` answers each test question and saves the answer with its retrieved chunks.
5. `eval_all_metrics.py` scores the results with DeepEval, using `gemini-3.5-flash-lite` as the judge. Progress is saved, so an interrupted run resumes where it stopped.

## Results

20 questions on a short PDF about penguins.

| Metric | Average |
|---|---|
| Faithfulness | 1.00 |
| Correctness (GEval) | 0.92 |
| Answer relevancy | 0.89 |
| Contextual relevancy | 0.37 |

Contextual relevancy is low, likely because three whole paragraphs are retrieved for every question, including text the question does not need. The test set is small and covers one document, so treat the scores as indicative.

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and a Gemini API key.

```bash
git clone https://github.com/hrudaykrishnareddy03/RAG-Evaluation-System.git
cd RAG-Evaluation-System
uv sync
ollama pull qwen3:4b
```

Create a `.env` file:

```
GOOGLE_API_KEY=your_key_here
```

## Run

```bash
uv run python eval_runner1.py      # writes results.jsonl
uv run python eval_all_metrics.py  # writes evaluated_results.jsonl
```
Before scoring newly generated answers, delete `eval_scores.json` so old scores are not reused.

## Evaluate your own RAG system

The evaluation pipeline can score any RAG system that exposes this function:

    def ask_question(question: str) -> str:
        # returns JSON: {"answer": "...", "context": ["chunk 1", "chunk 2"]}

1. Add your RAG code to its own folder.
2. In `eval_runner1.py`, point the import to it: `from your_rag.agent import ask_question`
3. Replace `eval_dataset.jsonl` with questions and expected answers for your documents. Each line has `question` and `expected_answer`.
4. Delete `eval_scores.json`, then run both evaluation scripts.

The bundled `RAG1` folder is a working example.
## Project structure

```
RAG1/                  agent, retrieval tool, indexing, PDF reader, prompt
pdfs/                  source document
eval_dataset.jsonl     questions and expected answers
eval_runner1.py        generates answers
eval_all_metrics.py    scores answers
```

## Next steps

- Try smaller chunks and a lower top-k to improve contextual relevancy
- Test on longer and more varied documents
- Add questions the PDF cannot answer
