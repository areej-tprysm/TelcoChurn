# Day 13 — Retrieval-Augmented Generation (RAG)

## Design

- Source corpus: `bitext/Bitext-customer-support-llm-chatbot-training-dataset`.
- A source section is one `(category, intent)` pair, e.g. `CONTACT::contact_human_agent`.
- Each section contains up to eight real instruction/response examples from the dataset.
- ChromaDB persists normalized `all-MiniLM-L6-v2` embeddings in `rag/chroma/`.
- BM25 provides lexical retrieval.
- Hybrid retrieval uses Reciprocal Rank Fusion (RRF), which combines ranks rather than incomparable raw scores.
- Reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2` on the hybrid candidate set.
- `questions.json` contains 25 questions with manually assigned expected source sections.
- `evaluate.py` measures section-level recall@5.
- `faithfulness.py` generates 10 answers and scores their support with a custom LLM judge.
- `agent/day13_agent.py` exposes retrieval as `search_kb` and returns source IDs for citations.

The dataset contains examples, not an authoritative company policy manual. Answers must not invent policy details that are absent from the retrieved examples.

## Install

From the repository root, with the project's `.venv` activated:

```powershell
pip install chromadb sentence-transformers rank_bm25 datasets openai python-dotenv pandas requests
```

## Run in this order

```powershell
python -m rag.ingest
python -m rag.evaluate
python -m rag.faithfulness
python agent/day13_agent.py "How can I speak to a human support agent?"
```

The first run downloads the embedding and reranker models. Keep the Chroma directory local; do not commit model/vector cache files.

## Outputs

- `rag/data/kb_sections.jsonl`: inspectable source sections and stable IDs.
- `rag/chroma/`: persistent vector database (local generated data).
- `rag/retrieval_metrics.csv` and `rag/retrieval_metrics.md`: measured retrieval results.
- `rag/faithfulness_results.json`: 10 judged answers, scores, and citation checks.

## Metric definition

For each question there is one expected source section. Recall@5 is 1 if that expected section appears among the first five retrieved sections, otherwise 0. Overall recall@5 is the mean across all 25 questions. This is a section-retrieval metric, not answer accuracy.

## Notes

- `hybrid_rerank` retrieves candidates using dense + BM25 RRF and then reorders those candidates with a cross-encoder.
- The faithfulness judge is an LLM-based estimate, not a human ground-truth evaluation. Review low-scoring examples manually.
- `agent/day13_agent.py` is a Day 13 RAG-enabled agent entry point; the original Day 11 loop remains available unchanged.
- Do not commit `.env`, `rag/chroma/`, or downloaded model caches.
