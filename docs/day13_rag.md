# Day 13 — RAG Implementation and Evaluation

## Pipeline

The Bitext customer-support dataset is used as the knowledge base. The dataset is grouped into source sections using category and intent labels.

The pipeline is:

Bitext dataset → Grouped source sections → SentenceTransformer embeddings → Persistent ChromaDB vector store.

At query time, the following retrieval methods are used:

1. **Dense retrieval:** Finds semantically similar sections using embeddings.
2. **BM25 retrieval:** Finds relevant sections using keyword matching.
3. **Hybrid retrieval:** Combines dense and BM25 results using Reciprocal Rank Fusion (RRF).
4. **Reranking:** Uses a cross-encoder to rerank the hybrid retrieval results.

The agent uses the retrieved sections to generate answers with source citations.

## Retrieval Evaluation

A benchmark of 25 questions was created. Each question has one manually selected expected source section from the knowledge base.

Recall@5 is calculated by checking whether the expected source section appears in the top five retrieved results. The average score across all 25 questions is reported.

Since each question has one expected relevant section, Recall@5 is numerically equivalent to Hit Rate@5 in this experiment. This evaluation does not measure recall across all potentially relevant sections.

Run the following commands:

```powershell
python -m rag.ingest
python -m rag.evaluate
```

The evaluation results are saved in `rag/retrieval_metrics.csv` and `rag/retrieval_metrics.md`.

### Retrieval Results

| Method | Recall@5 |
|---|---:|
| Dense only | 1.000 |
| BM25 only | 0.920 |
| Hybrid RRF | 1.000 |
| Hybrid RRF + cross-encoder reranking | 1.000 |

Dense, hybrid, and reranked retrieval found the expected source section for all 25 questions. BM25 found the expected section for 23 out of 25 questions.

## Faithfulness Evaluation

Faithfulness is evaluated on 10 generated answers using a custom LLM judge.

The judge checks whether the claims in each answer are supported by the retrieved context. It returns a faithfulness score and identifies supported and unsupported claims.

Run:

```powershell
python -m rag.faithfulness
```

The results are saved in `rag/faithfulness_results.json`.

The experiment achieved:

- Average faithfulness score: 1.000
- Citation presence: 100%
- Answers evaluated: 10

These scores are automated judgments from the LLM and do not guarantee that every answer is objectively correct. Manual review is still important.

## Agent Integration

The RAG retrieval function is exposed to the agent as a `search_kb` tool.

The agent uses this tool to search the customer-support knowledge base and generates answers using the retrieved information. It is instructed to cite the source section IDs and avoid inventing information when the retrieved context is insufficient.

Run the agent with:

```powershell
python agent/day13_agent.py "How can I speak to a human support agent?"
```

The agent also includes the existing `get_customer` and `predict_churn` tools.

## Limitations

The Bitext dataset is a customer-support example dataset, not an official TelcoChurn policy database. Its responses should not be treated as verified company policies.

The retrieval evaluation uses one expected source section per question, so it does not measure how many of all potentially relevant sections are retrieved.

The faithfulness evaluation uses an LLM judge, so its scores are estimates and should be reviewed manually.