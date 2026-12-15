"""Evaluate recall@5 for dense, BM25, hybrid RRF, and hybrid + reranking."""
import json
from pathlib import Path
import csv

from rag.retriever import get_kb

RAG_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = RAG_DIR / "questions.json"
METRICS_CSV = RAG_DIR / "retrieval_metrics.csv"
METRICS_MD = RAG_DIR / "retrieval_metrics.md"
METHODS = ["dense", "bm25", "hybrid", "hybrid_rerank"]


def recall_at_k(results, expected_id, k=5):
    retrieved = {item["section_id"] for item in results[:k]}
    return 1.0 if expected_id in retrieved else 0.0


def main():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if len(questions) != 25:
        raise ValueError(f"Expected exactly 25 evaluation questions; found {len(questions)}")

    kb = get_kb()
    rows = []
    per_question = []

    for index, item in enumerate(questions, start=1):
        q = item["question"]
        expected = item["expected_section"]
        if expected not in kb.by_id:
            raise ValueError(
                f"Expected section {expected!r} for question {index} is missing from KB. "
                "Check the dataset's category/intent labels."
            )
        scores = {}
        for method in METHODS:
            hits = kb.search(q, top_k=5, method=method)
            scores[method] = recall_at_k(hits, expected, 5)
        per_question.append({
            "question_id": index,
            "question": q,
            "expected_section": expected,
            **scores
        })

    for method in METHODS:
        rows.append({
            "method": method,
            "questions": len(questions),
            "recall_at_5": sum(x[method] for x in per_question) / len(per_question)
        })

    with METRICS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "questions", "recall_at_5"])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Retrieval evaluation",
        "",
        "Recall@5 = proportion of questions for which the expected source section appears in the top five.",
        "",
        "| Method | Questions | Recall@5 |",
        "|---|---:|---:|"
    ]
    for row in rows:
        lines.append(f"| {row['method']} | {row['questions']} | {row['recall_at_5']:.3f} |")
    lines += ["", "## Per-question results", "",
              "| # | Expected section | Dense | BM25 | Hybrid | Hybrid + rerank |",
              "|---:|---|---:|---:|---:|---:|"]
    for item in per_question:
        lines.append(
            f"| {item['question_id']} | `{item['expected_section']}` | "
            f"{int(item['dense'])} | {int(item['bm25'])} | "
            f"{int(item['hybrid'])} | {int(item['hybrid_rerank'])} |"
        )
    METRICS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:10]))
    print(f"\nSaved {METRICS_CSV} and {METRICS_MD}")


if __name__ == "__main__":
    main()
