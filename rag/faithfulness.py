
"""Generate grounded answers and evaluate faithfulness with an LLM judge."""
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from rag.retriever import get_kb

ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    max_retries=2,
    timeout=90
)

MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
OUTPUT = RAG_DIR / "faithfulness_results.json"


def ask_llm(system, user):
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                temperature=0
            )
            return response.choices[0].message.content or ""

        except RateLimitError:
            if attempt == 3:
                raise

            wait = 20 * (2 ** attempt)
            print(f"Rate limit reached. Waiting {wait} seconds...")
            time.sleep(wait)


def parse_json(text):
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError(f"Judge did not return JSON: {text}")
    return json.loads(match.group(0))


def save_results(results):
    completed = [
        x for x in results
        if x.get("faithfulness_score") is not None
    ]

    output = {
        "model": MODEL,
        "evaluator": "Custom LLM Judge",
        "answers_evaluated": len(completed),
        "average_faithfulness": (
            sum(x["faithfulness_score"] for x in completed) / len(completed)
            if completed else None
        ),
        "citation_rate": (
            sum(x["citation_present"] for x in completed) / len(completed)
            if completed else None
        ),
        "results": results
    }

    OUTPUT.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def main():
    questions = json.loads(
        (RAG_DIR / "questions.json").read_text(encoding="utf-8")
    )[:10]

    results = []

    if OUTPUT.exists():
        saved = json.loads(OUTPUT.read_text(encoding="utf-8"))
        results = saved.get("results", [])

    saved_by_question = {
        x["question"]: x for x in results
    }

    kb = get_kb()

    for number, item in enumerate(questions, start=1):
        question = item["question"]
        result = saved_by_question.get(question)

        if result and result.get("faithfulness_score") is not None:
            print(f"{number}/10 already completed.")
            continue

        # Reuse a saved answer if its judge call previously failed.
        if result and result.get("answer"):
            answer = result["answer"]
            context = result["context"]
            citation_ok = result["citation_present"]
        else:
            hits = kb.search(
                question,
                top_k=5,
                method="hybrid_rerank"
            )

            context = "\n\n".join(
                f"[{h['section_id']}]\n{h['text']}" for h in hits
            )

            answer = ask_llm(
                "Answer using ONLY the supplied knowledge-base context. "
                "If the context does not contain the answer, say so. "
                "Cite every factual statement with its exact section ID "
                "in square brackets.",
                f"Question: {question}\n\nKnowledge-base context:\n{context}"
            )

            citation_ok = any(
                f"[{h['section_id']}]" in answer for h in hits
            )

            result = {
                "question": question,
                "expected_section": item["expected_section"],
                "context": context,
                "answer": answer,
                "judge": None,
                "citation_present": citation_ok,
                "faithfulness_score": None
            }

            saved_by_question[question] = result
            results = list(saved_by_question.values())
            save_results(results)

        judge_raw = ask_llm(
            "You are a strict RAG faithfulness evaluator. Judge only whether "
            "the answer's factual claims are supported by the supplied context. "
            "Ignore writing style. Return JSON only: "
            '{"score": 0.0, "supported_claims": 0, '
            '"unsupported_claims": 0, "reason": "..."}. '
            "Score must be between 0 and 1.",
            f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
        )

        judged = parse_json(judge_raw)
        score = max(0.0, min(1.0, float(judged["score"])))

        result["judge"] = judged
        result["faithfulness_score"] = score

        saved_by_question[question] = result
        results = list(saved_by_question.values())
        save_results(results)

        print(
            f"{number}/10 faithfulness={score:.2f} "
            f"citation={citation_ok}"
        )

    completed = [
        x for x in results
        if x.get("faithfulness_score") is not None
    ]

    if completed:
        average = sum(
            x["faithfulness_score"] for x in completed
        ) / len(completed)

        citation_rate = sum(
            x["citation_present"] for x in completed
        ) / len(completed)

        print(f"\nAverage faithfulness: {average:.3f}")
        print(f"Citation rate: {citation_rate:.1%}")
        print(f"Evaluated: {len(completed)}/10")

    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
