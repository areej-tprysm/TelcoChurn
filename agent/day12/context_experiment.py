
import os
import json
import time
from pathlib import Path
from collections import Counter

from datasets import load_dataset
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "agent" / "day12"
OUT.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL")
)

MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
BATCH_SIZE = 2
TOTAL_TICKETS = 50

SYSTEM = (
    "You are a customer support analyst. Analyze the provided tickets. "
    "Identify categories, intents and recurring issues. "
    "Use only the supplied evidence. Keep findings concise."
)

TASK = "Review these 50 customer support examples and identify recurring issues."


def load_sample():
    df = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        split="train"
    ).to_pandas()

    sample = df.sample(n=50, random_state=42).reset_index()

    return [
        {
            "ticket_id": int(row["index"]),
            "instruction": row["instruction"],
            "category": row["category"],
            "intent": row["intent"]
        }
        for _, row in sample.iterrows()
    ]


def call_model(messages):
    for attempt in range(4):
        try:
            return client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0
            )
        except RateLimitError:
            if attempt == 3:
                raise
            wait = 60 * (attempt + 1)
            print(f"Rate limit. Waiting {wait} seconds...")
            time.sleep(wait)


def usage_data(response):
    usage = response.usage
    if not usage:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "cached_tokens": None
        }

    details = getattr(usage, "prompt_tokens_details", None)

    return {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "cached_tokens": (
            getattr(details, "cached_tokens", None)
            if details else None
        )
    }


def run_experiment(mode, tickets):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TASK}
    ]

    notes = []
    turns = []
    total_input = 0
    total_output = 0
    total_cached = 0

    notes_path = OUT / f"{mode}_diverse_notes.md"
    results_path = OUT / f"{mode}_diverse_results.json"

    if notes_path.exists():
        notes_path.unlink()

    for offset in range(0, TOTAL_TICKETS, BATCH_SIZE):
        batch = tickets[offset:offset + BATCH_SIZE]

        batch_text = json.dumps(batch)

        if mode == "baseline":
            messages.append({
                "role": "user",
                "content": "Analyze this ticket batch:\n" + batch_text
            })
            request_messages = messages

        else:
            request_messages = [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": (
                        TASK
                        + "\nPrevious findings:\n"
                        + "\n".join(notes)
                        + "\nAnalyze this new batch:\n"
                        + batch_text
                    )
                }
            ]

        start = time.time()
        response = call_model(request_messages)
        elapsed = round(time.time() - start, 2)

        answer = response.choices[0].message.content or ""
        usage = usage_data(response)

        if usage["input_tokens"] is not None:
            total_input += usage["input_tokens"]
            total_output += usage["output_tokens"] or 0
            total_cached += usage["cached_tokens"] or 0

        if mode == "baseline":
            messages.append({
                "role": "assistant",
                "content": answer
            })
        else:
            notes.append(answer)
            notes_path.write_text(
                "\n\n".join(notes),
                encoding="utf-8"
            )

        turns.append({
            "batch": offset // BATCH_SIZE + 1,
            "ticket_ids": [x["ticket_id"] for x in batch],
            **usage,
            "seconds": elapsed
        })

        # Save progress after each batch.
        result = {
            "mode": mode,
            "model": MODEL,
            "tickets_reviewed": min(offset + BATCH_SIZE, TOTAL_TICKETS),
            "batches_completed": len(turns),
            "input_tokens": total_input,
            "output_tokens": total_output,
            "total_tokens": total_input + total_output,
            "cached_tokens": total_cached,
            "turns": turns
        }

        results_path.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        print(
            f"{mode}: batch {len(turns)}/25 | "
            f"input: {usage['input_tokens']} | "
            f"output: {usage['output_tokens']}"
        )

        if mode == "baseline":
            time.sleep(2)

    # Generate final report.
    final_context = (
        json.dumps(messages, default=str)
        if mode == "baseline"
        else "\n".join(notes)
    )

    final_response = call_model([
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": "Write the final findings report:\n" + final_context
        }
    ])

    final_answer = final_response.choices[0].message.content or ""
    final_usage = usage_data(final_response)

    if final_usage["input_tokens"] is not None:
        total_input += final_usage["input_tokens"]
        total_output += final_usage["output_tokens"] or 0
        total_cached += final_usage["cached_tokens"] or 0

    result.update({
        "input_tokens": total_input,
        "output_tokens": total_output,
        "total_tokens": total_input + total_output,
        "cached_tokens": total_cached,
        "final_answer": final_answer
    })

    input_rate = os.getenv("INPUT_COST_PER_1M")
    output_rate = os.getenv("OUTPUT_COST_PER_1M")

    if input_rate is not None and output_rate is not None:
        result["estimated_cost_usd"] = (
            total_input * float(input_rate)
            + total_output * float(output_rate)
        ) / 1_000_000
    else:
        result["estimated_cost_usd"] = None

    results_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(f"\n{mode} completed: {total_input + total_output} tokens")

    return result


if __name__ == "__main__":
    tickets = load_sample()

    print("Sample categories:", Counter(x["category"] for x in tickets))
    print("Sample intents:", Counter(x["intent"] for x in tickets))

    baseline = run_experiment("baseline", tickets)
    optimized = run_experiment("optimized", tickets)

    comparison = {
        "sample_size": 50,
        "random_state": 42,
        "baseline_tokens": baseline["total_tokens"],
        "optimized_tokens": optimized["total_tokens"],
        "baseline_cached_tokens": baseline["cached_tokens"],
        "optimized_cached_tokens": optimized["cached_tokens"]
    }

    (OUT / "diverse_comparison.json").write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8"
    )

    print("\nComparison:")
    print(json.dumps(comparison, indent=2))
