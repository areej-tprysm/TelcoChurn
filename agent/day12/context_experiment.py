
import os
import json
import time
import re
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
COMPACT_EVERY = 5


SYSTEM = """
You are a customer support ticket classification analyst.

For every supplied ticket:
1. Predict its category.
2. Predict its intent.
3. Identify recurring customer issues across the supplied tickets.

Use only the ticket message as evidence.
Do not guess missing information.

IMPORTANT CLASSIFICATION RULES:
- You MUST select the category from the exact allowed categories below.
- You MUST select the intent from the exact allowed intents below.
- Do not use alternative names, descriptions, or synonyms.
- Return the exact spelling shown below.

Allowed categories:
ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE,
ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION

Allowed intents:
cancel_order, change_order, change_shipping_address,
check_cancellation_fee, check_invoice, check_payment_methods,
check_refund_policy, complaint, contact_customer_service,
contact_human_agent, create_account, delete_account,
delivery_options, delivery_period, edit_account, get_invoice,
get_refund, newsletter_subscription, payment_issue,
place_order, recover_password, registration_problems,
review, set_up_shipping_address, switch_account,
track_order, track_refund

Return ONLY valid JSON in this exact structure:
{
  "predictions": [
    {
      "ticket_id": 123,
      "category": "CONTACT",
      "intent": "contact_human_agent"
    }
  ],
  "recurring_issues": [
    "Short description of a recurring issue"
  ]
}
"""

TASK = (
    "You are reviewing a 50-ticket customer support dataset in batches. "
    "Analyze this batch as part of the overall review. "
    "Return the category and intent predictions for each ticket, "
    "and identify recurring issues visible in this batch."
)

def load_sample():
    df = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        split="train"
    ).to_pandas()

    sample = df.sample(
        n=TOTAL_TICKETS,
        random_state=42
    ).reset_index()

    return [
        {
            "ticket_id": int(row["index"]),
            "instruction": str(row["instruction"]),
            "category": str(row["category"]),
            "intent": str(row["intent"])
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
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0
        }

    details = getattr(usage, "prompt_tokens_details", None)

    return {
        "input_tokens": usage.prompt_tokens or 0,
        "output_tokens": usage.completion_tokens or 0,
        "cached_tokens": (
            getattr(details, "cached_tokens", 0) or 0
            if details else 0
        )
    }


def add_usage(totals, usage):
    totals["input_tokens"] += usage["input_tokens"]
    totals["output_tokens"] += usage["output_tokens"]
    totals["cached_tokens"] += usage["cached_tokens"]


def parse_model_json(answer):
    """Parse JSON, including when the model wraps it in code fences."""
    cleaned = answer.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to recover a JSON object from surrounding text.
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start != -1 and end > start:
            return json.loads(cleaned[start:end + 1])

        raise ValueError("Model did not return valid JSON.")


def compact_notes(notes):
    response = call_model([
        {"role": "system", "content": (
            "You maintain concise working memory for a ticket analysis. "
            "Preserve useful findings and recurring issues. "
            "Remove repetition. Do not invent facts or claim ground-truth "
            "labels. Return concise notes only."
        )},
        {
            "role": "user",
            "content": (
                "Compact these previous batch findings into working memory:\n\n"
                + "\n\n".join(notes)
            )
        }
    ])

    summary = response.choices[0].message.content or ""
    usage = usage_data(response)

    return summary, usage


def normalize(value):
    return str(value or "").strip().lower()


def evaluate_predictions(tickets, predictions):
    """Compare model predictions with labels kept locally."""
    truth = {
        ticket["ticket_id"]: ticket
        for ticket in tickets
    }

    predicted_by_id = {}

    for prediction in predictions:
        try:
            ticket_id = int(prediction["ticket_id"])
            predicted_by_id[ticket_id] = prediction
        except (KeyError, TypeError, ValueError):
            continue

    category_correct = 0
    intent_correct = 0
    evaluated = 0
    missing_predictions = []

    for ticket_id, ticket in truth.items():
        prediction = predicted_by_id.get(ticket_id)

        if prediction is None:
            missing_predictions.append(ticket_id)
            continue

        evaluated += 1

        if normalize(prediction.get("category")) == normalize(
            ticket["category"]
        ):
            category_correct += 1

        if normalize(prediction.get("intent")) == normalize(
            ticket["intent"]
        ):
            intent_correct += 1

    return {
        "tickets_in_sample": len(tickets),
        "tickets_with_predictions": evaluated,
        "missing_prediction_ticket_ids": missing_predictions,
        "category_correct": category_correct,
        "category_accuracy": round(
            category_correct / len(tickets), 4
        ) if tickets else None,
        "intent_correct": intent_correct,
        "intent_accuracy": round(
            intent_correct / len(tickets), 4
        ) if tickets else None
    }


def estimate_cost(totals):
    input_rate = os.getenv("INPUT_COST_PER_1M")
    output_rate = os.getenv("OUTPUT_COST_PER_1M")
    cached_rate = os.getenv("INPUT_CACHED_COST_PER_1M")

    if input_rate is None or output_rate is None:
        return None

    input_rate = float(input_rate)
    output_rate = float(output_rate)

    cached_tokens = min(
        totals["cached_tokens"],
        totals["input_tokens"]
    )
    uncached_tokens = totals["input_tokens"] - cached_tokens

    # If no cached-token rate is configured, use the regular input rate.
    # This is a conservative estimate, not a cache-discounted estimate.
    cached_rate = (
        float(cached_rate)
        if cached_rate is not None
        else input_rate
    )

    input_cost = (
        uncached_tokens * input_rate
        + cached_tokens * cached_rate
    ) / 1_000_000

    output_cost = (
        totals["output_tokens"] * output_rate
    ) / 1_000_000

    return round(input_cost + output_cost, 8)


def run_experiment(mode, tickets, resume=False):
    is_optimized = mode == "optimized"

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TASK}
    ]

   
    notes_path = (
        OUT / "notes.md"
        if is_optimized
        else OUT / "baseline_notes.md"
    )
    results_path = OUT / f"{mode}_diverse_results.json"

    if resume and results_path.exists():
        saved = json.loads(
            results_path.read_text(encoding="utf-8")
        )

        turns = saved["turns"]
        predictions = saved["predictions"]
        compaction_events = saved["compaction_events"]

        totals = {
            "input_tokens": saved["input_tokens"],
            "output_tokens": saved["output_tokens"],
            "cached_tokens": saved["cached_tokens"]
        }

        saved_notes = notes_path.read_text(encoding="utf-8")
        saved_notes = saved_notes.removeprefix(
            "# Agent Working Notes\n\n"
        )
        notes = [saved_notes] if saved_notes.strip() else []

        print(f"Resuming {mode} from batch {len(turns) + 1}")

    else:
        notes = []
        turns = []
        predictions = []
        compaction_events = []

        totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0
        }

        if notes_path.exists():
            notes_path.unlink()

    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0
    }

    notes_path = (
        OUT / "notes.md"
        if is_optimized
        else OUT / "baseline_notes.md"
    )

    results_path = OUT / f"{mode}_diverse_results.json"

    if notes_path.exists():
        notes_path.unlink()

    total_batches = (
        len(tickets) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for offset in range(
    len(turns) * BATCH_SIZE,
    len(tickets),
    BATCH_SIZE
):
        batch = tickets[offset:offset + BATCH_SIZE]
        batch_number = len(turns) + 1

        # IMPORTANT:
        # Ground-truth category and intent stay local.
        # The model receives only the ticket ID and customer message.
        model_batch = [
            {
                "ticket_id": ticket["ticket_id"],
                "instruction": ticket["instruction"]
            }
            for ticket in batch
        ]

        batch_text = json.dumps(
            model_batch,
            ensure_ascii=False
        )

        if mode == "baseline":
            messages.append({
                "role": "user",
                "content": (
                    "Analyze this ticket batch:\n" + batch_text
                )
            })

            request_messages = messages

        else:
            request_messages = [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": (
                        TASK
                        + "\n\nPrevious findings:\n"
                        + "\n".join(notes)
                        + "\n\nAnalyze this new batch:\n"
                        + batch_text
                    )
                }
            ]

        start = time.time()
        response = call_model(request_messages)
        elapsed = round(time.time() - start, 2)

        answer = response.choices[0].message.content or ""
        usage = usage_data(response)

        add_usage(totals, usage)

        # Parse and store predictions for later evaluation.
        parse_error = None

        try:
            parsed = parse_model_json(answer)

            batch_predictions = parsed.get("predictions", [])

            if not isinstance(batch_predictions, list):
                batch_predictions = []

            predictions.extend(batch_predictions)

            recurring_issues = parsed.get(
                "recurring_issues", []
            )

            if not isinstance(recurring_issues, list):
                recurring_issues = []

        except (ValueError, json.JSONDecodeError, AttributeError) as exc:
            batch_predictions = []
            recurring_issues = []
            parse_error = str(exc)

        if mode == "baseline":
            # Preserve the full conversation history.
            messages.append({
                "role": "assistant",
                "content": answer
            })

        else:
            # Keep findings, not the entire conversation.
            notes.append(answer)

            # Compact the scratchpad after every 5 batches.
            if batch_number % COMPACT_EVERY == 0:
                summary, compact_usage = compact_notes(notes)

                add_usage(totals, compact_usage)

                compaction_events.append({
                    "after_batch": batch_number,
                    **compact_usage
                })

                notes = [summary]

                print(
                    f"Compacted notes after batch {batch_number}"
                )

            notes_path.write_text(
                "# Agent Working Notes\n\n"
                + "\n\n".join(notes),
                encoding="utf-8"
            )

        turns.append({
            "batch": batch_number,
            "ticket_ids": [
                ticket["ticket_id"] for ticket in batch
            ],
            **usage,
            "seconds": elapsed,
            "predictions_returned": len(batch_predictions),
            "parse_error": parse_error
        })

        result = {
            "mode": mode,
            "model": MODEL,
            "tickets_reviewed": min(
                offset + BATCH_SIZE,
                len(tickets)
            ),
            "batches_completed": len(turns),
            "input_tokens": totals["input_tokens"],
            "output_tokens": totals["output_tokens"],
            "total_tokens": (
                totals["input_tokens"] + totals["output_tokens"]
            ),
            "cached_tokens": totals["cached_tokens"],
            "compaction_calls": len(compaction_events),
            "compaction_events": compaction_events,
            "turns": turns,
            "predictions": predictions
        }

        results_path.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        print(
            f"{mode}: batch {batch_number}/{total_batches} | "
            f"input: {usage['input_tokens']} | "
            f"output: {usage['output_tokens']} | "
            f"predictions: {len(batch_predictions)}"
        )

        if mode == "baseline":
            time.sleep(2)

    # Generate the final findings report.
    if mode == "baseline":
        final_context = json.dumps(messages, ensure_ascii=False)
    else:
        final_context = "\n\n".join(notes)

    final_response = call_model([
        {"role": "system", "content": (
            "Summarize the ticket analysis findings. "
            "Use only the evidence provided. "
            "Do not invent categories, intents, or ticket details."
        )},
        {
            "role": "user",
            "content": (
                "Write the final findings report using this evidence:\n"
                + final_context
            )
        }
    ])

    final_answer = (
        final_response.choices[0].message.content or ""
    )

    final_usage = usage_data(final_response)
    add_usage(totals, final_usage)

    evaluation = evaluate_predictions(tickets, predictions)

    result.update({
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
        "total_tokens": (
            totals["input_tokens"] + totals["output_tokens"]
        ),
        "cached_tokens": totals["cached_tokens"],
        "compaction_calls": len(compaction_events),
        "compaction_events": compaction_events,
        "final_report_usage": final_usage,
        "final_answer": final_answer,
        "evaluation": evaluation,
        "estimated_cost_usd": estimate_cost(totals)
    })

    results_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(
        f"\n{mode} completed: "
        f"{result['total_tokens']} total tokens"
    )
    print("Category accuracy:", evaluation["category_accuracy"])
    print("Intent accuracy:", evaluation["intent_accuracy"])

    return result


if __name__ == "__main__":
    tickets = load_sample()

    print("Sample size:", len(tickets))
    print(
        "Sample categories:",
        Counter(ticket["category"] for ticket in tickets)
    )
    print(
        "Sample intents:",
        Counter(ticket["intent"] for ticket in tickets)
    )
    baseline_path = OUT / "baseline_diverse_results.json"

    baseline = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )

    print("Using saved completed baseline.")

    optimized = run_experiment(
        "optimized",
        tickets,
        resume=True
    )
    
    baseline_tokens = baseline["total_tokens"]
    optimized_tokens = optimized["total_tokens"]

    if baseline_tokens:
        saving_percent = (
            (baseline_tokens - optimized_tokens)
            / baseline_tokens
        ) * 100
    else:
        saving_percent = None

    comparison = {
        "sample_size": len(tickets),
        "random_state": 42,
        "batch_size": BATCH_SIZE,
        "total_batches": (
            len(tickets) + BATCH_SIZE - 1
        ) // BATCH_SIZE,

        "baseline_tokens": baseline_tokens,
        "optimized_tokens": optimized_tokens,
        "tokens_saved": baseline_tokens - optimized_tokens,
        "saving_percent": (
            round(saving_percent, 2)
            if saving_percent is not None else None
        ),

        "baseline_input_tokens": baseline["input_tokens"],
        "baseline_output_tokens": baseline["output_tokens"],
        "optimized_input_tokens": optimized["input_tokens"],
        "optimized_output_tokens": optimized["output_tokens"],

        "baseline_cached_tokens": baseline["cached_tokens"],
        "optimized_cached_tokens": optimized["cached_tokens"],

        "baseline_cost_usd": baseline["estimated_cost_usd"],
        "optimized_cost_usd": optimized["estimated_cost_usd"],

        "baseline_category_accuracy": (
            baseline["evaluation"]["category_accuracy"]
        ),
        "optimized_category_accuracy": (
            optimized["evaluation"]["category_accuracy"]
        ),
        "baseline_intent_accuracy": (
            baseline["evaluation"]["intent_accuracy"]
        ),
        "optimized_intent_accuracy": (
            optimized["evaluation"]["intent_accuracy"]
        ),

        "optimized_compaction_calls": optimized["compaction_calls"]
    }

    (OUT / "diverse_comparison.json").write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL COMPARISON:")
    print(json.dumps(comparison, indent=2))
