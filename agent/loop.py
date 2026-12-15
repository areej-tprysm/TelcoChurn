
import os
import json
import logging
from pathlib import Path
import time
import pandas as pd
import requests
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.search import load_tickets, TEXT_COL, LABEL_COL

# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL")
)
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

MAX_ITERATIONS = 5
API_URL = "http://127.0.0.1:8000/predict"

logging.basicConfig(
    filename=ROOT / "agent" / "agent.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

# ---------------- TOOL 1: CUSTOMER LOOKUP ----------------

CUSTOMERS = pd.read_csv(
    ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

def get_customer(customer_id):
    row = CUSTOMERS[
        CUSTOMERS["customerID"].astype(str) == str(customer_id)
    ]

    if row.empty:
        return {"error": "Customer not found"}

    customer = row.iloc[0].drop(
        ["customerID", "Churn"], errors="ignore"
    ).to_dict()

    return customer


# ---------------- TOOL 2: CHURN PREDICTION ----------------

def predict_churn(customer):
    response = requests.post(
        API_URL,
        json=customer,
        timeout=20
    )
    response.raise_for_status()
    return response.json()


# ---------------- TOOL 3: TICKET SEARCH ----------------

TICKETS = load_tickets()
VECTOR = TfidfVectorizer(stop_words="english")
TICKET_MATRIX = VECTOR.fit_transform(
    TICKETS[TEXT_COL].fillna("").astype(str)
)

def search_tickets(query):
    query_vector = VECTOR.transform([query])
    scores = cosine_similarity(
        query_vector, TICKET_MATRIX
    ).flatten()

    best_indices = scores.argsort()[-3:][::-1]

    results = []
    for index in best_indices:
        results.append({
            "ticket": str(TICKETS.iloc[index][TEXT_COL]),
            "category": str(TICKETS.iloc[index][LABEL_COL]),
            "similarity": round(float(scores[index]), 3)
        })

    return results


# ---------------- TOOL DEFINITIONS ----------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Get customer details using customer ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"}
                },
                "required": ["customer_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "predict_churn",
            "description": "Predict churn using customer details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer": {"type": "object"}
                },
                "required": ["customer"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_tickets",
            "description": "Find similar customer support tickets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    }
]

# Python functions that actually execute the tools
FUNCTIONS = {
    "get_customer": get_customer,
    "predict_churn": predict_churn,
    "search_tickets": search_tickets
}

# ---------------- TOOL-RESULT TRIMMING ----------------

def trim_tool_result(name, result):
    """
    Reduce unnecessary tool output before sending it back to the LLM.
    The original result is still saved in the transcript.
    """

    if name == "search_tickets" and isinstance(result, list):
        trimmed = []

        for ticket in result:
            trimmed.append({
                "ticket": str(ticket.get("ticket", ""))[:180],
                "category": ticket.get("category"),
                "similarity": ticket.get("similarity")
            })

        return trimmed

    # Customer details must remain complete because predict_churn
    # needs the original customer features.
    # Prediction results are also preserved.
    return result


def get_result_size(result):
    """Measure the serialized result size in characters."""
    return len(json.dumps(result, default=str, ensure_ascii=False))


# ---------------- AGENT LOOP ----------------


def run_agent(question):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a telecom customer support assistant. "
                "Use tools when needed. Never invent customer data "
                "or predictions. Get customer details before predicting "
                "churn. Explain results clearly. Ask for missing IDs."
            )
        },
        {"role": "user", "content": question}
    ]

    input_tokens = 0
    output_tokens = 0
    transcript = []

    total_original_chars = 0
    total_sent_chars = 0
    total_tool_calls = 0

    for step in range(MAX_ITERATIONS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0
        )

        usage = response.usage
        if usage:
            input_tokens += usage.prompt_tokens
            output_tokens += usage.completion_tokens

        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            answer = message.content or "No answer returned."
            transcript.append({"final_answer": answer})
            break

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            logging.info("Step %s: calling %s", step + 1, name)

            if name not in FUNCTIONS:
                result = {"error": "Tool not allowed"}
            else:
                try:
                    result = FUNCTIONS[name](**arguments)
                except Exception as error:
                    result = {"error": str(error)}

            # Measure original result
            raw_size = get_result_size(result)

            # Trim result before sending it to the LLM
            trimmed_result = trim_tool_result(name, result)
            trimmed_size = get_result_size(trimmed_result)

            total_original_chars += raw_size
            total_sent_chars += trimmed_size
            total_tool_calls += 1

            # Preserve original result in transcript
            transcript.append({
                "step": step + 1,
                "tool": name,
                "arguments": arguments,
                "result": result,
                "original_result_chars": raw_size,
                "sent_result_chars": trimmed_size,
                "characters_saved": raw_size - trimmed_size
            })

            # Send trimmed result to the model
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(trimmed_result, default=str)
            })

    else:
        answer = "Stopped: maximum tool-call iterations reached."

    # Optional pricing values: USD per 1 million tokens
    input_rate = float(os.getenv("INPUT_COST_PER_1M", "0"))
    output_rate = float(os.getenv("OUTPUT_COST_PER_1M", "0"))

    cost = (
        input_tokens * input_rate +
        output_tokens * output_rate
    ) / 1_000_000

    logging.info(
        "Finished. Input tokens=%s Output tokens=%s Cost estimate=$%.6f",
        input_tokens, output_tokens, cost
    )

    return {
        "question": question,
        "answer": answer,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": round(cost, 6),
        "tool_calls": total_tool_calls,
        "original_tool_result_chars": total_original_chars,
        "sent_tool_result_chars": total_sent_chars,
        "tool_result_chars_saved": total_original_chars - total_sent_chars,
        "tool_result_reduction_percent": round(
            (total_original_chars - total_sent_chars)
            / total_original_chars * 100, 2
        ) if total_original_chars else 0,
        "transcript": transcript
    }



# ---------------- TEN TEST QUESTIONS ----------------


def run_tests():
    ids = CUSTOMERS["customerID"].astype(str).tolist()

    questions = [
        f"Find customer {ids[0]} and show their details.",
        f"Predict whether customer {ids[0]} will churn.",
        f"Find customer {ids[1]} and predict their churn.",
        "Find tickets about customers having internet problems.",
        "Search tickets about billing complaints.",
        f"Get customer {ids[2]} and explain their churn risk.",
        "Find tickets about payment failures.",
        f"Show details for customer {ids[3]}.",
        f"Predict churn for customer {ids[4]} and explain it.",
        "Find similar tickets about poor customer support."
    ]

    output_dir = ROOT / "agent" / "transcripts"
    output_dir.mkdir(parents=True, exist_ok=True)

    for number, question in enumerate(questions, 1):
        path = output_dir / f"run_{number}.json"

        if path.exists():
            print(f"Skipping test {number}: already completed")
            continue

        print(f"\nRunning test {number}/10")

        try:
            result = run_agent(question)
            path.write_text(
                json.dumps(result, indent=2),
                encoding="utf-8"
            )

            print("Answer:", result["answer"])
            print("Tokens:", result["input_tokens"] + result["output_tokens"])
            print("Saved:", path)

        except Exception as error:
            print(f"Test {number} failed: {error}")
            break

        time.sleep(15)


if __name__ == "__main__":
    run_tests()
