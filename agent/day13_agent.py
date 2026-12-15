"""Day 13 agent: customer-support RAG exposed as the search_kb tool."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from rag.retriever import search_kb

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL")
)
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
MAX_ITERATIONS = 5
API_URL = "http://127.0.0.1:8000/predict"

CUSTOMERS = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")

def get_customer(customer_id):
    row = CUSTOMERS[CUSTOMERS["customerID"].astype(str) == str(customer_id)]
    if row.empty:
        return {"error": "Customer not found"}
    return row.iloc[0].drop(["customerID", "Churn"], errors="ignore").to_dict()

def predict_churn(customer):
    response = requests.post(API_URL, json=customer, timeout=20)
    response.raise_for_status()
    return response.json()

TOOLS = [
    {"type": "function", "function": {
        "name": "get_customer",
        "description": "Look up a Telco customer by customer ID.",
        "parameters": {"type": "object", "properties": {
            "customer_id": {"type": "string"}
        }, "required": ["customer_id"]}
    }},
    {"type": "function", "function": {
        "name": "predict_churn",
        "description": "Predict churn from a customer's feature dictionary.",
        "parameters": {"type": "object", "properties": {
            "customer": {"type": "object"}
        }, "required": ["customer"]}
    }},
    {"type": "function", "function": {
        "name": "search_kb",
        "description": (
            "Search the customer-support knowledge base for procedures and guidance. "
            "Use this for support questions. Results include source section IDs; cite them."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 5}
        }, "required": ["query"]}
    }}
]

FUNCTIONS = {
    "get_customer": get_customer,
    "predict_churn": predict_churn,
    "search_kb": search_kb
}


SYSTEM = (
    "You are a telecom customer-support assistant. "
    "Use search_kb for all customer-support questions. "
    "Base support answers ONLY on the retrieved knowledge-base content. "

    "IMPORTANT RULES: "
    "1. Use information from the dataset; never invent phone numbers, "
    "email addresses, website URLs, support hours, policies, or procedures. "
    "2. Preserve placeholders exactly as they appear in the dataset, "
    "such as {{Customer Support Phone Number}} and "
    "{{Customer Support Hours}}. Never fill in missing placeholder values. "
    "3. If a placeholder is relevant, explain that its actual value "
    "is not provided in the knowledge base. "
    "4. Do not claim that you have actually transferred or connected "
    "the customer to a human agent. You cannot perform that action. "
    "Explain only what the retrieved dataset says. "
    "5. Cite factual support claims using exact retrieved section IDs "
    "in square brackets, such as [CONTACT::contact_human_agent]. "
    "Never invent citations or cite sections that were not retrieved. "
    "6. If retrieved information is insufficient, say so clearly. "

    "For churn questions, use get_customer before predict_churn. "
    "Never invent customer data or model predictions."
)

def run_agent(question):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question}
    ]
    citations = []
    tool_log = []

    for _ in range(MAX_ITERATIONS):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS,
            tool_choice="auto", temperature=0
        )
        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            answer = message.content or "I could not produce an answer."
            # Safety net: ensure a citation trail when KB was used.
            if citations and not any(c in answer for c in citations):
                answer += "\n\nSources: " + " ".join(sorted(set(citations)))
            return {
                "question": question,
                "answer": answer,
                "citations": sorted(set(citations)),
                "tool_calls": tool_log,
                "input_tokens": response.usage.prompt_tokens if response.usage else None,
                "output_tokens": response.usage.completion_tokens if response.usage else None
            }

        for call in message.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            if name not in FUNCTIONS:
                result = {"error": "Tool is not permitted"}
            else:
                try:
                    result = FUNCTIONS[name](**args)
                except Exception as exc:
                    result = {"error": str(exc)}
            if name == "search_kb" and isinstance(result, list):
                citations.extend(x["citation"] for x in result if "citation" in x)
            tool_log.append({"tool": name, "arguments": args})
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False, default=str)
            })

    return {
        "question": question,
        "answer": "Stopped: maximum tool-call iterations reached.",
        "citations": sorted(set(citations)),
        "tool_calls": tool_log
    }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask a customer-support question: ").strip()
    result = run_agent(question)
    print("\nANSWER\n", result["answer"])
    print("\nCITATIONS\n", result["citations"])
    print("\nTOOL CALLS\n", json.dumps(result["tool_calls"], indent=2))
