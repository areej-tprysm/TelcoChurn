import json
import os
import re
import sys
import time
from typing import Literal

import openai
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

PROMPT_DIR = "prompts"
EVAL_FILE = "data/eval_tickets.jsonl"
VERSIONS = ["v1_zero_shot", "v2_few_shot", "v3_xml", "v4_reasoning"]
LABELS = ["category", "urgency", "sentiment"]

MODEL = os.getenv("LLM_MODEL", "")
PRICE_IN = float(os.getenv("PRICE_IN_PER_M", "0"))
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_M", "0"))
SLEEP = float(os.getenv("SLEEP_SECONDS", "0"))


class TicketResult(BaseModel):
    category: Literal["ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
                      "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION"]
    urgency: Literal["low", "medium", "high"]
    sentiment: Literal["negative", "neutral", "positive"]
    summary: str
    suggested_action: str


def load_eval():
    with open(EVAL_FILE) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_prompt(version):
    with open(f"{PROMPT_DIR}/{version}.txt") as f:
        return f.read()


def parse_output(text):
    m = re.search(r"<json>(.*?)</json>", text, re.S)
    if m:
        text = m.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start:end + 1])
        data["category"] = str(data.get("category", "")).strip().upper()
        data["urgency"] = str(data.get("urgency", "")).strip().lower()
        data["sentiment"] = str(data.get("sentiment", "")).strip().lower()
        return TicketResult(**data)
    except (json.JSONDecodeError, ValidationError):
        return None


def call_llm(client, prompt):
    for attempt in range(4):
        try:
            start = time.time()
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            latency = time.time() - start
            return resp.choices[0].message.content, resp.usage.prompt_tokens, resp.usage.completion_tokens, latency
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            wait = 5 * 2 ** attempt
            print("  error:", type(e).__name__, "| retry in", wait, "s")
            time.sleep(wait)
    raise RuntimeError("LLM call failed 4 times")


def run_version(client, version, tickets):
    template = load_prompt(version)
    rows = []
    for t in tickets:
        prompt = template.replace("{ticket}", t["ticket"])
        text, tok_in, tok_out, latency = call_llm(client, prompt)
        result = parse_output(text)
        row = {"id": t["id"], "valid": result is not None, "tok_in": tok_in, "tok_out": tok_out, "latency": latency}
        for label in LABELS:
            row["expected_" + label] = t[label]
            row["pred_" + label] = getattr(result, label) if result else None
        row["summary"] = result.summary if result else None
        row["suggested_action"] = result.suggested_action if result else None
        row["raw"] = text
        rows.append(row)
        print(version, "| ticket", t["id"], "| valid", row["valid"], "| category", row["pred_category"])
        time.sleep(SLEEP)

    df = pd.DataFrame(rows)
    os.makedirs("docs/prompt_outputs", exist_ok=True)
    df.to_csv(f"docs/prompt_outputs/{version}.csv", index=False)

    cost = (df["tok_in"].sum() * PRICE_IN + df["tok_out"].sum() * PRICE_OUT) / 1_000_000
    summary = {"version": version, "valid_json": df["valid"].mean()}
    for label in LABELS:
        summary[label + "_acc"] = (df["pred_" + label] == df["expected_" + label]).mean()
    summary["avg_latency_s"] = df["latency"].mean()
    summary["avg_tok_in"] = df["tok_in"].mean()
    summary["avg_tok_out"] = df["tok_out"].mean()
    summary["cost_30"] = cost
    summary["cost_per_1k"] = cost / len(df) * 1000
    return summary


def day7_baseline(tickets):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from src.search import LABEL_COL, TEXT_COL, load_tickets

    df = load_tickets()
    tfidf = TfidfVectorizer()
    clf = LogisticRegression(max_iter=1000)
    clf.fit(tfidf.fit_transform(df[TEXT_COL]), df[LABEL_COL])

    start = time.time()
    pred = clf.predict(tfidf.transform([t["ticket"] for t in tickets]))
    latency = (time.time() - start) / len(tickets)
    acc = sum(p == t["category"] for p, t in zip(pred, tickets)) / len(tickets)
    return {"version": "day7_tfidf_lr", "valid_json": None, "category_acc": acc, "urgency_acc": None,
            "sentiment_acc": None, "avg_latency_s": latency, "avg_tok_in": None, "avg_tok_out": None,
            "cost_30": 0.0, "cost_per_1k": 0.0}


def fmt(x, digits=3):
    if x is None or pd.isna(x):
        return "-"
    return f"{x:.{digits}f}"


def write_table(results):
    lines = [
        f"# Prompt versions on 30 eval tickets (model: {MODEL})",
        "",
        "| Version | Valid JSON | Category acc | Urgency acc | Sentiment acc | Avg latency (s) | Avg tokens in / out | Cost for 30 ($) | Cost per 1k tickets ($) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        tokens = "-" if r["avg_tok_in"] is None else f"{r['avg_tok_in']:.0f} / {r['avg_tok_out']:.0f}"
        lines.append(
            f"| {r['version']} | {fmt(r['valid_json'], 2)} | {fmt(r['category_acc'])} | {fmt(r['urgency_acc'])} "
            f"| {fmt(r['sentiment_acc'])} | {fmt(r['avg_latency_s'], 4)} | {tokens} | {fmt(r['cost_30'], 4)} | {fmt(r['cost_per_1k'], 3)} |"
        )
    table = "\n".join(lines)
    print()
    print(table)
    with open("docs/prompt_results.md", "w") as f:
        f.write(table + "\n")
    print("saved docs/prompt_results.md")


def main():
    if not MODEL:
        sys.exit("set LLM_MODEL, LLM_BASE_URL and LLM_API_KEY in .env first")
    client = openai.OpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY"))
    tickets = load_eval()
    versions = sys.argv[1:] or VERSIONS

    results = []
    for version in versions:
        results.append(run_version(client, version, tickets))
    results.append(day7_baseline(tickets))
    write_table(results)


if __name__ == "__main__":
    main()
