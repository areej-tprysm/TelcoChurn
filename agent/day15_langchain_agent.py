
import asyncio
import os
import json
from dotenv import load_dotenv
from fastmcp import Client
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv(".env")

MCP_URL = "http://127.0.0.1:8001/mcp"

SYSTEM_PROMPT = """
You are a customer support and churn-risk assistant for TelcoChurn.

You have three tools:
- get_customer: retrieves a customer's profile using customer_id.
- predict_churn: predicts churn using customer_id.
- search_kb: searches the customer support knowledge base.

Rules:
1. For customer churn questions, call predict_churn using customer_id.
2. Do not manually construct customer feature dictionaries.
3. For customer profile questions, use get_customer.
4. For general support questions, use search_kb.
5. Base support answers on retrieved knowledge-base information.
6. Do not invent company policies, prices, or procedures.
7. Do not claim that customer characteristics caused a churn prediction.
8. Explain results clearly in simple language.
"""
def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))

        return "\n".join(parts)

    return str(content)

async def main():
    token = os.getenv("MCP_AUTH_TOKEN")

    if not token:
        raise ValueError("MCP_AUTH_TOKEN is missing from .env")

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")

    if not api_key or not base_url:
        raise ValueError("LLM_API_KEY or LLM_BASE_URL is missing from .env")

    llm = ChatGoogleGenerativeAI(
    model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=api_key,
    temperature=0,
    )

    client = Client(
        MCP_URL,
        auth=token,
    )

    async with MCPAdapter(client) as adapter:
        tools = await adapter.list_tools()

        print("Connected to TelcoChurn MCP server.")
        print("\nAvailable LangChain tools:")

        for tool in tools:
            print("-", tool.name)

        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
        )

        print("\nTelcoChurn LangChain Agent is ready!")
        print("Type 'exit' to quit.\n")

        while True:
            question = input("You: ").strip()

            if question.lower() == "exit":
                break

            if not question:
                continue

            try:
                result = await agent.ainvoke(
                    {"messages": [{"role": "user", "content": question}]}
                )
                final_message = result["messages"][-1]

                answer = extract_text(final_message.content)

                print("\n" + "=" * 50)
                print("       TELCOCHURN AGENT RESPONSE")
                print("=" * 50)
                print(answer)
                print("=" * 50)

            except Exception as e:
                print("\nError type:", type(e).__name__)
                print("Error details:", getattr(e, "body", None))

            print()


if __name__ == "__main__":
    asyncio.run(main())
