
"""
Day 14: AI Agent connected to the TelcoChurn MCP server.

The agent:
1. Connects through Streamable HTTP.
2. Authenticates using a Bearer Token.
3. Discovers tools from the MCP server.
4. Reads a customer resource.
5. Lets the LLM call MCP tools.
6. Produces a final response using tool results.
"""

import os
import json
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from mcp import Client
from mcp.client.streamable_http import (
    streamable_http_client,
    create_mcp_http_client,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MCP_URL = "http://127.0.0.1:8001/mcp"
MCP_AUTH_TOKEN = os.getenv("MCP_AUTH_TOKEN")

# Reuse the existing Day 13 LLM configuration.
llm = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)

MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
MAX_ITERATIONS = 5

if not MCP_AUTH_TOKEN:
    raise RuntimeError("MCP_AUTH_TOKEN is missing from .env")


# --------------------------------------------------
# MCP RESPONSE HELPER
# --------------------------------------------------

def content_to_text(result):
    """Convert MCP text content into a string for the LLM."""

    parts = []

    for item in result.content:
        if hasattr(item, "text"):
            parts.append(item.text)

    return "\n".join(parts)


# --------------------------------------------------
# MAIN AGENT
# --------------------------------------------------

async def run_agent():

    # Send the Bearer Token with every HTTP request.
    headers = {
        "Authorization": f"Bearer {MCP_AUTH_TOKEN}"
    }

    async with create_mcp_http_client(headers=headers) as http_client:

        transport = streamable_http_client(
            MCP_URL,
            http_client=http_client,
        )

        async with Client(transport) as mcp:

            print("\nConnected to TelcoChurn MCP server.")

            # Discover tools instead of hardcoding their schemas.
            tool_result = await mcp.list_tools()

            llm_tools = []

            for tool in tool_result.tools:
                llm_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.input_schema,
                    },
                })

            print("\nAvailable MCP tools:")

            for tool in tool_result.tools:
                print(f"- {tool.name}")

            # Demonstrate reading an MCP resource.
            # This is a sample customer, not necessarily the
            # customer mentioned in the user's next question.
            resource = await mcp.read_resource(
                "customer://7590-VHVEG"
            )

            print("\nSample customer resource:")

            for item in resource.contents:
                if hasattr(item, "text"):
                    print(item.text)

            question = input(
                "\nAsk the TelcoChurn agent: "
            ).strip()

            if not question:
                print("Please enter a question.")
                return

            # Give the LLM clear instructions about when to use tools.
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a TelcoChurn customer support and "
                        "churn analysis assistant.\n\n"

                        "CHURN ANALYSIS RULES:\n"
                        "1. For a churn question, first call "
                        "get_customer using the customer ID.\n"
                        "2. Then call predict_churn using ONLY the "
                        "customer ID. Never send a customer dictionary "
                        "to predict_churn.\n"
                        "3. Do not call predict_churn repeatedly if "
                        "it has already returned a successful result.\n"
                        "4. Do not call search_kb for a churn-only "
                        "question.\n"
                        "5. The prediction API returns a probability "
                        "and predicted label. It does not return "
                        "feature importance or causal explanations. "
                        "Do not claim that it does.\n"
                        "6. You may describe relevant customer profile "
                        "details, but distinguish them from proven "
                        "model explanations.\n\n"

                        "SUPPORT QUESTION RULES:\n"
                        "1. Use search_kb for customer-support or "
                        "policy questions.\n"
                        "2. Base support answers on retrieved content.\n"
                        "3. Do not invent policies, contact details, "
                        "or procedures.\n"
                        "4. Include retrieved section IDs when "
                        "using knowledge-base information.\n\n"

                        "GENERAL RULES:\n"
                        "Never invent customer information, tool "
                        "results, or predictions. If a tool returns "
                        "an error, explain that clearly."
                    ),
                },
                {
                    "role": "user",
                    "content": question,
                },
            ]

            # --------------------------------------------------
            # LLM TOOL-CALLING LOOP
            # --------------------------------------------------

            for iteration in range(MAX_ITERATIONS):

                print(f"\nAgent iteration: {iteration + 1}")

                response = llm.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=llm_tools,
                    tool_choice="auto",
                    temperature=0,
                )

                assistant_message = response.choices[0].message

                # If the LLM has no more tools to call, show its answer.
                if not assistant_message.tool_calls:
                    print("\nAgent response:")
                    print(assistant_message.content)
                    return

                # Save the assistant's tool-call request.
                messages.append({
                    "role": "assistant",
                    "content": assistant_message.content,
                    "tool_calls": [
                        call.model_dump(exclude_none=True)
                        for call in assistant_message.tool_calls
                    ],
                })

                # Execute each requested MCP tool.
                for call in assistant_message.tool_calls:

                    tool_name = call.function.name
                    arguments = json.loads(
                        call.function.arguments
                    )

                    print(f"\nCalling MCP tool: {tool_name}")
                    print("Arguments:", arguments)

                    result = await mcp.call_tool(
                        tool_name,
                        arguments=arguments,
                    )

                    output = content_to_text(result)

                    if result.is_error:
                        output = "Tool error: " + output

                    print("MCP tool result:")
                    print(output)

                    # Send the result back to the LLM.
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": output,
                    })

            # If the tool loop ends, request a final answer without
            # allowing another round of tool calls.
            print("\nPreparing final response...")

            final_response = llm.chat.completions.create(
                model=MODEL,
                messages=messages,
                tool_choice="none",
                temperature=0,
            )

            print("\nAgent response:")
            print(final_response.choices[0].message.content)


# --------------------------------------------------
# START THE AGENT
# --------------------------------------------------

if __name__ == "__main__":
    asyncio.run(run_agent())
