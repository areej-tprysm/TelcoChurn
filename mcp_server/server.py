
"""
Day 14: TelcoChurn MCP Server

Tools:
1. get_customer   - Retrieve a customer by ID.
2. predict_churn  - Predict churn using a customer ID.
3. search_kb      - Search the customer-support knowledge base.

Resource:
customer://{customer_id}

Transport: Stateless Streamable HTTP
Authentication: Bearer Token
"""

import os
import hmac
import json
from pathlib import Path

import requests
from dotenv import load_dotenv
from pydantic import AnyHttpUrl

from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

# Locate the project root and load its .env file.
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Reuse the existing Day 13 functions.
from agent.day13_agent import (
    get_customer as day13_get_customer,
    predict_churn as day13_predict_churn,
)
from rag.retriever import search_kb


RESOURCE = "http://127.0.0.1:8001/mcp"
MCP_AUTH_TOKEN = os.getenv("MCP_AUTH_TOKEN")

if not MCP_AUTH_TOKEN:
    raise RuntimeError("MCP_AUTH_TOKEN is missing from .env")


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

class StaticTokenVerifier(TokenVerifier):
    """Verify the Bearer Token provided by the MCP client."""

    async def verify_token(self, token: str) -> AccessToken | None:

        # Compare tokens safely to prevent timing-based attacks.
        if not hmac.compare_digest(token, MCP_AUTH_TOKEN):
            return None

        return AccessToken(
            token=token,
            client_id="telcochurn-agent",
            scopes=[
                "customer:read",
                "churn:predict",
                "kb:search",
            ],
            resource=RESOURCE,
        )


# --------------------------------------------------
# CREATE MCP SERVER
# --------------------------------------------------

server = MCPServer(
    name="TelcoChurn MCP Server",
    version="1.0.0",
    instructions=(
        "Use get_customer to retrieve customer information. "
        "Use predict_churn with a customer ID to predict churn. "
        "Use search_kb only for customer-support questions."
    ),
    token_verifier=StaticTokenVerifier(),
    auth=AuthSettings(
        # Placeholder issuer for this static-token lab.
        issuer_url=AnyHttpUrl("https://auth.example.com"),
        resource_server_url=AnyHttpUrl(RESOURCE),
        required_scopes=[
            "customer:read",
            "churn:predict",
            "kb:search",
        ],
        validate_token_resource=True,
    ),
)


# --------------------------------------------------
# TOOL 1: GET CUSTOMER
# --------------------------------------------------

@server.tool(name="get_customer")
def get_customer(customer_id: str) -> dict:
    """Retrieve customer features using their customer ID."""

    customer_id = customer_id.strip() if isinstance(customer_id, str) else ""

    if not customer_id or len(customer_id) > 64:
        return {"error": "Invalid customer ID."}

    # Reuse the existing Day 13 customer lookup.
    customer = day13_get_customer(customer_id)

    return customer


# --------------------------------------------------
# TOOL 2: PREDICT CHURN
# --------------------------------------------------

@server.tool(name="predict_churn")
def predict_churn(customer_id: str) -> dict:
    """Retrieve a complete customer record and predict churn."""

    customer_id = customer_id.strip() if isinstance(customer_id, str) else ""

    if not customer_id or len(customer_id) > 64:
        return {"error": "Invalid customer ID."}

    # IMPORTANT:
    # The LLM sends only the customer ID.
    # The server retrieves the actual complete customer record.
    customer = day13_get_customer(customer_id)

    if "error" in customer:
        return customer

    try:
        # Reuse the original Day 13 prediction function.
        prediction = day13_predict_churn(customer)

        # Include the customer ID so the result is identifiable.
        return {
            "customer_id": customer_id,
            **prediction,
        }

    except requests.RequestException as exc:
        # Return useful API error details instead of crashing the tool.
        status = exc.response.status_code if exc.response is not None else None
        detail = exc.response.text if exc.response is not None else str(exc)

        return {
            "error": "Churn prediction API request failed.",
            "status_code": status,
            "details": detail,
        }


# --------------------------------------------------
# TOOL 3: SEARCH KNOWLEDGE BASE
# --------------------------------------------------

@server.tool(name="search_kb")
def search_kb_tool(query: str, top_k: int = 5) -> list:
    """Retrieve relevant customer-support knowledge."""

    if not isinstance(query, str) or not query.strip():
        return [{"error": "Search query cannot be empty."}]

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= 5
    ):
        return [{"error": "top_k must be between 1 and 5."}]

    # Reuse the existing Day 13 RAG retriever.
    return search_kb(query.strip(), top_k=top_k)


# --------------------------------------------------
# MCP RESOURCE: CUSTOMER RECORD
# --------------------------------------------------

@server.resource(
    "customer://{customer_id}",
    name="Customer Record",
    description="Retrieve customer information using a customer ID.",
    mime_type="application/json",
)
def customer_resource(customer_id: str) -> str:
    """Expose customer information as an MCP resource."""

    if not customer_id or len(customer_id) > 64:
        return json.dumps({"error": "Invalid customer ID."})

    customer = day13_get_customer(customer_id)

    return json.dumps(customer, indent=2, default=str)


# --------------------------------------------------
# STATELESS STREAMABLE HTTP APPLICATION
# --------------------------------------------------

app = server.streamable_http_app(
    stateless_http=True,
    host="127.0.0.1",
)
