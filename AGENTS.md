
# TelcoChurn — Agent Instructions

## Project Overview
TelcoChurn is a machine learning project that predicts customer churn. It includes an ML pipeline, FastAPI prediction API, RAG knowledge base, AI agents, and an MCP server.

## Project Rules
- Preserve existing implementations unless explicitly asked to modify them.
- Do not change datasets, model configurations, or evaluation metrics without approval.
- Never expose API keys, tokens, passwords, or `.env` contents.
- Never commit secrets.
- Reuse existing functions instead of duplicating logic.
- Validate inputs and handle errors properly.

## MCP Server
The MCP server is located at `mcp_server/server.py`.

Available tools:
- `get_customer`: retrieves customer information using a customer ID.
- `predict_churn`: predicts churn using a customer ID.
- `search_kb`: searches the customer-support knowledge base.

Available resource:
- `customer://{customer_id}`: retrieves customer information.

## MCP Agent
The MCP client agent is located at `agent/day14_mcp_agent.py`.

It connects to the MCP server through Streamable HTTP and discovers available tools dynamically.

## Running the Project

Start the FastAPI service:

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Start the MCP server:

```powershell
uvicorn mcp_server.server:app --host 127.0.0.1 --port 8001
```

Run the MCP agent:

```powershell
python -m agent.day14_mcp_agent
```

## Churn Prediction Guidelines
- Retrieve customer data using `get_customer`.
- Call `predict_churn` with the customer ID.
- Do not manually reconstruct customer feature dictionaries.
- Distinguish model predictions from causal explanations.
- Do not claim feature importance unless an explainability method provides it.

## Agent Skill
Follow `skills/churn-risk-escalation/SKILL.md` when handling churn-risk escalation requests.

## Development Guidelines
- Keep changes focused on the requested task.
- Follow existing project conventions.
- Test changes before committing.
- Do not silently change existing behavior.
