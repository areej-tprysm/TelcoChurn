
---
name: churn-risk-escalation
description: Handles customer churn-risk checks by retrieving customer profiles, predicting churn, and explaining results.
---

# Churn Risk Escalation

## When to use
Use this skill when someone asks to check a customer's churn risk or understand a churn prediction.

## Workflow
1. Use the MCP tool `get_customer` with the customer ID to retrieve the customer's profile.
2. Use `predict_churn` with the same customer ID to get the churn prediction.
3. Review the churn probability and predicted label.
4. Explain the result using simple language.
5. Mention relevant customer profile characteristics, such as tenure, contract type, payment method, and subscribed services.
6. Use `search_kb` only when the user also asks about a customer-support issue.

## Important Rules
- Always use actual MCP tool results.
- Never invent customer information or prediction results.
- Do not manually construct customer feature dictionaries.
- Do not claim that profile characteristics caused the prediction.
- The prediction API provides a probability and label, not feature importance.
- A high churn probability indicates risk, not certainty.
- Do not repeat successful tool calls unnecessarily.
- Recommend human review when appropriate, but never claim an escalation was submitted if it was not.

## Response Format
Include:
- Customer ID
- Churn probability
- Predicted churn label
- Relevant customer profile characteristics
- A brief explanation of prediction limitations
