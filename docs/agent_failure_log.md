import pypandoc

content = r"""# Agent Failure Log — TelcoChurn

## Test setup

- **Customer dataset:** `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Support-ticket dataset:** loaded through `src.search.load_tickets()`
- **Agent:** `agent/loop.py`
- **Tools:** `get_customer`, `predict_churn`, `search_tickets`
- **Churn prediction:** Day 9 FastAPI endpoint (`/predict`)
- **Ticket retrieval:** TF-IDF with cosine similarity; top 3 results returned
- **Test count:** 10

> These tests evaluate tool selection, retrieval quality, and response correctness. The churn predictions are model outputs, not verified future customer outcomes.

## Run-by-run review

| Run | User request | Tool(s) used | Outcome | Failure / observation |
|---|---|---|---|---|
| 1 | Find customer `7590-VHVEG` and show details | `get_customer` | Pass | Customer details were retrieved and presented accurately. |
| 2 | Predict whether `7590-VHVEG` will churn | `get_customer`, `predict_churn` | Recovered pass | First prediction call returned HTTP 422 because the model sent `Gender` instead of the API's expected `gender`. The agent corrected the key and retried successfully. Final probability: 69.39%, predicted class 1. |
| 3 | Find customer `5575-GNVDE` and predict churn | `get_customer`, `predict_churn` | Pass | Details and prediction were consistent. Probability: 4.33%, predicted class 0. |
| 4 | Find tickets about internet problems | `search_tickets` | Fail | The top three results were about payment problems, not internet connectivity. TF-IDF lexical similarity did not capture the intended meaning. |
| 5 | Search tickets about billing complaints | `search_tickets` | Fail | All three returned tickets were refund-related and had similarity scores of 0.0. The search function still returned top results even though there was no lexical match. |
| 6 | Get customer `3668-QPYBK` and explain churn risk | `get_customer`, `predict_churn` | Partial pass | Customer data and 30% probability were correct. The tool returned `predicted_churn: 1`, but the final response omitted the predicted class. |
| 7 | Find tickets about payment failures | `search_tickets` | Partial pass | Results were payment-related, but phrases such as “payment help” do not establish that a payment actually failed. |
| 8 | Show details for customer `7795-CFOCW` | `get_customer` | Pass | Customer details were retrieved and presented accurately. |
| 9 | Predict churn for customer `9237-HQITU` and explain it | `get_customer`, `predict_churn` | Pass, with explanation caveat | Probability (69.14%) and predicted class (1) matched the tool result. The explanation used general associations between attributes and churn; it was not a feature-attribution explanation produced by the model. |
| 10 | Find similar tickets about poor customer support | `search_tickets` | Partial pass | Results were about contacting customer support, not necessarily complaints about poor support quality. |

## Main failure patterns

### 1. API input validation / field-name mismatch — Run 2

The first prediction request used `Gender`, while the API schema expected lowercase `gender`. FastAPI rejected the request with HTTP 422. The agent then retried with the corrected key and received a valid prediction.

**Improvement:** Normalize feature names before sending data to the API, and validate the payload against the API schema. Do not rely on the language model to repair field names.

### 2. Irrelevant ticket retrieval — Runs 4, 5, 7, and 10

TF-IDF is based on word overlap. It can miss semantic relationships and return results that are only loosely related to the query. Run 5 is especially clear: all returned similarities were zero, but the function still returned three tickets.

**Improvements:**
- Return “No relevant tickets found” when the maximum similarity is zero.
- Add a minimum similarity threshold and tune it using labeled examples.
- Consider synonym expansion or semantic embeddings for queries where wording differs from ticket wording.
- Ask the model to describe results as “similar matches,” not confirmed answers, when relevance is uncertain.

### 3. Incomplete final answer — Run 6

The prediction tool returned both a probability and a binary class. The final answer reported the probability but omitted the class.

**Improvement:** Require the final answer to report both `predicted_churn` and `churn_probability` whenever a prediction is available.

### 4. Explanation is not feature attribution — Run 9

The agent gave a plausible explanation based on known churn patterns, but the prediction API returned only a probability and class. It did not identify which features caused that individual prediction.

**Improvement:** Clearly label such explanations as general risk factors. Use a feature-attribution method such as SHAP only if a properly validated explanation pipeline is implemented.

## Overall result

- **Clear passes:** Runs 1, 3, 8, and 9.
- **Recovered pass:** Run 2.
- **Partial results:** Runs 6, 7, and 10.
- **Failures:** Runs 4 and 5.

The agent demonstrated that it can select and execute all three tools, combine customer lookup with churn prediction, and return structured answers. The largest weakness observed in this small test set is support-ticket retrieval quality, followed by API payload consistency and occasional omission of prediction fields.

## Token and cost notes

The transcripts report token usage for each run. `estimated_cost_usd` is `0.0` because the optional `INPUT_COST_PER_1M` and `OUTPUT_COST_PER_1M` environment variables default to zero when not configured. This does **not** prove that API usage was free; configure the correct provider/model rates to estimate cost.

## Limitations

- Ten test questions are a small, manually selected evaluation set; results should not be treated as a comprehensive benchmark.
- Churn predictions were not checked against future real-world churn outcomes.
- Ticket-search relevance was judged from the displayed ticket text and query, not from a formal human-labeled relevance dataset.
- The agent's generated explanations are not causal explanations of the churn model.
"""

path = "/mnt/data/agent_failure_log.md"
pypandoc.convert_text(content, "md", format="md", outputfile=path, extra_args=["--standalone"])
print(path)
