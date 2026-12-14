# Day 12: Context Engineering and Memory

## Experiment Setup
- Dataset: Bitext customer support dataset
- Sample size: 50 unique tickets
- Sampling: Random sampling, seed 42
- Categories: 11
- Intents: 21
- Batch size: 2 tickets
- Model: gemini-3.5-flash-lite

## Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total tokens | 66,432 | 49,583 |
| Cached tokens | 5,844 | 0 |
| Categories identified | 11/11 | 11/11 |
| Intents identified | 21/21 | 21/21 |

Token reduction: 25.4% (16,849 tokens).

## Methodology

Baseline:
- Retained the complete conversation history.
- Sent previous messages along with each new batch.

Optimized:
- Condensed previous responses into a notes scratchpad.
- Sent the notes with the current batch instead of the complete raw conversation history.

## Findings
- The optimized approach reduced total token usage by approximately 25.4%.
- Both approaches identified all 11 categories and 21 intents.
- Both produced similar recurring-issue summaries.
- Baseline had 5,844 cached tokens; optimized had zero reported cached tokens.

## Limitations
- Notes were not strictly bounded, so context could still grow.
- Prompt caching was not explicitly configured.
- Cost was not calculated because API pricing rates were not configured.
- The experiment used Python-driven batches, not 25 actual model tool calls.
- Exact category and intent counts were not evaluated in the generated reports.

## Conclusion
The notes-based approach reduced token usage while preserving
category and intent coverage in this experiment. Further work
should implement bounded compaction and explicitly evaluate
prompt caching and monetary cost.