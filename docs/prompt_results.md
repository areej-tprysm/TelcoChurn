# Prompt versions on 30 eval tickets (model: gemini-3.5-flash-lite)

| Version | Valid JSON | Category acc | Urgency acc | Sentiment acc | Avg latency (s) | Avg tokens in / out | Cost for 30 ($) | Cost per 1k tickets ($) |
|---|---|---|---|---|---|---|---|---|
| v1_zero_shot | 1.00 | 0.800 | 0.767 | 0.967 | 4.6758 | 133 / 80 | 0.0072 | 0.239 |
| v2_few_shot | 1.00 | 0.867 | 0.800 | 0.967 | 9.3266 | 418 / 62 | 0.0084 | 0.279 |
| v3_xml | 1.00 | 1.000 | 0.900 | 0.967 | 7.3692 | 757 / 65 | 0.0117 | 0.390 |
| v4_reasoning | 1.00 | 0.967 | 0.933 | 0.967 | 6.2569 | 787 / 160 | 0.0191 | 0.636 |
| day7_tfidf_lr | - | 0.767 | - | - | 0.0001 | - | 0.0000 | 0.000 |