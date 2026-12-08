# Fine-tune or not?

For this lab I tested two LLMs on 50 tickets from the Bitext dataset (seed 42, all 11 categories included). The local model was qwen2.5:3b (Q4_K_M) running on my CPU with Ollama. The hosted model was openai/gpt-oss-20b on Groq, because llama-3.1-8b-instant is not on Groq anymore. Both used the same prompt and temperature 0.

| Model | Accuracy | Mean latency | Median latency |
|---|---|---|---|
| qwen2.5:3b (Ollama, CPU) | 0.78 | 0.57 s | 0.55 s |
| gpt-oss-20b (Groq) | 0.84 | 0.54 s | 0.50 s |

The hosted model was a bit more accurate. Speed was almost the same, which surprised me because the local model runs only on CPU. Most mistakes from both models were mix-ups between similar labels, like SHIPPING vs DELIVERY and ORDER vs CANCEL. The small model also once answered ADDRESS, which is not one of the categories, so it counted as wrong.

The local model is free to run and the ticket text never leaves our machine, which is good for customer privacy. Groq costs money per request and the data goes to an outside company.

My recommendation is **don't fine-tune for now**. On Day 7, TF-IDF + logistic regression already got about 0.997 accuracy on this data, and it is much cheaper and faster than any LLM. If we still want an LLM, I would first improve the prompt by adding a short description of each category and a few example tickets (few-shot), because the errors look like the model doesn't know where the category borders are. Only if that still doesn't work would I try fine-tuning with LoRA. Also, 50 tickets is a small test (one ticket = 2% accuracy), so these numbers could change with a bigger sample.
