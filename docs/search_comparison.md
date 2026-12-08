# TF-IDF vs embeddings vs BM25

| Method | Task | Accuracy | Macro F1 | Search P@5 (10 queries) |
|---|---|---|---|---|
| TF-IDF + LR | classification | 0.997 | 0.997 | - |
| Embeddings + LR | classification | 0.998 | 0.997 | - |
| Embeddings (semantic search) | search | - | - | 0.80 |
| BM25 | search | - | - | 0.58 |
