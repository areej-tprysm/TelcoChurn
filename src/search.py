import re

import numpy as np
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
TEXT_COL = "instruction"
LABEL_COL = "category"
MODEL_NAME = "all-MiniLM-L6-v2"

QUERIES = [
    ("I was charged twice for the same thing", "PAYMENT"),
    ("where is my package right now", "ORDER"),
    ("I forgot my login details", "ACCOUNT"),
    ("I want my money back", "REFUND"),
    ("how long will it take to arrive", "DELIVERY"),
    ("I need to talk to a real person", "CONTACT"),
    ("stop sending me promotional emails", "SUBSCRIPTION"),
    ("can I get a copy of my bill", "INVOICE"),
    ("I moved, update where you send my stuff", "SHIPPING"),
    ("is there a fee if I cancel", "CANCEL"),
]
    

def tokenize(text):
    return re.findall(r"\w+", text.lower())


def load_tickets():
    df = load_dataset(DATASET, split="train").to_pandas()
    df = df[[TEXT_COL, LABEL_COL]].drop_duplicates(subset=TEXT_COL)
    return df.reset_index(drop=True)


def train_and_score(X_train, X_test, y_train, y_test):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")


def precision_at_5(top_ids, labels, expected):
    hits = 0
    for i in top_ids:
        if labels[i] == expected:
            hits += 1
    return hits / 5


def main():
    df = load_tickets()
    texts = df[TEXT_COL].tolist()
    labels = df[LABEL_COL].to_numpy()
    print("tickets:", len(df))
    print("categories:", sorted(set(labels)))

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels)
    train_texts = [texts[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]
    y_train = labels[train_idx]
    y_test = labels[test_idx]

    print()
    print("Lab 1: TF-IDF + Logistic Regression")
    tfidf = TfidfVectorizer()
    X_train_tfidf = tfidf.fit_transform(train_texts)
    X_test_tfidf = tfidf.transform(test_texts)
    tfidf_acc, tfidf_f1 = train_and_score(X_train_tfidf, X_test_tfidf, y_train, y_test)
    print("accuracy:", round(tfidf_acc, 3), "| macro F1:", round(tfidf_f1, 3))

    print()
    print("Lab 2: embeddings + Logistic Regression")
    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    emb_acc, emb_f1 = train_and_score(emb[train_idx], emb[test_idx], y_train, y_test)
    print("accuracy:", round(emb_acc, 3), "| macro F1:", round(emb_f1, 3))

    print()
    print("Lab 3: semantic search vs BM25 (precision@5)")
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    sem_scores = []
    bm25_scores = []
    for query, expected in QUERIES:
        q_vec = model.encode(query, normalize_embeddings=True)
        sem_top = np.argsort(-(emb @ q_vec))[:5]
        bm25_top = np.argsort(-bm25.get_scores(tokenize(query)))[:5]

        sem_p = precision_at_5(sem_top, labels, expected)
        bm25_p = precision_at_5(bm25_top, labels, expected)
        sem_scores.append(sem_p)
        bm25_scores.append(bm25_p)

        print()
        print("query:", query, "| expected:", expected)
        print("  semantic P@5:", sem_p, "| top 1:", texts[sem_top[0]])
        print("  BM25     P@5:", bm25_p, "| top 1:", texts[bm25_top[0]])

    table = [
        "| Method | Task | Accuracy | Macro F1 | Search P@5 (10 queries) |",
        "|---|---|---|---|---|",
        f"| TF-IDF + LR | classification | {tfidf_acc:.3f} | {tfidf_f1:.3f} | - |",
        f"| Embeddings + LR | classification | {emb_acc:.3f} | {emb_f1:.3f} | - |",
        f"| Embeddings (semantic search) | search | - | - | {np.mean(sem_scores):.2f} |",
        f"| BM25 | search | - | - | {np.mean(bm25_scores):.2f} |",
    ]
    print()
    print("\n".join(table))
    with open("docs/search_comparison.md", "w") as f:
        f.write("# TF-IDF vs embeddings vs BM25\n\n" + "\n".join(table) + "\n")
    print("saved docs/search_comparison.md")


if __name__ == "__main__":
    main()