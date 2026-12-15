"""Build source sections from the Bitext customer-support dataset and ingest them into Chroma."""
import json
from pathlib import Path

from datasets import load_dataset
import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = Path(__file__).resolve().parent
DATA_DIR = RAG_DIR / "data"
CHROMA_DIR = RAG_DIR / "chroma"
SECTIONS_PATH = DATA_DIR / "kb_sections.jsonl"

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "telco_customer_support_kb"


def build_sections():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset(DATASET_NAME, split="train").to_pandas()

    required = {"category", "intent", "instruction", "response"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df[list(required)].dropna(subset=["category", "intent", "instruction", "response"])
    df = df.drop_duplicates(subset=["category", "intent", "instruction", "response"])

    sections = []
    for (category, intent), group in df.groupby(["category", "intent"], sort=True):
        examples = []
        # Keep a small, deterministic sample per intent to create concise sections.
        for row in group.head(8).itertuples(index=False):
            examples.append(
                f"Customer question: {str(row.instruction).strip()}\n"
                f"Dataset response: {str(row.response).strip()}"
            )

        section_id = f"{category}::{intent}"
        content = (
            f"Category: {category}\n"
            f"Intent: {intent}\n"
            f"Support examples from the Bitext customer-support dataset:\n\n"
            + "\n\n".join(examples)
        )
        sections.append({
            "section_id": section_id,
            "category": str(category),
            "intent": str(intent),
            "text": content,
            "example_count": len(examples),
            "source": DATASET_NAME
        })

    with SECTIONS_PATH.open("w", encoding="utf-8") as f:
        for section in sections:
            f.write(json.dumps(section, ensure_ascii=False) + "\n")

    print(f"Built {len(sections)} source sections: {SECTIONS_PATH}")
    return sections


def ingest():
    sections = build_sections()
    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [s["text"] for s in sections]
    embeddings = model.encode(
        texts, batch_size=32, normalize_embeddings=True,
        show_progress_bar=True
    ).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=[s["section_id"] for s in sections],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{
            "section_id": s["section_id"],
            "category": s["category"],
            "intent": s["intent"],
            "source": s["source"]
        } for s in sections]
    )
    print(f"Ingested {collection.count()} sections into Chroma at {CHROMA_DIR}")


if __name__ == "__main__":
    ingest()
