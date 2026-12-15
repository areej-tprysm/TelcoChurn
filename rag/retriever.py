"""Dense, BM25, hybrid RRF, and cross-encoder reranked retrieval."""
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

RAG_DIR = Path(__file__).resolve().parent
SECTIONS_PATH = RAG_DIR / "data" / "kb_sections.jsonl"
CHROMA_DIR = RAG_DIR / "chroma"
COLLECTION_NAME = "telco_customer_support_kb"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())

def reciprocal_rank_fusion(rankings, k=60):
    """Combine ranked lists without assuming their score scales are comparable."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            sid = item["section_id"]
            scores[sid] = scores.get(sid, 0.0) + 1.0 / (k + rank)
    return scores

class KnowledgeBase:
    def __init__(self):
        if not SECTIONS_PATH.exists():
            raise FileNotFoundError(
                "Knowledge base not found. Run: python -m rag.ingest"
            )
        self.sections = [
            json.loads(line) for line in SECTIONS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.by_id = {s["section_id"]: s for s in self.sections}
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        self.chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.chroma.get_collection(COLLECTION_NAME)
        self.bm25 = BM25Okapi([tokenize(s["text"]) for s in self.sections])
        self._reranker = None

    def dense(self, query, top_k=5):
        vector = self.embedding_model.encode(
            [query], normalize_embeddings=True
        )[0].tolist()
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, len(self.sections)),
            include=["distances", "metadatas"]
        )
        output = []
        for sid, distance, metadata in zip(
            result["ids"][0], result["distances"][0], result["metadatas"][0]
        ):
            item = dict(self.by_id[sid])
            item["score"] = float(1.0 - distance)
            output.append(item)
        return output

    def bm25_search(self, query, top_k=5):
        scores = self.bm25.get_scores(tokenize(query))
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            {**self.sections[i], "score": float(scores[i])}
            for i in indices[:min(top_k, len(indices))]
        ]

    def hybrid(self, query, top_k=5, candidate_k=10):
        dense_hits = self.dense(query, candidate_k)
        bm25_hits = self.bm25_search(query, candidate_k)
        fused = reciprocal_rank_fusion([dense_hits, bm25_hits])
        ordered = sorted(fused, key=fused.get, reverse=True)
        return [
            {**self.by_id[sid], "score": float(fused[sid])}
            for sid in ordered[:top_k]
        ]

    def reranked(self, query, top_k=5, candidate_k=10):
        candidates = self.hybrid(query, top_k=candidate_k, candidate_k=candidate_k)
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANKER_MODEL)
        pairs = [(query, item["text"]) for item in candidates]
        scores = self._reranker.predict(pairs)
        ranked = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True
        )
        return [
            {**item, "score": float(score)}
            for item, score in ranked[:top_k]
        ]

    def search(self, query, top_k=5, method="hybrid_rerank"):
        if method == "dense":
            return self.dense(query, top_k)
        if method == "bm25":
            return self.bm25_search(query, top_k)
        if method == "hybrid":
            return self.hybrid(query, top_k)
        if method == "hybrid_rerank":
            return self.reranked(query, top_k)
        raise ValueError(f"Unknown retrieval method: {method}")

_KB = None

def get_kb():
    global _KB
    if _KB is None:
        _KB = KnowledgeBase()
    return _KB

def search_kb(query, top_k=5):
    """Agent-facing tool. Each result includes a stable citation ID."""
    hits = get_kb().search(query, top_k=top_k, method="hybrid_rerank")
    return [{
        "section_id": h["section_id"],
        "citation": f"[{h['section_id']}]",
        "category": h["category"],
        "intent": h["intent"],
        "score": round(float(h["score"]), 4),
        "content": h["text"][:1800]
    } for h in hits]
