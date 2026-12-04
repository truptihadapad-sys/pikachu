"""Project 1 RAG: Query ChromaDB knowledge_base with out-of-domain refusal."""

from __future__ import annotations

import sys
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DISTANCE_THRESHOLD = 1.35


def query_knowledge_base(
    query_text: str,
    n_results: int = 3,
    db_dir: Path | None = None,
    distance_threshold: float = DISTANCE_THRESHOLD,
) -> list[dict]:
    db_dir = db_dir or (BASE_DIR / "chroma_db")
    client = chromadb.PersistentClient(path=str(db_dir))
    col = client.get_or_create_collection("knowledge_base")
    if col.count() == 0:
        return []
    k = max(1, min(n_results, col.count()))
    res = col.query(
        query_texts=[query_text],
        n_results=k,
        include=["documents", "distances", "metadatas"],
    )
    hits = []
    docs = res["documents"][0]
    dists = res["distances"][0]
    metas = res.get("metadatas", [[]])[0] or [{} for _ in docs]
    for doc, dist, meta in zip(docs, dists, metas):
        d = round(float(dist), 4)
        if d <= distance_threshold:
            hits.append(
                {
                    "text": doc,
                    "distance": d,
                    "source": (meta or {}).get("source", "unknown"),
                }
            )
    return hits


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]).strip() or "ESP32-S3 SRAM and 5G NR PRB specifications"
    results = query_knowledge_base(q)
    if not results:
        print("I cannot answer this query because it is out of domain (no relevant context found in knowledge_base).")
    else:
        for i, hit in enumerate(results, 1):
            print(f"[{i}] ({hit['source']}, dist={hit['distance']}): {hit['text'][:200]}")
