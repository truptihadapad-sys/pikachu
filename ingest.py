"""Project 1 RAG: Idempotent ingestion of knowledge_base documents into ChromaDB."""

from __future__ import annotations

from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent


def _chunk_text(text: str, source: str, chunk_size: int = 500, overlap: int = 50) -> list[tuple[str, dict]]:
    """Split text into overlapping chunks with source metadata."""
    chunks: list[tuple[str, dict]] = []
    clean = text.strip()
    if not clean:
        return chunks
    start = 0
    idx = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        piece = clean[start:end].strip()
        if piece:
            chunks.append((piece, {"source": source, "chunk_index": idx}))
            idx += 1
        if end >= len(clean):
            break
        start = max(0, end - overlap)
    return chunks


def ingest_knowledge_base(kb_dir: Path | None = None, db_dir: Path | None = None) -> int:
    kb_dir = kb_dir or (BASE_DIR / "knowledge_base")
    db_dir = db_dir or (BASE_DIR / "chroma_db")
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    col = client.get_or_create_collection("knowledge_base")

    docs, ids, metas = [], [], []
    if kb_dir.is_dir():
        for p in sorted(kb_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".md", ".txt"}:
                rel = p.relative_to(kb_dir).as_posix()
                text = p.read_text(encoding="utf-8", errors="ignore")
                for chunk_text, meta in _chunk_text(text, rel):
                    docs.append(chunk_text)
                    ids.append(f"{rel}::{meta['chunk_index']}")
                    metas.append(meta)
    if docs:
        col.upsert(documents=docs, ids=ids, metadatas=metas)
    return col.count()


def ingest_directory(kb_dir: Path | str | None = None, db_dir: Path | str | None = None) -> int:
    """Ingest all markdown/text files from kb_dir into ChromaDB at db_dir."""
    kb_path = Path(kb_dir) if kb_dir is not None else None
    db_path = Path(db_dir) if db_dir is not None else None
    return ingest_knowledge_base(kb_dir=kb_path, db_dir=db_path)


if __name__ == "__main__":
    count = ingest_directory()
    print(f"Indexed {count} knowledge_base chunks into ChromaDB.")
