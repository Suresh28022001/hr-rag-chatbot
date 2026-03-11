"""
vector_store.py — ChromaDB + sentence-transformers
"""
from __future__ import annotations
import os, uuid
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
COLLECTION_NAME    = "hr_documents"


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"📦 Loading embedding model: {EMBEDDING_MODEL}")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        print("✅ Embedding model loaded.")

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.encode(texts, show_progress_bar=False).tolist()

    def add_chunks(self, chunks: List[str], document_name: str) -> int:
        if not chunks:
            return 0
        embeddings = self.embed(chunks)
        ids        = [str(uuid.uuid4()) for _ in chunks]
        metadatas  = [{"document_name": document_name, "chunk_index": i} for i, _ in enumerate(chunks)]
        self.collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        total = self.collection.count()
        if total == 0:
            return []
        qe = self.embed([query])[0]
        results = self.collection.query(
            query_embeddings=[qe],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"text": doc, "document_name": meta.get("document_name", "?"), "distance": round(dist, 4)}
            for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
        ]

    def count(self) -> int:
        return self.collection.count()

    def delete_by_document(self, document_name: str):
        results = self.collection.get(where={"document_name": document_name})
        if results["ids"]:
            self.collection.delete(ids=results["ids"])


_vs: VectorStore | None = None

def get_vector_store() -> VectorStore:
    global _vs
    if _vs is None:
        _vs = VectorStore()
    return _vs
