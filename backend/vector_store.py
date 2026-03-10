"""
vector_store.py - ChromaDB vector database manager
Uses sentence-transformers for local embeddings (all-MiniLM-L6-v2)
"""

import os
import uuid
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
    """
    Manages ChromaDB collection for HR document chunks.
    Embeddings are generated locally with sentence-transformers.
    """

    def __init__(self):
        # Persistent local ChromaDB
        self.client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        # Load embedding model once (cached after first load)
        print(f"📦 Loading embedding model: {EMBEDDING_MODEL}")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        print("✅ Embedding model loaded.")

    # ── Embed ────────────────────────────────────────────────────────────────
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Convert a list of texts into embedding vectors."""
        return self.embedder.encode(texts, show_progress_bar=False).tolist()

    # ── Add chunks ───────────────────────────────────────────────────────────
    def add_chunks(
        self,
        chunks: List[str],
        document_name: str,
    ) -> int:
        """
        Embed and store text chunks in ChromaDB.

        Returns the number of chunks stored.
        """
        if not chunks:
            return 0

        embeddings = self.embed(chunks)

        ids       = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {"document_name": document_name, "chunk_index": i}
            for i, _ in enumerate(chunks)
        ]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        return len(chunks)

    # ── Search ───────────────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search: return top-k relevant chunks for a query.

        Each result dict contains:
          - text          : the chunk text
          - document_name : source document
          - distance      : cosine distance (lower = more similar)
        """
        query_embedding = self.embed([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(
                {
                    "text":          doc,
                    "document_name": meta.get("document_name", "unknown"),
                    "distance":      round(dist, 4),
                }
            )
        return hits

    # ── Stats ────────────────────────────────────────────────────────────────
    def count(self) -> int:
        """Total number of chunks stored."""
        return self.collection.count()

    def delete_by_document(self, document_name: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self.collection.get(
            where={"document_name": document_name},
        )
        if results["ids"]:
            self.collection.delete(ids=results["ids"])


# ── Singleton ─────────────────────────────────────────────────────────────────
_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
