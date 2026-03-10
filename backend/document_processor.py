"""
document_processor.py - PDF ingestion pipeline
Extracts text → splits with LangChain → stores in ChromaDB
"""

import os
from pathlib import Path
from typing import List

from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

UPLOAD_DIR   = os.getenv("UPLOAD_DIR", "./uploads")
CHUNK_SIZE   = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP= int(os.getenv("CHUNK_OVERLAP", "150"))

# Ensure upload directory exists
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


class DocumentProcessor:
    """
    Handles the full PDF ingestion pipeline:
      1. Save uploaded file to disk
      2. Extract text from PDF
      3. Split into chunks using LangChain RecursiveCharacterTextSplitter
    """

    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ── Save PDF ─────────────────────────────────────────────────────────────
    def save_file(self, filename: str, content: bytes) -> str:
        """Save uploaded PDF bytes to the uploads directory."""
        safe_name   = Path(filename).name          # strip any path traversal
        target_path = os.path.join(UPLOAD_DIR, safe_name)
        with open(target_path, "wb") as f:
            f.write(content)
        return target_path

    # ── Extract text ─────────────────────────────────────────────────────────
    def extract_text(self, file_path: str) -> str:
        """Extract all text from a PDF file."""
        reader = PdfReader(file_path)
        pages  = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i + 1}]\n{text}")
        full_text = "\n\n".join(pages)
        if not full_text.strip():
            raise ValueError("Could not extract any text from the PDF.")
        return full_text

    # ── Split text ───────────────────────────────────────────────────────────
    def split_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks using
        LangChain RecursiveCharacterTextSplitter.
        Returns a list of non-empty chunk strings.
        """
        chunks = self.splitter.split_text(text)
        # Filter out whitespace-only chunks
        return [c.strip() for c in chunks if c.strip()]

    # ── Full pipeline ─────────────────────────────────────────────────────────
    def process(self, filename: str, content: bytes) -> tuple[str, List[str]]:
        """
        Full pipeline: save → extract → split.

        Returns:
          (file_path, list_of_chunks)
        """
        file_path = self.save_file(filename, content)
        text      = self.extract_text(file_path)
        chunks    = self.split_text(text)
        print(f"📄 '{filename}': {len(chunks)} chunks created.")
        return file_path, chunks


# ── Singleton ─────────────────────────────────────────────────────────────────
_processor: DocumentProcessor | None = None


def get_processor() -> DocumentProcessor:
    global _processor
    if _processor is None:
        _processor = DocumentProcessor()
    return _processor
