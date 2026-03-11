"""
document_processor.py — Multi-format document ingestion pipeline
Supported: PDF, DOCX, TXT, XLSX
Pipeline: save → extract text → LangChain split → return chunks
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

UPLOAD_DIR    = os.getenv("UPLOAD_DIR", "./uploads")
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

SUPPORTED_TYPES = {
    ".pdf":  "PDF",
    ".docx": "Word Document",
    ".txt":  "Plain Text",
    ".xlsx": "Excel Spreadsheet",
}


class DocumentProcessor:

    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ── Save ──────────────────────────────────────────────────────────────────
    def save_file(self, filename: str, content: bytes) -> str:
        safe = Path(filename).name
        path = os.path.join(UPLOAD_DIR, safe)
        with open(path, "wb") as f:
            f.write(content)
        return path

    # ── Extractors ────────────────────────────────────────────────────────────
    def _extract_pdf(self, path: str) -> str:
        from pypdf import PdfReader
        reader = PdfReader(path)
        pages  = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i+1}]\n{text}")
        return "\n\n".join(pages)

    def _extract_docx(self, path: str) -> str:
        from docx import Document
        doc   = Document(path)
        parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        # Also include table content
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n\n".join(parts)

    def _extract_txt(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    def _extract_xlsx(self, path: str) -> str:
        import openpyxl
        wb    = openpyxl.load_workbook(path, read_only=True, data_only=True)
        parts = []
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            parts.append(f"=== Sheet: {sheet} ===")
            for row in ws.iter_rows(values_only=True):
                row_text = " | ".join(str(c) for c in row if c is not None)
                if row_text.strip():
                    parts.append(row_text)
        return "\n\n".join(parts)

    # ── Dispatch ──────────────────────────────────────────────────────────────
    def extract_text(self, path: str) -> str:
        ext = Path(path).suffix.lower()
        extractors = {
            ".pdf":  self._extract_pdf,
            ".docx": self._extract_docx,
            ".txt":  self._extract_txt,
            ".xlsx": self._extract_xlsx,
        }
        if ext not in extractors:
            raise ValueError(f"Unsupported file type: {ext}")
        text = extractors[ext](path)
        if not text.strip():
            raise ValueError("Could not extract any text from the document.")
        return text

    def split_text(self, text: str) -> List[str]:
        return [c.strip() for c in self.splitter.split_text(text) if c.strip()]

    def process(self, filename: str, content: bytes) -> tuple[str, str, List[str]]:
        """Returns (file_path, file_type_label, chunks)."""
        ext       = Path(filename).suffix.lower()
        file_type = SUPPORTED_TYPES.get(ext, ext.lstrip(".").upper())
        path      = self.save_file(filename, content)
        text      = self.extract_text(path)
        chunks    = self.split_text(text)
        print(f"📄 '{filename}' ({file_type}): {len(chunks)} chunks")
        return path, file_type, chunks


_processor: DocumentProcessor | None = None

def get_processor() -> DocumentProcessor:
    global _processor
    if _processor is None:
        _processor = DocumentProcessor()
    return _processor
