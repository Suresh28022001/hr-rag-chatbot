"""
main.py - FastAPI application
Endpoints:
  POST /upload  - Upload HR PDF document
  POST /chat    - Chat with streaming response
  GET  /history - Retrieve chat history
  GET  /documents - List uploaded documents
  DELETE /memory  - Clear conversation memory
"""

import os
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
import asyncio

from database          import init_db, get_db, Document, ChatHistory
from vector_store      import get_vector_store, VectorStore
from document_processor import get_processor, DocumentProcessor
from memory            import get_memory, ConversationMemoryManager
from llm_client        import stream_llm_response


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialise DB and warm-up models."""
    print("🚀 Starting HR RAG Chatbot...")
    await init_db()
    # Warm up the embedding model on startup
    vs = get_vector_store()
    print(f"📊 ChromaDB has {vs.count()} chunks stored.")
    yield
    print("👋 Shutting down HR RAG Chatbot.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="HR Policy RAG Chatbot",
    description="Chat with your HR policy documents using AI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")


# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str


class ChatHistoryItem(BaseModel):
    id:           int
    user_message: str
    ai_response:  str
    timestamp:    datetime


# ── POST /upload ──────────────────────────────────────────────────────────────
@app.post("/upload", summary="Upload an HR PDF document")
async def upload_document(
    file: UploadFile = File(...),
    db:   AsyncSession = Depends(get_db),
):
    """
    Pipeline:
      1. Validate file is PDF
      2. Save to disk
      3. Extract text with pypdf
      4. Split with LangChain RecursiveCharacterTextSplitter
      5. Embed and store in ChromaDB
      6. Save metadata in MySQL
    """
    # ── Validate ──────────────────────────────────────────────────────────────
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    processor: DocumentProcessor = get_processor()
    vs:        VectorStore       = get_vector_store()

    # ── Process ───────────────────────────────────────────────────────────────
    try:
        file_path, chunks = processor.process(file.filename, content)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document processing failed: {e}")

    if not chunks:
        raise HTTPException(status_code=422, detail="No text could be extracted from the PDF.")

    # ── Store vectors ─────────────────────────────────────────────────────────
    try:
        stored_count = vs.add_chunks(chunks, document_name=file.filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector storage failed: {e}")

    # ── Save metadata to MySQL ────────────────────────────────────────────────
    doc = Document(
        document_name=file.filename,
        chunk_count=stored_count,
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)

    return {
        "message":      "Document uploaded and indexed successfully.",
        "document_id":  doc.id,
        "document_name":file.filename,
        "chunks_stored":stored_count,
    }


# ── POST /chat ────────────────────────────────────────────────────────────────
@app.post("/chat", summary="Chat with HR policy documents (streaming)")
async def chat(
    request: ChatRequest,
    db:      AsyncSession = Depends(get_db),
):
    """
    Pipeline:
      1. Embed user question
      2. Search ChromaDB for top-k relevant chunks
      3. Get conversation history from LangChain memory
      4. Build prompt
      5. Stream LLM response token-by-token
      6. Save exchange to MySQL + memory
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    vs:     VectorStore              = get_vector_store()
    memory: ConversationMemoryManager = get_memory()

    # ── Retrieve relevant chunks ──────────────────────────────────────────────
    hits          = vs.search(question, top_k=5)
    chunks_text   = [h["text"] for h in hits]
    chat_history  = memory.get_history_str()

    # ── Streaming generator that also saves to DB ─────────────────────────────
    async def generate():
        full_response = []

        try:
            async for token in stream_llm_response(question, chunks_text, chat_history):
                full_response.append(token)
                yield token
        except Exception as e:
            err_msg = f"\n\n⚠️  Streaming error: {e}"
            full_response.append(err_msg)
            yield err_msg
            return

        # ── After stream ends, persist to DB and memory ───────────────────────
        complete_response = "".join(full_response)

        # Save to MySQL
        try:
            history_record = ChatHistory(
                user_message=question,
                ai_response=complete_response,
            )

            db.add(history_record)
            await db.commit()

        except Exception as e:
            print(f"⚠️  Failed to save chat history: {e}")

        # Update LangChain memory
        memory.add_exchange(human=question, ai=complete_response)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


# ── GET /history ──────────────────────────────────────────────────────────────
@app.get("/history", summary="Get recent chat history")
async def get_chat_history(
    limit: int = 20,
    db:    AsyncSession = Depends(get_db),
):
    """Return the most recent chat exchanges from MySQL."""
    result = await db.execute(
        select(ChatHistory)
        .order_by(desc(ChatHistory.timestamp))
        .limit(limit)
    )
    rows = result.scalars().all()
    return [
        {
            "id":           r.id,
            "user_message": r.user_message,
            "ai_response":  r.ai_response,
            "timestamp":    r.timestamp.isoformat(),
        }
        for r in reversed(rows)   # chronological order
    ]


# ── GET /documents ────────────────────────────────────────────────────────────
@app.get("/documents", summary="List uploaded documents")
async def list_documents(db: AsyncSession = Depends(get_db)):
    """Return all documents stored in MySQL."""
    result = await db.execute(
        select(Document).order_by(desc(Document.upload_date))
    )
    rows = result.scalars().all()
    return [
        {
            "id":            r.id,
            "document_name": r.document_name,
            "upload_date":   r.upload_date.isoformat(),
            "chunk_count":   r.chunk_count,
        }
        for r in rows
    ]


# ── DELETE /memory ────────────────────────────────────────────────────────────
@app.delete("/memory", summary="Clear conversation memory")
async def clear_memory():
    """Reset the in-memory conversation history."""
    get_memory().clear()
    return {"message": "Conversation memory cleared."}


# ── GET /health ───────────────────────────────────────────────────────────────
@app.get("/health", summary="Health check")
async def health():
    vs = get_vector_store()
    return {
        "status":       "ok",
        "chroma_chunks": vs.count(),
    }


# ── Root redirect ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return JSONResponse(
        {"message": "HR RAG Chatbot API is running. Open /static/index.html for the UI."}
    )
