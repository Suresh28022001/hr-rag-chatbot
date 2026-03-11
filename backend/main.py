"""
main.py — FastAPI v2 (fixed follow-up retrieval + friendly prompt debug logging)
"""
from __future__ import annotations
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

from database           import init_db, get_db, User, Document, ChatSession, ChatMessage, AsyncSessionLocal
from auth               import hash_password, verify_password, create_access_token, require_hr, require_any
from vector_store       import get_vector_store
from document_processor import get_processor, SUPPORTED_TYPES
from memory             import get_session_memory, clear_session_memory
from llm_client         import stream_llm_response


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting HR RAG Chatbot v2…")
    await init_db()
    vs = get_vector_store()
    print(f"📊 ChromaDB: {vs.count()} chunks indexed")
    yield
    print("👋 Shutting down.")


app = FastAPI(title="HR Policy RAG Chatbot v2", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_dir):
    app.mount("/app", StaticFiles(directory=frontend_dir, html=True), name="frontend")


# ── Schemas ───────────────────────────────────────────────────────────────────
class RegisterIn(BaseModel):
    username: str
    email:    str
    password: str
    role:     str = "user"

class LoginIn(BaseModel):
    username: str
    password: str

class ChatIn(BaseModel):
    question: str

class SessionIn(BaseModel):
    title: str = "New conversation"


# ── Auth ──────────────────────────────────────────────────────────────────────
@app.post("/auth/register", status_code=201, tags=["Auth"])
async def register(body: RegisterIn, db: AsyncSession = Depends(get_db)):
    if body.role not in ("hr", "user"):
        raise HTTPException(400, "role must be 'hr' or 'user'")
    dup = await db.execute(
        select(User).where((User.username == body.username) | (User.email == body.email))
    )
    if dup.scalar_one_or_none():
        raise HTTPException(409, "Username or email already registered.")
    user = User(username=body.username, email=body.email,
                password_hash=hash_password(body.password), role=body.role)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    token = create_access_token({"sub": str(user.id), "role": user.role})
    return {"access_token": token, "token_type": "bearer",
            "user": {"id": user.id, "username": user.username, "role": user.role}}


@app.post("/auth/login", tags=["Auth"])
async def login(body: LoginIn, db: AsyncSession = Depends(get_db)):
    res  = await db.execute(select(User).where(User.username == body.username))
    user = res.scalar_one_or_none()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Invalid username or password.")
    if not user.is_active:
        raise HTTPException(403, "Account is disabled.")
    token = create_access_token({"sub": str(user.id), "role": user.role})
    return {"access_token": token, "token_type": "bearer",
            "user": {"id": user.id, "username": user.username, "role": user.role}}


@app.get("/auth/me", tags=["Auth"])
async def me(current_user: User = Depends(require_any)):
    return {"id": current_user.id, "username": current_user.username,
            "email": current_user.email, "role": current_user.role}


# ── HR ────────────────────────────────────────────────────────────────────────
@app.post("/hr/upload", tags=["HR"])
async def upload_document(file: UploadFile = File(...),
                          db: AsyncSession = Depends(get_db),
                          hr: User = Depends(require_hr)):
    ext = ("." + file.filename.rsplit(".", 1)[-1].lower()) if "." in file.filename else ""
    if ext not in SUPPORTED_TYPES:
        raise HTTPException(400, f"Unsupported type '{ext}'. Allowed: {', '.join(SUPPORTED_TYPES.keys())}")
    content = await file.read()
    if not content:
        raise HTTPException(400, "File is empty.")
    try:
        _, file_type, chunks = get_processor().process(file.filename, content)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Processing failed: {e}")
    if not chunks:
        raise HTTPException(422, "No text could be extracted.")
    stored = get_vector_store().add_chunks(chunks, document_name=file.filename)
    doc = Document(document_name=file.filename, file_type=file_type,
                   chunk_count=stored, uploaded_by=hr.id)
    db.add(doc)
    await db.commit()
    await db.refresh(doc)
    return {"message": "Uploaded and indexed.", "document_id": doc.id,
            "document_name": doc.document_name, "file_type": file_type, "chunks_stored": stored}


@app.get("/hr/documents", tags=["HR"])
async def list_documents(db: AsyncSession = Depends(get_db), hr: User = Depends(require_hr)):
    res  = await db.execute(select(Document).order_by(desc(Document.upload_date)))
    docs = res.scalars().all()
    return [{"id": d.id, "document_name": d.document_name, "file_type": d.file_type,
             "upload_date": d.upload_date.isoformat(), "chunk_count": d.chunk_count} for d in docs]


@app.delete("/hr/documents/{doc_id}", tags=["HR"])
async def delete_document(doc_id: int, db: AsyncSession = Depends(get_db),
                          hr: User = Depends(require_hr)):
    res = await db.execute(select(Document).where(Document.id == doc_id))
    doc = res.scalar_one_or_none()
    if not doc:
        raise HTTPException(404, "Document not found.")
    get_vector_store().delete_by_document(doc.document_name)
    await db.delete(doc)
    await db.commit()
    return {"message": f"'{doc.document_name}' deleted."}


# ── Chat ──────────────────────────────────────────────────────────────────────
@app.post("/chat/session", tags=["Chat"])
async def create_session(body: SessionIn, db: AsyncSession = Depends(get_db),
                         user: User = Depends(require_any)):
    session = ChatSession(user_id=user.id, title=body.title)
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return {"id": session.id, "title": session.title, "created_at": session.created_at.isoformat()}


@app.get("/chat/sessions", tags=["Chat"])
async def list_sessions(db: AsyncSession = Depends(get_db), user: User = Depends(require_any)):
    res      = await db.execute(
        select(ChatSession).where(ChatSession.user_id == user.id)
        .order_by(desc(ChatSession.updated_at))
    )
    sessions = res.scalars().all()
    result   = []
    for s in sessions:
        msg_res = await db.execute(
            select(ChatMessage).where(ChatMessage.session_id == s.id)
            .order_by(ChatMessage.timestamp).limit(1)
        )
        first   = msg_res.scalar_one_or_none()
        preview = (first.user_message[:65] + "…" if first and len(first.user_message) > 65
                   else first.user_message if first else "Empty conversation")
        result.append({"id": s.id, "title": s.title, "preview": preview,
                        "updated_at": s.updated_at.isoformat(), "created_at": s.created_at.isoformat()})
    return result


@app.get("/chat/{session_id}/messages", tags=["Chat"])
async def get_messages(session_id: int, db: AsyncSession = Depends(get_db),
                       user: User = Depends(require_any)):
    res = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    if not res.scalar_one_or_none():
        raise HTTPException(404, "Session not found.")
    msg_res  = await db.execute(
        select(ChatMessage).where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.timestamp)
    )
    messages = msg_res.scalars().all()
    return [{"id": m.id, "user_message": m.user_message,
             "ai_response": m.ai_response, "timestamp": m.timestamp.isoformat()}
            for m in messages]


@app.post("/chat/{session_id}", tags=["Chat"])
async def chat(session_id: int, body: ChatIn,
               db: AsyncSession = Depends(get_db), user: User = Depends(require_any)):

    res     = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = res.scalar_one_or_none()
    if not session:
        raise HTTPException(404, "Session not found.")

    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Question cannot be empty.")

    memory  = get_session_memory(session_id)
    history = memory.history_str()

    # ── Smart search query for follow-up questions ────────────────────────────
    # Short vague questions like "what about other days?" retrieve nothing useful
    # on their own. Prepend the last user message to give ChromaDB topic context.
    last_human   = memory.last_human()
    search_query = question

    if last_human and len(question.split()) <= 8:
        search_query = f"{last_human} {question}"
        print(f"\n🔗 Follow-up enrichment:")
        print(f"   User asked    : '{question}'")
        print(f"   Search query  : '{search_query}'")
    else:
        print(f"\n❓ New question search query: '{search_query}'")

    hits = get_vector_store().search(search_query, top_k=5)

    # Auto-title session from first question
    if session.title == "New conversation":
        session.title = question[:50] + ("…" if len(question) > 50 else "")
        await db.commit()

    async def generate():
        full = []
        try:
            async for token in stream_llm_response(question, hits, history, search_query):
                full.append(token)
                yield token
        except Exception as e:
            msg = f"\n\n⚠️ Streaming error: {e}"
            full.append(msg)
            yield msg
            return

        complete = "".join(full)
        try:
            async with AsyncSessionLocal() as s2:
                s2.add(ChatMessage(session_id=session_id, user_message=question, ai_response=complete))
                res2  = await s2.execute(select(ChatSession).where(ChatSession.id == session_id))
                sess2 = res2.scalar_one_or_none()
                if sess2:
                    sess2.updated_at = datetime.utcnow()
                await s2.commit()
        except Exception as e:
            print(f"⚠️ DB save failed: {e}")

        memory.add(question, complete)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.delete("/chat/{session_id}", tags=["Chat"])
async def delete_session(session_id: int, db: AsyncSession = Depends(get_db),
                         user: User = Depends(require_any)):
    res = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = res.scalar_one_or_none()
    if not session:
        raise HTTPException(404, "Session not found.")
    await db.delete(session)
    await db.commit()
    clear_session_memory(session_id)
    return {"message": "Session deleted."}


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATE  /evaluate/*  (any authenticated user)
# ═══════════════════════════════════════════════════════════════════════════════
class RetrieveIn(BaseModel):
    question: str
    top_k: int = 5

class EvalIn(BaseModel):
    question:        str
    expected_answer: str
    top_k:           int = 5


@app.post("/evaluate/retrieve", tags=["Evaluate"])
async def eval_retrieve(body: RetrieveIn, user: User = Depends(require_any)):
    """
    Return the top-k chunks ChromaDB would retrieve for a question.
    Used by run_eval.py and the dashboard.
    """
    hits = get_vector_store().search(body.question, top_k=body.top_k)
    return {
        "question":    body.question,
        "total_chunks":get_vector_store().count(),
        "hits":        hits,
    }


@app.post("/evaluate/score", tags=["Evaluate"])
async def eval_score(body: EvalIn, user: User = Depends(require_any)):
    """
    Full evaluation of one question:
    Retrieve → generate answer → score all 8 metrics → return results.
    """
    import sys, os
    eval_dir = os.path.join(os.path.dirname(__file__), "..", "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)

    from evaluator import EvalSample, evaluate_sample

    # Retrieve
    hits      = get_vector_store().search(body.question, top_k=body.top_k)
    chunks    = [h["text"]     for h in hits]
    distances = [h["distance"] for h in hits]

    # Generate answer
    from llm_client import stream_llm_response
    from memory     import SessionMemory
    mem     = SessionMemory()
    history = mem.history_str()
    tokens  = []
    async for token in stream_llm_response(body.question, hits, history, body.question):
        tokens.append(token)
    answer = "".join(tokens)

    # Score
    sample = EvalSample(
        question=body.question,
        expected_answer=body.expected_answer,
        retrieved_chunks=chunks,
        generated_answer=answer,
        chunk_distances=distances,
    )
    result = evaluate_sample(sample)

    return {
        "question":        result.question,
        "expected_answer": result.expected_answer,
        "generated_answer":result.generated_answer,
        "rag_score":       result.rag_score,
        "passed":          result.passed,
        "metrics":         [{"name": m.name, "score": m.score, "explanation": m.explanation}
                            for m in result.metrics],
        "retrieved_chunks":result.retrieved_chunks,
        "chunk_distances": result.chunk_distances,
    }


@app.post("/evaluate/batch", tags=["Evaluate"])
async def eval_batch(user: User = Depends(require_any)):
    """
    Run all test cases from test_cases.json and return aggregate results.
    """
    import sys, os, json as _json
    eval_dir  = os.path.join(os.path.dirname(__file__), "..", "eval")
    test_file = os.path.join(eval_dir, "test_cases.json")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)

    if not os.path.exists(test_file):
        raise HTTPException(404, "test_cases.json not found in eval/ folder.")

    with open(test_file) as f:
        data = _json.load(f)

    from evaluator import EvalSample, evaluate_sample, PASS_THRESHOLD
    from llm_client import stream_llm_response
    from memory     import SessionMemory

    results = []
    for tc in data["test_cases"]:
        hits      = get_vector_store().search(tc["question"], top_k=5)
        chunks    = [h["text"]     for h in hits]
        distances = [h["distance"] for h in hits]
        mem       = SessionMemory()
        tokens    = []
        async for token in stream_llm_response(tc["question"], hits, mem.history_str(), tc["question"]):
            tokens.append(token)
        answer = "".join(tokens)

        sample = EvalSample(
            question=tc["question"],
            expected_answer=tc["expected_answer"],
            retrieved_chunks=chunks,
            generated_answer=answer,
            chunk_distances=distances,
        )
        r = evaluate_sample(sample)
        results.append({
            "id":              tc["id"],
            "category":        tc.get("category", ""),
            "question":        r.question,
            "expected_answer": r.expected_answer,
            "generated_answer":r.generated_answer,
            "rag_score":       r.rag_score,
            "passed":          r.passed,
            "metrics":         [{"name": m.name, "score": m.score, "explanation": m.explanation}
                                for m in r.metrics],
            "retrieved_chunks":r.retrieved_chunks,
            "chunk_distances": r.chunk_distances,
        })

    passed   = sum(1 for r in results if r["passed"])
    avg      = round(sum(r["rag_score"] for r in results) / len(results), 3) if results else 0
    return {"total": len(results), "passed": passed, "avg_rag_score": avg,
            "pass_threshold": PASS_THRESHOLD, "results": results}


# ── Misc ──────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Misc"])
async def health():
    return {"status": "ok", "chroma_chunks": get_vector_store().count()}


@app.get("/", tags=["Misc"])
async def root():
    return JSONResponse({"message": "HR RAG Chatbot v2", "ui": "/app/index.html"})