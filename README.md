# 🏢 HR Policy RAG Chatbot

A production-quality RAG (Retrieval-Augmented Generation) chatbot that answers HR policy questions from uploaded PDF documents. Built with FastAPI, ChromaDB, LangChain, MySQL, and OpenRouter LLM.

---

## Architecture Overview

```
Frontend (HTML/CSS/JS)
        │  streaming fetch
        ▼
FastAPI Backend (async)
   ├── POST /upload  → PDF → LangChain splitter → sentence-transformers → ChromaDB
   └── POST /chat    → embed question → ChromaDB search → LangChain memory → OpenRouter LLM → SSE stream
        │
   ┌────┴────────────────────────────────────┐
   │  MySQL          │  ChromaDB             │
   │  - documents    │  - text chunks        │
   │  - chat_history │  - embeddings         │
   └─────────────────┴───────────────────────┘
```

---

## Prerequisites

| Tool        | Version  | Install |
|-------------|----------|---------|
| Python      | ≥ 3.11   | python.org |
| MySQL       | ≥ 8.0    | mysql.com |
| pip         | latest   | included |

---

## Step-by-Step Setup

### Step 1 — Clone / create project folder

```bash
# Your project is already in hr-rag-chatbot/
cd hr-rag-chatbot
```

---

### Step 2 — Create Python virtual environment

```bash
python -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** First run downloads the `all-MiniLM-L6-v2` model (~90 MB). Cached after that.

---

### Step 4 — Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your values:

```env
# Required: get a free key at https://openrouter.ai/
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# MySQL credentials
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=hr_chatbot
```

---

### Step 5 — Set up MySQL database

```bash
# Option A: Run the SQL script
mysql -u root -p < setup_db.sql

# Option B: Manual steps
mysql -u root -p
```

```sql
CREATE DATABASE hr_chatbot DEFAULT CHARACTER SET utf8mb4;
USE hr_chatbot;
-- Tables are auto-created by SQLAlchemy on first run
EXIT;
```

---

### Step 6 — Create required directories

```bash
mkdir -p chroma_db uploads
```

These are auto-created if missing, but creating them manually avoids permission issues.

---

### Step 7 — Run the backend

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

You should see:
```
🚀 Starting HR RAG Chatbot...
📦 Loading embedding model: all-MiniLM-L6-v2
✅ Embedding model loaded.
✅ Database tables initialized.
📊 ChromaDB has 0 chunks stored.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

---

### Step 8 — Open the frontend

Open your browser and go to:
```
http://localhost:8000/static/index.html
```

Or open `frontend/index.html` directly as a file.

---

## Usage

### 1. Upload HR Documents

- Click **"Select & Upload"** in the sidebar
- Choose any HR policy PDF (e.g., Employee Handbook, Leave Policy)
- Wait for indexing to complete (shows chunk count)

### 2. Chat with Documents

- Type your question in the input box
- Press **Enter** or click the send button
- Responses stream in real-time from the LLM
- The chatbot remembers context across turns

### 3. Multi-turn Conversation Example

```
User: What is the maternity leave policy?
AI:   Employees are entitled to 26 weeks of maternity leave...

User: How many days can I extend it?
AI:   Based on the policy, maternity leave can be extended by...
      (understands "it" refers to maternity leave)
```

---

## API Reference

### POST /upload
Upload and index a PDF document.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@employee_handbook.pdf"
```

Response:
```json
{
  "message": "Document uploaded and indexed successfully.",
  "document_id": 1,
  "document_name": "employee_handbook.pdf",
  "chunks_stored": 87
}
```

---

### POST /chat
Ask a question (streaming response).

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the annual leave entitlement?"}' \
  --no-buffer
```

Response: `text/event-stream` — tokens stream in real-time.

---

### GET /documents
List all uploaded documents.

```bash
curl http://localhost:8000/documents
```

---

### GET /history
Get recent chat history.

```bash
curl http://localhost:8000/history?limit=10
```

---

### DELETE /memory
Clear in-memory conversation history.

```bash
curl -X DELETE http://localhost:8000/memory
```

---

### GET /health
Health check.

```bash
curl http://localhost:8000/health
```

---

## Project Structure

```
hr-rag-chatbot/
├── .env.example              # Environment variables template
├── .env                      # Your config (git-ignored)
├── requirements.txt          # Python dependencies
├── setup_db.sql              # MySQL setup script
├── chroma_db/                # ChromaDB persistent storage (auto-created)
├── uploads/                  # Uploaded PDF files (auto-created)
│
├── backend/
│   ├── main.py               # FastAPI app + all endpoints
│   ├── database.py           # SQLAlchemy models + MySQL connection
│   ├── vector_store.py       # ChromaDB manager + sentence-transformers
│   ├── document_processor.py # PDF extraction + LangChain text splitting
│   ├── memory.py             # LangChain conversation memory
│   └── llm_client.py         # OpenRouter API + streaming
│
└── frontend/
    └── index.html            # Single-file chat UI
```

---

## Technology Decisions

| Component         | Technology                         | Reason |
|-------------------|------------------------------------|--------|
| Backend Framework | FastAPI (async)                    | High performance, native async/streaming |
| LLM              | stepfun/step-3.5-flash via OpenRouter | Free tier, fast responses |
| Embeddings       | sentence-transformers all-MiniLM-L6-v2 | Free, runs locally, good quality |
| Vector DB        | ChromaDB (persistent local)        | Zero setup, excellent Python integration |
| Text splitting   | LangChain RecursiveCharacterTextSplitter | Smart semantic splitting |
| Conversation memory | LangChain ConversationBufferWindowMemory | Rolling window, prevents context overflow |
| Metadata DB      | MySQL + SQLAlchemy async           | Reliable, production-grade |
| HTTP client      | httpx                              | Async streaming support |
| PDF parsing      | pypdf                              | Lightweight, no dependencies |

---

## Configuration Options

All configurable via `.env`:

| Variable         | Default                          | Description |
|------------------|----------------------------------|-------------|
| `OPENROUTER_API_KEY` | required                    | OpenRouter API key |
| `LLM_MODEL`      | `stepfun/step-3.5-flash:free`   | LLM model to use |
| `EMBEDDING_MODEL`| `all-MiniLM-L6-v2`              | Sentence transformer model |
| `CHUNK_SIZE`     | `800`                            | Characters per chunk |
| `CHUNK_OVERLAP`  | `150`                            | Overlap between chunks |
| `CHROMA_PERSIST_DIR` | `./chroma_db`               | ChromaDB storage path |
| `UPLOAD_DIR`     | `./uploads`                      | PDF upload directory |

---

## Troubleshooting

**`ModuleNotFoundError`**
→ Make sure your virtualenv is activated: `source venv/bin/activate`

**MySQL connection refused**
→ Check MySQL is running: `sudo service mysql start`
→ Verify credentials in `.env`

**OpenRouter API errors**
→ Check your API key at https://openrouter.ai/keys
→ The free model   rate limits — wait a moment and retry

**ChromaDB permission error**
→ `mkdir -p chroma_db && chmod 755 chroma_db`

**Empty responses from chatbot**
→ Upload at least one PDF document before chatting
→ Check `/health` endpoint to confirm chunks are indexed

---

## Getting a Free OpenRouter API Key

1. Go to https://openrouter.ai/
2. Sign up (free)
3. Go to **Keys** → **Create Key**
4. Copy to `.env` as `OPENROUTER_API_KEY`
5. The `stepfun/step-3.5-flash:free` model is free with no credit required
