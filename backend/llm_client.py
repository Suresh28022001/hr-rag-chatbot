"""
llm_client.py — OpenRouter streaming client
Friendly prompt + debug logging of full prompt and retrieval accuracy.
"""
from __future__ import annotations
import os, json
from typing import AsyncGenerator

import httpx
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/chat/completions")
LLM_MODEL           = os.getenv("LLM_MODEL", "stepfun/step-3.5-flash:free")

# ── Prompts ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are Maya, a warm and friendly HR assistant at this company.
Your job is to help employees understand HR policies clearly and helpfully.

Personality:
- Greet users naturally on their first message (e.g. "Hi there! 😊", "Hello! Happy to help.")
- Be conversational, warm, and human — not robotic or overly formal.
- Use the employee's question to understand what they really need.
- Give clear, structured answers when the policy has multiple points.
- If a follow-up question is vague (like "what about other days?"), use the conversation
  history to understand what topic they are asking about, and search accordingly.

Rules:
- Answer ONLY from the HR policy context provided. Never guess or make up policies.
- If the answer is genuinely not in the documents, say so in a friendly way:
  e.g. "I couldn't find that specific detail in our HR policy documents — you may want
  to check with your HR team directly! 😊"
- Never say "Sorry, I could not find..." in a cold robotic way. Be warm about it.
"""

PROMPT_TEMPLATE = """\
You are Maya, a friendly HR assistant. Answer using ONLY the HR policy context below.

=== HR POLICY CONTEXT ===
{context}

=== CONVERSATION HISTORY ===
{history}

=== EMPLOYEE'S QUESTION ===
{question}

Instructions:
- Use conversation history to understand follow-up questions (e.g. if they ask
  "what about other days?" after asking about dress code, answer about dress code
  for other days using the context above).
- Be warm, friendly, and clear. Use bullet points for multi-part answers.
- If the answer is not in the context, say so in a friendly helpful tone.

Answer:"""


def build_prompt(question: str, chunks: list[str], history: str) -> str:
    ctx = "\n\n---\n\n".join(chunks) if chunks else "No relevant HR policy context was found."
    return PROMPT_TEMPLATE.format(context=ctx, history=history, question=question)


def print_debug(question: str, search_query: str, chunks: list[dict], history: str, prompt: str):
    """Print full debug info to terminal for every request."""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"🔍 FOLLOW-UP DETECTION")
    print(f"   Original question : {question}")
    print(f"   Search query used  : {search_query}")
    print(f"{sep}")
    print(f"📚 RETRIEVED CHUNKS ({len(chunks)} results)")
    for i, c in enumerate(chunks):
        print(f"   [{i+1}] distance={c['distance']:.4f} | doc={c['document_name']}")
        preview = c['text'][:120].replace('\n', ' ')
        print(f"       \"{preview}…\"")
    print(f"{sep}")
    print(f"🧠 CONVERSATION HISTORY")
    print(f"   {history.replace(chr(10), chr(10)+'   ')}")
    print(f"{sep}")
    print(f"📝 FULL PROMPT SENT TO LLM")
    print(prompt)
    print(f"{sep}\n")


async def stream_llm_response(
    question: str,
    chunks: list[dict],       # now receives full hit dicts with distance + doc name
    history: str,
    search_query: str = "",   # the enriched query used for search
) -> AsyncGenerator[str, None]:
    if not OPENROUTER_API_KEY:
        yield "⚠️ OpenRouter API key not configured. Please set OPENROUTER_API_KEY in your .env file."
        return

    chunk_texts = [c["text"] if isinstance(c, dict) else c for c in chunks]
    prompt      = build_prompt(question, chunk_texts, history)

    # Print debug info to terminal
    print_debug(question, search_query or question, chunks, history, prompt)

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type":  "application/json",
        "HTTP-Referer":  "http://localhost:8000",
        "X-Title":       "HR Policy Chatbot",
    }
    payload = {
        "model":       LLM_MODEL,
        "messages":    [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "stream":      True,
        "temperature": 0.4,   # slightly higher = more natural, friendly tone
        "max_tokens":  1024,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream("POST", OPENROUTER_BASE_URL, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                yield f"⚠️ LLM error {resp.status_code}: {body.decode()}"
                return
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk   = json.loads(data)
                    content = chunk["choices"][0]["delta"].get("content")
                    if content:
                        yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue