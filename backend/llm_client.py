"""
llm_client.py - OpenRouter LLM client with streaming support
Uses httpx for async HTTP with SSE (Server-Sent Events) streaming.
"""

import os
import json
from typing import AsyncGenerator

import httpx
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1/chat/completions",
)
LLM_MODEL = os.getenv("LLM_MODEL", "stepfun/step-3.5-flash:free")

# ── Prompt template ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an HR assistant chatbot for a company.
Your sole purpose is to answer questions about HR policies using ONLY the provided context.
Be concise, professional, and helpful.
Never make up information that is not present in the context."""

HR_PROMPT_TEMPLATE = """You are an HR assistant chatbot for a company.

Rules:
1. If the user greets you (hi, hello, thanks, good morning, etc.), respond politely.
2. If the user asks about HR policies, answer ONLY using the provided HR policy context.
3. If the question is unrelated to HR policies, say:
"I can only help with questions related to company HR policies."
4. If the answer is not present in the HR policy context, respond with:
"Sorry, I could not find this information in the HR policy documents."

Context:
{retrieved_chunks}

Conversation History:
{chat_history}

User Question:
{user_question}

Answer:"""


def build_prompt(
    user_question: str,
    retrieved_chunks: list[str],
    chat_history: str,
) -> str:
    """Assemble the full prompt string."""
    context_str = "\n\n---\n\n".join(retrieved_chunks) if retrieved_chunks else "No relevant context found."
    return HR_PROMPT_TEMPLATE.format(
        retrieved_chunks=context_str,
        chat_history=chat_history,
        user_question=user_question,
    )


# ── Streaming generator ───────────────────────────────────────────────────────
async def stream_llm_response(
    user_question: str,
    retrieved_chunks: list[str],
    chat_history: str,
) -> AsyncGenerator[str, None]:
    """
    Async generator that yields LLM response tokens one-by-one.

    Sends a streaming request to OpenRouter and parses the
    SSE (Server-Sent Events) delta chunks.
    """
    if not OPENROUTER_API_KEY:
        yield "⚠️  OpenRouter API key is not configured. Please set OPENROUTER_API_KEY in your .env file."
        return

    prompt = build_prompt(user_question, retrieved_chunks, chat_history)

    headers = {
        "Authorization":  f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type":   "application/json",
        "HTTP-Referer":   "http://localhost:8000",   # Required by OpenRouter
        "X-Title":        "HR Policy Chatbot",
    }

    payload = {
        "model":    LLM_MODEL,
        "messages": [
            {"role": "system",  "content": SYSTEM_PROMPT},
            {"role": "user",    "content": prompt},
        ],
        "stream":      True,
        "temperature": 0.2,      # Low temp → factual, deterministic answers
        "max_tokens":  1024,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            OPENROUTER_BASE_URL,
            headers=headers,
            json=payload,
        ) as response:
            if response.status_code != 200:
                error_body = await response.aread()
                yield f"⚠️  LLM API error {response.status_code}: {error_body.decode()}"
                return

            async for line in response.aiter_lines():
                line = line.strip()

                # SSE format: lines start with "data: "
                if not line.startswith("data: "):
                    continue

                data = line[len("data: "):]

                # Stream end signal
                if data == "[DONE]":
                    break

                try:
                    chunk   = json.loads(data)
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta   = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content
                except (json.JSONDecodeError, KeyError):
                    # Silently skip malformed chunks
                    continue


# ── Non-streaming (for testing) ───────────────────────────────────────────────
async def get_llm_response(
    user_question: str,
    retrieved_chunks: list[str],
    chat_history: str,
) -> str:
    """Collect the full streamed response into a single string."""
    parts = []
    async for token in stream_llm_response(user_question, retrieved_chunks, chat_history):
        parts.append(token)
    return "".join(parts)
