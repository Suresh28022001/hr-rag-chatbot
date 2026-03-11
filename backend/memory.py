"""
memory.py — Per-session LangChain conversation memory
Keyed by session_id so each user conversation stays isolated.
"""
from __future__ import annotations
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.messages import HumanMessage, AIMessage


class SessionMemory:
    def __init__(self, k: int = 8):
        self.memory = ConversationBufferWindowMemory(
            k=k, return_messages=True,
            memory_key="chat_history",
            human_prefix="User", ai_prefix="Assistant",
        )

    def add(self, human: str, ai: str):
        self.memory.save_context({"input": human}, {"output": ai})

    def history_str(self) -> str:
        """Return formatted conversation history for prompt injection."""
        msgs = self.memory.load_memory_variables({}).get("chat_history", [])
        if not msgs:
            return "No previous conversation."
        lines = []
        for m in msgs:
            if isinstance(m, HumanMessage):
                lines.append(f"User: {m.content}")
            elif isinstance(m, AIMessage):
                lines.append(f"Assistant: {m.content}")
        return "\n".join(lines)

    def last_human(self) -> str | None:
        """Return the most recent user message, or None if no history yet."""
        msgs = self.memory.load_memory_variables({}).get("chat_history", [])
        for m in reversed(msgs):
            if isinstance(m, HumanMessage):
                return m.content
        return None

    def clear(self):
        self.memory.clear()


# ── Session-keyed store ───────────────────────────────────────────────────────
_sessions: dict[int, SessionMemory] = {}


def get_session_memory(session_id: int) -> SessionMemory:
    if session_id not in _sessions:
        _sessions[session_id] = SessionMemory()
    return _sessions[session_id]


def clear_session_memory(session_id: int):
    if session_id in _sessions:
        _sessions[session_id].clear()
        del _sessions[session_id]