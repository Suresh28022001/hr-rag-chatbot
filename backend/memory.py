"""
memory.py - LangChain conversation memory
Keeps a rolling window of recent exchanges so the LLM can
maintain conversation continuity across turns.
"""

from langchain.memory import ConversationBufferWindowMemory
from langchain_core.messages import HumanMessage, AIMessage


class ConversationMemoryManager:
    """
    Wraps LangChain ConversationBufferWindowMemory.

    Keeps the last `k` exchanges (human + AI pairs) in memory.
    Provides a formatted string of the history for prompt injection.
    """

    def __init__(self, k: int = 6):
        """
        Args:
            k: Number of recent conversation turns to remember.
               Each turn = 1 human message + 1 AI reply.
        """
        self.memory = ConversationBufferWindowMemory(
            k=k,
            return_messages=True,
            memory_key="chat_history",
            human_prefix="User",
            ai_prefix="Assistant",
        )

    def add_exchange(self, human: str, ai: str) -> None:
        """Save a completed human→AI exchange to memory."""
        self.memory.save_context(
            inputs={"input": human},
            outputs={"output": ai},
        )

    def get_history_str(self) -> str:
        """
        Return conversation history as a formatted string
        suitable for prompt injection.
        """
        messages = self.memory.load_memory_variables({}).get("chat_history", [])
        if not messages:
            return "No previous conversation."

        lines = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                lines.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage):
                lines.append(f"Assistant: {msg.content}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Reset conversation memory."""
        self.memory.clear()


# ── Session-level singletons ──────────────────────────────────────────────────
# For a simple single-user demo we keep one global memory instance.
# In a multi-user deployment, key this by session/user ID.

_memory: ConversationMemoryManager | None = None


def get_memory() -> ConversationMemoryManager:
    global _memory
    if _memory is None:
        _memory = ConversationMemoryManager(k=6)
    return _memory
