"""Conversation memory with sliding window and summarization."""
 
from __future__ import annotations
 
import json
import time
from pathlib import Path
from typing import Any
 
import structlog
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
 
from src.config import get_settings
 
logger = structlog.get_logger(__name__)
 
 
class ConversationMemory:
    """
    Hybrid conversation memory:
    - Keeps last N messages in full (sliding window)
    - Summarizes older messages to retain context without token bloat
    - Persists to disk for session continuity
    """
 
    def __init__(self, session_id: str = "default"):
        self.settings = get_settings()
        self.session_id = session_id
        self.messages: list[dict[str, str]] = []
        self.summary: str = ""
        self.max_messages = self.settings.memory.max_messages
        self.summary_after = self.settings.memory.summary_after
        self._persist_dir = Path(self.settings.memory.persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
 
        # Load existing session if persisted
        if self.settings.memory.persist:
            self._load()
 
    def add_message(self, role: str, content: str) -> None:
        """Add a message to memory."""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": time.time(),
        })
 
        # Trigger summarization if window exceeded
        if len(self.messages) > self.max_messages:
            self._summarize_old_messages()
 
        if self.settings.memory.persist:
            self._save()
 
    def get_context(self) -> dict[str, Any]:
        """Get memory context for agents."""
        return {
            "summary": self.summary,
            "recent_messages": self.messages[-self.summary_after:],
            "total_messages": len(self.messages),
        }
 
    def get_chat_history(self) -> list[dict[str, str]]:
        """Get recent chat history for display."""
        return [{"role": m["role"], "content": m["content"]} for m in self.messages]
 
    def get_context_string(self) -> str:
        """Get formatted context string for LLM."""
        parts = []
        if self.summary:
            parts.append(f"Conversation Summary: {self.summary}")
        if self.messages:
            recent = self.messages[-self.summary_after:]
            parts.append("Recent Messages:")
            for m in recent:
                parts.append(f"  {m['role']}: {m['content'][:200]}")
        return "\n".join(parts)
 
    def _summarize_old_messages(self) -> None:
        """Summarize older messages to compress memory."""
        # Keep recent messages, summarize the rest
        old_messages = self.messages[:-self.summary_after]
        self.messages = self.messages[-self.summary_after:]
 
        # Build summary text from old messages
        old_text = "\n".join(f"{m['role']}: {m['content'][:150]}" for m in old_messages)
 
        # Simple summary (async summarization handled in graph)
        if self.summary:
            self.summary = f"{self.summary}\n\nAdditional context: {old_text[:500]}"
        else:
            self.summary = f"Earlier conversation covered: {old_text[:500]}"
 
        logger.info("memory_summarized", kept=len(self.messages),
summarized=len(old_messages))
 
    async def async_summarize(self) -> None:
        """Use LLM to create a proper summary of old messages."""
        if not self.summary:
            return
 
        try:
            settings = get_settings()
            llm = ChatOpenAI(
                model=settings.llm.model,
                api_key=settings.openai_api_key,
                temperature=0,
                max_tokens=300,
            )
            response = await llm.ainvoke([
                SystemMessage(content="Summarize this conversation history in 2-3 concise sentences, capturing key topics and context."),
                HumanMessage(content=self.summary),
            ])
            self.summary = response.content
            logger.info("memory_llm_summarized")
        except Exception as e:
            logger.warning("memory_summarize_error", error=str(e))
 
    def clear(self) -> None:
        """Clear all memory."""
        self.messages = []
        self.summary = ""
        if self.settings.memory.persist:
            self._save()
 
    def _save(self) -> None:
        """Persist memory to disk."""
        data = {
            "session_id": self.session_id,
            "messages": self.messages,
            "summary": self.summary,
        }
        path = self._persist_dir / f"{self.session_id}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
 
    def _load(self) -> None:
        """Load memory from disk."""
        path = self._persist_dir / f"{self.session_id}.json"
        if path.exists():
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                self.messages = data.get("messages", [])
                self.summary = data.get("summary", "")
                logger.info("memory_loaded", session=self.session_id,
messages=len(self.messages))
            except Exception as e:
                logger.warning("memory_load_error", error=str(e))