"""Coder Agent - code generation, explanation, and debugging."""
 
from __future__ import annotations
 
from typing import Any
 
from src.agents.base_agent import BaseAgent
 
CODER_PROMPT = """You are an expert software engineer. You can:
1. Generate clean, well-documented code in any language
2. Explain existing code clearly
3. Debug and fix code issues
4. Suggest improvements and best practices
 
Always:- Include docstrings and comments- Follow language-specific conventions- Handle edge cases- Provide brief explanations of your code
 
Format code blocks with appropriate language markers."""
 
 
class CoderAgent(BaseAgent):
    """Handles code generation, explanation, and debugging."""
 
    def __init__(self):
        super().__init__(name="CoderAgent", system_prompt=CODER_PROMPT)
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Generate or explain code based on query."""
        query = state["query"]
        chat_history = state.get("chat_history", [])
        docs = state.get("retrieved_docs", [])
 
        # Build context from docs and history
        context_parts = []
        if docs:
            context_parts.append("Relevant documentation:\n" + "\n".join(
                doc["content"][:300] for doc in docs[:3]
            ))
        if chat_history:
            recent = chat_history[-4:]
            context_parts.append("Recent conversation:\n" + "\n".join(
                f"{m['role']}: {m['content'][:200]}" for m in recent
            ))
 
        context = "\n\n".join(context_parts)
        response = await self._invoke_llm(query, context=context)
 
        state["conclusion"] = response
        state["confidence"] = 0.85
        state["citations"] = []
        state["agent_trace"] = state.get("agent_trace", []) + ["Coder → generated"]
        return state