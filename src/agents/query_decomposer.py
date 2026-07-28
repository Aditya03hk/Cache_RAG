"""Query Decomposition Agent - breaks complex queries into sub-queries."""
 
from __future__ import annotations
 
import json
from typing import Any
 
from src.agents.base_agent import BaseAgent
 
DECOMPOSER_PROMPT = """You are a query decomposition specialist. For complex multi
part questions, break them down into simpler sub-queries that can each be answered
independently.
 
Rules:- If the query is simple and can be answered directly, return it as a single sub-query- For complex queries, decompose into 2-4 focused sub-queries- Each sub-query should be self-contained and searchable- Preserve the user's original intent
 
Respond with a JSON array of sub-queries:
["sub-query 1", "sub-query 2", ...]
 
If the query is already simple, just return: ["<original query>"]"""
 
 
class QueryDecomposerAgent(BaseAgent):
    """Decomposes complex queries into sub-queries for better retrieval."""
 
    def __init__(self):
        super().__init__(name="QueryDecomposer",
system_prompt=DECOMPOSER_PROMPT)
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Decompose query if complex."""
        query = state["query"]
 
        response = await self._invoke_llm(query)
 
        # Parse sub-queries
        try:
            # Try to extract JSON array
            response = response.strip()
            if response.startswith("["):
                sub_queries = json.loads(response)
            else:
                # Try to find JSON in response
                start = response.find("[")
                end = response.rfind("]") + 1
                if start >= 0 and end > start:
                    sub_queries = json.loads(response[start:end])
                else:
                    sub_queries = [query]
        except (json.JSONDecodeError, ValueError):
            sub_queries = [query]
 
        state["sub_queries"] = sub_queries
        state["is_decomposed"] = len(sub_queries) > 1
        state["agent_trace"] = state.get("agent_trace", []) + [

f"Decomposer → {len(sub_queries)} sub-queries" if len(sub_queries) > 1 else "Decomposer → simple"
]
        return state
