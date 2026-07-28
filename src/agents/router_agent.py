"""Router Agent - classifies query intent and routes to appropriate pipeline."""
 
from __future__ import annotations
 
from typing import Any
 
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
 
from src.agents.base_agent import BaseAgent
 
ROUTER_PROMPT = """You are a query routing specialist. Classify the user's query into
exactly ONE of these categories:
 - "retrieval" — The user is asking a question that requires searching a knowledge base (facts,
documents, explanations about uploaded content)- "web_search" — The user wants current/real-time information, news, or facts NOT likely in
the knowledge base (latest events, live data, general world knowledge)- "code" — The user wants code generation, debugging, code explanation, or programming
help- "conversational" — General chat, greetings, opinions, or queries that don't need document
retrieval
 
Rules:- If the query is about uploaded documents or specific domain knowledge → "retrieval"- If it asks about current events, real-time data, or general factual questions → "web_search"  - If it asks to write/fix/explain code → "code"- If it's a greeting or casual question → "conversational"
 
Respond with ONLY the category name, nothing else."""
 
 
class RouterAgent(BaseAgent):
    """Routes queries to the appropriate agent pipeline."""
 
    def __init__(self):
        super().__init__(name="RouterAgent", system_prompt=ROUTER_PROMPT)
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Classify query and set route in state."""
        query = state["query"]
        chat_history = state.get("chat_history", [])
 
        # Include recent history for context
        history_context = ""
        if chat_history:
            recent = chat_history[-4:]
            history_context = "\n".join(
                f"{m['role']}: {m['content'][:100]}" for m in recent
            )
 
        prompt = f"Chat history:\n{history_context}\n\nUser query: {query}" if history_context else query
        route = await self._invoke_llm(prompt)
        route = route.strip().lower().strip('"')
 
        # Validate route
        valid_routes = {"retrieval", "web_search", "code", "conversational"}
        if route not in valid_routes:
            route = "retrieval"  # Default to retrieval
 
        state["route"] = route
        state["agent_trace"] = state.get("agent_trace", []) + [f"Router → {route}"]
        return state