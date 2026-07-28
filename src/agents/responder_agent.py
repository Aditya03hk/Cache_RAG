"""Responder Agent - generates final polished response."""
 
from __future__ import annotations
 
from typing import Any
 
from src.agents.base_agent import BaseAgent
 
RESPONDER_PROMPT = """You are a response generation specialist. Your job is to take the
analysis/conclusion from other agents and craft a polished, user-friendly response.
 
Guidelines:- Be clear, concise, and well-structured- Use markdown formatting (headers, bullets, code blocks) where appropriate- Include source citations when available- If confidence is low, acknowledge uncertainty- Match the tone to the query (technical for technical questions, casual for greetings)
- Do NOT add information that wasn't in the provided analysis"""
 
 
class ResponderAgent(BaseAgent):
    """Generates the final polished response for the user."""
 
    def __init__(self):
        super().__init__(name="ResponderAgent", system_prompt=RESPONDER_PROMPT)
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Generate final response."""
        query = state["query"]
        conclusion = state.get("conclusion", "")
        confidence = state.get("confidence", 0.5)
        citations = state.get("citations", [])
        route = state.get("route", "retrieval")
 
        citations_text = "\n".join(f"- {c}" for c in citations) if citations else "None"
 
        prompt = (
            f"Original Question: {query}\n\n"
            f"Analysis/Answer:\n{conclusion}\n\n"
            f"Sources:\n{citations_text}\n\n"
            f"Confidence: {confidence}\n"
            f"Query Type: {route}\n\n"
            "Generate the final response for the user."
        )
 
        response = await self._invoke_llm(prompt)
 
        state["final_response"] = response
        state["agent_trace"] = state.get("agent_trace", []) + ["Responder → done"]
        return state