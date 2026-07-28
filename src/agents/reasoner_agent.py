"""Reasoner Agent - chain-of-thought reasoning over documents."""
from __future__ import annotations
from typing import Any
from src.agents.base_agent import BaseAgent
REASONER_PROMPT = """You are an expert analytical reasoner. Your job is to perform deep
chain-of-thought reasoning over retrieved documents to answer the user's query.
Process:
1. UNDERSTAND: Identify what exactly the user wants to know
2. ANALYZE: Examine each piece of evidence from the documents
3. SYNTHESIZE: Combine insights, note agreements and contradictions
4. CONCLUDE: Form a well-reasoned answer with confidence assessment
Format your response as:
REASONING:
<step-by-step reasoning>
CONCLUSION:
<your synthesized answer>
CONFIDENCE: <0.0-1.0>
CITATIONS:
<list of source references used>"""
class ReasonerAgent(BaseAgent):
    """Performs chain-of-thought reasoning over retrieved documents."""
 
    def __init__(self):
        super().__init__(name="ReasonerAgent", system_prompt=REASONER_PROMPT)
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Reason over documents and produce analysis."""
        query = state["query"]
        docs = state.get("retrieved_docs", [])
        summary = state.get("retrieval_summary", "")
        chat_history = state.get("chat_history", [])
 
        # Build context
        context_parts = []
        if docs:
            for i, doc in enumerate(docs):
                source = doc.get("metadata", {}).get("source", "unknown")
                context_parts.append(f"[Source {i+1}: {source}]\n{doc['content']}")
 
        context = "\n\n---\n\n".join(context_parts) if context_parts else summary
 
        # Include conversation context
        history_str = ""
        if chat_history:
            recent = chat_history[-6:]
            history_str = "\nRecent conversation:\n" + "\n".join(
                f"{m['role']}: {m['content'][:150]}" for m in recent
            )
 
        prompt = f"User Query: {query}{history_str}\n\nRetrieved Knowledge:\n{context}"
        response = await self._invoke_llm(prompt)
 
        # Parse response
        conclusion = response
        confidence = 0.7
        citations = []
 
        if "CONCLUSION:" in response:
            conclusion = response.split("CONCLUSION:")[-1]
            if "CONFIDENCE:" in conclusion:
                parts = conclusion.split("CONFIDENCE:")
                conclusion = parts[0].strip()
                try:
                    conf_line = parts[1].split("\n")[0].strip()
                    confidence = float(conf_line)
                except (ValueError, IndexError):
                    pass
            if "CITATIONS:" in conclusion:
                cit_parts = conclusion.split("CITATIONS:")
                conclusion = cit_parts[0].strip()
                citations = [c.strip() for c in cit_parts[1].strip().split("\n") if c.strip()]
 
        state["reasoning"] = response
        state["conclusion"] = conclusion
        state["confidence"] = confidence
        state["citations"] = citations
        state["agent_trace"] = state.get("agent_trace", []) + [f"Reasoner → conf:{confidence:.1f}"]
        return state