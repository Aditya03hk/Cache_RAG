"""Critic Agent - validates response quality and triggers revisions."""
 
from __future__ import annotations
 
from typing import Any
 
from src.agents.base_agent import BaseAgent
 
CRITIC_PROMPT = """You are a critical quality reviewer. Evaluate the generated response
against these criteria:
 
1. ACCURACY: Does it accurately reflect the source documents? (1-10)
2. COMPLETENESS: Does it fully answer the user's question? (1-10)
3. CLARITY: Is it well-written and easy to understand? (1-10)
4. RELEVANCE: Does it stay on-topic without hallucination? (1-10)
 
Format your evaluation as:
ACCURACY: <score>
COMPLETENESS: <score>
CLARITY: <score>
RELEVANCE: <score>
OVERALL: <average score>
NEEDS_REVISION: <true/false>
FEEDBACK: <specific improvement suggestions if revision needed>"""
 
 
class CriticAgent(BaseAgent):
    """Validates response quality and decides if revision is needed."""
 
    def __init__(self):
        super().__init__(name="CriticAgent", system_prompt=CRITIC_PROMPT)
        self.quality_threshold = 7.0
        self.max_revisions = 2
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Evaluate response quality."""
        query = state["query"]
        response = state.get("final_response", "")
        docs = state.get("retrieved_docs", [])
        revision_count = state.get("revision_count", 0)
 
        # Don't critique if max revisions reached
        if revision_count >= self.max_revisions:
            state["approved"] = True
            state["agent_trace"] = state.get("agent_trace", []) + ["Critic → max revisions, approved"]
            return state
 
        # Build evaluation context
        source_context = "\n".join(doc["content"][:200] for doc in docs[:5]) if docs else "No source docs"
 
        prompt = (
            f"User Query: {query}\n\n"
            f"Source Documents Summary:\n{source_context}\n\n"
            f"Generated Response:\n{response}\n\n"
            "Evaluate this response."
        )
 
        evaluation = await self._invoke_llm(prompt)
 
        # Parse evaluation
        needs_revision = "true" in evaluation.lower().split("NEEDS_REVISION:")[-1][:20] if "NEEDS_REVISION:" in evaluation else False
        overall_score = 8.0
 
        if "OVERALL:" in evaluation:
            try:
                score_str = evaluation.split("OVERALL:")[-1].split("\n")[0].strip()
                overall_score = float(score_str)
            except (ValueError, IndexError):
                pass
 
        if overall_score < self.quality_threshold and not needs_revision:
            needs_revision = True
 
        state["quality_score"] = overall_score
        state["approved"] = not needs_revision
        state["critic_feedback"] = evaluation
 
        if needs_revision:
            state["revision_count"] = revision_count + 1
            state["agent_trace"] = state.get("agent_trace", []) + [f"Critic → revise (score:{overall_score})"]
        else:
            state["agent_trace"] = state.get("agent_trace", []) + [f"Critic → approved (score:{overall_score})"]
 
        return state