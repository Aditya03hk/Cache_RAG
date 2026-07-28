"""Hallucination Guardrail - detects and prevents hallucinated responses."""
 
from __future__ import annotations
 
from typing import Any
 
from src.agents.base_agent import BaseAgent
 
GUARDRAIL_PROMPT = """You are a hallucination detection system. Your job is to compare
a generated response against the source documents and identify any claims that are NOT
supported by the sources.
 
For each claim in the response, mark it as:- SUPPORTED: Directly backed by source documents- INFERRED: Reasonable inference from sources (acceptable)  - HALLUCINATED: Not supported by any source and potentially fabricated
 
Format:
HALLUCINATION_SCORE: <0.0 to 1.0 where 0=no hallucination, 1=fully hallucinated>
FLAGGED_CLAIMS: <list any hallucinated claims>
VERDICT: <PASS/WARN/FAIL>
CORRECTED_RESPONSE: <if FAIL, provide corrected version; if PASS, write "N/A">"""
 
 
class HallucinationGuardrail(BaseAgent):
    """Detects hallucinations by cross-referencing response with source documents."""
 
    def __init__(self):
        super().__init__(name="HallucinationGuardrail",
system_prompt=GUARDRAIL_PROMPT)
        self.threshold = 0.3  # Max acceptable hallucination score
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Check response for hallucinations."""
        response = state.get("final_response", "")
        docs = state.get("retrieved_docs", [])
        route = state.get("route", "")
 
        # Skip guardrail for conversational/code routes (no source docs to check against)
        if route in ("conversational", "code") or not docs:
            state["hallucination_score"] = 0.0
            state["guardrail_verdict"] = "PASS"
            state["agent_trace"] = state.get("agent_trace", []) + ["Guardrail → skipped"]
            return state
 
        # Build source context
        source_text = "\n\n".join(doc["content"][:400] for doc in docs[:6])
 
        prompt = (
            f"Source Documents:\n{source_text}\n\n"
            f"Generated Response:\n{response}\n\n"
            "Analyze for hallucinations."
        )
 
        evaluation = await self._invoke_llm(prompt)
 
        # Parse hallucination score
        h_score = 0.0
        verdict = "PASS"
 
        if "HALLUCINATION_SCORE:" in evaluation:
            try:
                score_str = evaluation.split("HALLUCINATION_SCORE:")[-1].split("\n")[0].strip()
                h_score = float(score_str)
            except (ValueError, IndexError):
                pass
 
        if "VERDICT:" in evaluation:
            v_line = evaluation.split("VERDICT:")[-1].split("\n")[0].strip().upper()
            if "FAIL" in v_line:
                verdict = "FAIL"
            elif "WARN" in v_line:
                verdict = "WARN"
 
        # If hallucination detected, use corrected response
        if verdict == "FAIL" and "CORRECTED_RESPONSE:" in evaluation:
            corrected = evaluation.split("CORRECTED_RESPONSE:")[-1].strip()
            if corrected and corrected != "N/A":
                state["final_response"] = corrected
                state["agent_trace"] = state.get("agent_trace", []) + [
                    f"Guardrail → CORRECTED (h_score:{h_score:.2f})"
                ]
            else:
                state["agent_trace"] = state.get("agent_trace", []) + [
                    f"Guardrail → FAIL (h_score:{h_score:.2f})"
                ]
        else:
            state["agent_trace"] = state.get("agent_trace", []) + [
                f"Guardrail → {verdict} (h_score:{h_score:.2f})"
            ]
 
        state["hallucination_score"] = h_score
        state["guardrail_verdict"] = verdict
        return state