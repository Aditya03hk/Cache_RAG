"""Retriever Agent - hybrid search with re-ranking."""
 
from __future__ import annotations
 
from typing import Any
 
from langchain_core.messages import SystemMessage, HumanMessage
 
from src.agents.base_agent import BaseAgent
 
RETRIEVER_PROMPT = """You are an expert document retriever and re-ranker. Given a
query and a set of retrieved documents, your job is to:
 
1. Assess the relevance of each document to the query (score 0-10)
2. Re-rank them by relevance
3. Filter out irrelevant documents (score < 5)
4. Return a summary of the most relevant information
 
Format your response as:
RELEVANT_DOCS: [comma-separated indices of relevant docs, most relevant first]
SUMMARY: [concise synthesis of relevant information from the documents]"""
 
 
class RetrieverAgent(BaseAgent):
    """Retrieves and re-ranks documents from the vector store."""
 
    def __init__(self, vector_store):
        super().__init__(name="RetrieverAgent", system_prompt=RETRIEVER_PROMPT)
        self.vector_store = vector_store
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Retrieve relevant documents."""
        query = state["query"]
 
        # Get documents from vector store
        raw_docs = await self.vector_store.search(query)
 
        if not raw_docs:
            state["retrieved_docs"] = []
            state["retrieval_summary"] = "No relevant documents found in the knowledge base."
            state["agent_trace"] = state.get("agent_trace", []) + ["Retriever → 0 docs"]
            return state
 
        # Format docs for re-ranking
        docs_text = "\n\n".join(
            f"[Doc {i}] (score: {doc.get('score', 0):.2f}):\n{doc['content'][:500]}"
            for i, doc in enumerate(raw_docs)
        )
 
        rerank_prompt = f"Query: {query}\n\nDocuments:\n{docs_text}"
        response = await self._invoke_llm(rerank_prompt)
 
        # Parse re-ranked indices
        relevant_docs = raw_docs  # fallback
        summary = response
 
        if "RELEVANT_DOCS:" in response:
            parts = response.split("RELEVANT_DOCS:")
            if len(parts) > 1:
                idx_line = parts[1].split("\n")[0]
                try:
                    indices = [int(x.strip().strip("[]")) for x in idx_line.split(",") if x.strip().strip("[]").isdigit()]
                    relevant_docs = [raw_docs[i] for i in indices if i < len(raw_docs)]
                except (ValueError, IndexError):
                    pass
 
        if "SUMMARY:" in response:
            summary = response.split("SUMMARY:")[-1].strip()
 
        state["retrieved_docs"] = relevant_docs
        state["retrieval_summary"] = summary
        state["agent_trace"] = state.get("agent_trace", []) + [f"Retriever → {len(relevant_docs)} docs"]
        return state