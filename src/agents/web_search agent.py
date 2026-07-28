"""Web Search Agent - performs live web search using DuckDuckGo/Tavily."""
 
from __future__ import annotations
 
from typing import Any
 
from src.agents.base_agent import BaseAgent
 
WEBSEARCH_PROMPT = """You are a web search specialist. You have been given web
search results for a user's query.
Your job is to:
1. Extract the most relevant and factual information from the search results
2. Synthesize findings from multiple sources
3. Clearly cite the sources (URLs) for each piece of information
4. Flag if the search results are insufficient to answer the query
 
Format:
FINDINGS: <synthesized information>
SOURCES: <list of URLs>
SUFFICIENT: <true/false>"""
 
 
class WebSearchAgent(BaseAgent):
    """Agent that performs live web search for real-time information."""
 
    def __init__(self):
        super().__init__(name="WebSearchAgent", system_prompt=WEBSEARCH_PROMPT)
 
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Search the web and return findings."""
        query = state["query"]
 
        # Perform web search
        search_results = await self._search(query)
 
        if not search_results:
            state["web_results"] = []
            state["retrieval_summary"] = "No web results found."
            state["agent_trace"] = state.get("agent_trace", []) + ["WebSearch → 0 results"]
            return state
 
        # Format results for LLM analysis
        results_text = "\n\n".join(
            f"[{i+1}] {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}"
            for i, r in enumerate(search_results[:8])
        )
 
        prompt = f"User Query: {query}\n\nSearch Results:\n{results_text}"
        analysis = await self._invoke_llm(prompt)
 
        # Extract sources
        sources = [r["url"] for r in search_results[:5]]
 
        state["retrieved_docs"] = [
            {"content": r["snippet"], "metadata": {"source": r["url"], "title": r["title"]}}
            for r in search_results[:5]
        ]
        state["retrieval_summary"] = analysis
        state["citations"] = sources
        state["agent_trace"] = state.get("agent_trace", []) + [f"WebSearch → {len(search_results)} results"]
        return state
 
    async def _search(self, query: str, max_results: int = 8) -> list[dict[str, str]]:
        """Perform web search using DuckDuckGo."""
        try:
            from duckduckgo_search import DDGS
 
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", r.get("link", "")),
                        "snippet": r.get("body", r.get("snippet", "")),
                    })
            return results
        except Exception as e:
            # Fallback: try tavily
            try:
                return await self._tavily_search(query, max_results)
            except Exception:
                return []
 
    async def _tavily_search(self, query: str, max_results: int) -> list[dict[str, str]]:
        """Fallback search using Tavily API."""
        import os
        from tavily import TavilyClient
 
        api_key = os.getenv("TAVILY_API_KEY", "")
        if not api_key:
            return []
 
        client = TavilyClient(api_key=api_key)
        response = client.search(query, max_results=max_results)
 
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
            for r in response.get("results", [])
        ]