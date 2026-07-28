"""LangGraph-based multi-agent orchestration graph with advanced features."""
 
from __future__ import annotations
 
import time
from typing import Any, TypedDict
 
import structlog
from langgraph.graph import StateGraph, END
 
from src.agents.router_agent import RouterAgent
from src.agents.retriever_agent import RetrieverAgent
from src.agents.reasoner_agent import ReasonerAgent
from src.agents.coder_agent import CoderAgent
from src.agents.responder_agent import ResponderAgent
from src.agents.critic_agent import CriticAgent
from src.agents.web_search_agent import WebSearchAgent
from src.agents.query_decomposer import QueryDecomposerAgent
from src.agents.hallucination_guardrail import HallucinationGuardrail
from src.cache import SemanticCache
from src.memory import ConversationMemory
from src.retrieval import VectorStore
from src.utils.token_tracker import SessionMetrics, estimate_tokens, estimate_cost
from src.config import get_settings
 
logger = structlog.get_logger(__name__)
 
 
class AgentState(TypedDict, total=False):
    """State flowing through the agent graph."""
    query: str
    route: str
    sub_queries: list[str]
    is_decomposed: bool
    chat_history: list[dict[str, str]]
    memory_context: str
    retrieved_docs: list[dict[str, Any]]
    retrieval_summary: str
    web_results: list[dict[str, Any]]
    reasoning: str
    conclusion: str
    confidence: float
    citations: list[str]
    final_response: str
    approved: bool
    revision_count: int
    critic_feedback: str
    quality_score: float
    hallucination_score: float
    guardrail_verdict: str
    agent_trace: list[str]
    from_cache: bool
 
 
class MultiAgentGraph:
    """
    Advanced LangGraph multi-agent RAG pipeline.
 
    Enhanced Flow:
    QueryDecomposer → Router → [Retriever/WebSearch → Reasoner] or [Coder] or [Direct]
    → Responder → Critic → HallucinationGuardrail → (approve or revise loop)
    """
 
    def __init__(self):
        self.settings = get_settings()
 
        # Core components
        self.cache = SemanticCache()
        self.vector_store = VectorStore()
        self.metrics = SessionMetrics()
 
        # Agents
        self.decomposer = QueryDecomposerAgent()
        self.router = RouterAgent()
        self.retriever = RetrieverAgent(self.vector_store)
        self.web_searcher = WebSearchAgent()
        self.reasoner = ReasonerAgent()
        self.coder = CoderAgent()
        self.responder = ResponderAgent()
        self.critic = CriticAgent()
        self.guardrail = HallucinationGuardrail()
 
        # Build graph
        self.graph = self._build_graph()
 
    def initialize(self) -> None:
        """Initialize all components."""
        self.cache.initialize()
        self.vector_store.initialize()
        logger.info("multi_agent_graph_initialized")
 
    def _build_graph(self) -> Any:
        """Build the enhanced LangGraph state machine."""
        workflow = StateGraph(AgentState)
 
        # Nodes
        workflow.add_node("decomposer", self._decomposer_node)
        workflow.add_node("router", self._route_node)
        workflow.add_node("retriever", self._retriever_node)
        workflow.add_node("web_search", self._web_search_node)
        workflow.add_node("reasoner", self._reasoner_node)
        workflow.add_node("coder", self._coder_node)
        workflow.add_node("responder", self._responder_node)
        workflow.add_node("critic", self._critic_node)
        workflow.add_node("guardrail", self._guardrail_node)
 
        # Entry: decompose first, then route
        workflow.set_entry_point("decomposer")
        workflow.add_edge("decomposer", "router")
 
        # Conditional routing with new web_search path
        workflow.add_conditional_edges(
            "router",
            self._route_decision,
            {
                "retrieval": "retriever",
                "web_search": "web_search",
                "code": "coder",
                "conversational": "responder",
            },
        )
 
        # Retrieval paths → Reasoner
        workflow.add_edge("retriever", "reasoner")
        workflow.add_edge("web_search", "reasoner")
        workflow.add_edge("reasoner", "responder")
 
        # Code → Responder
        workflow.add_edge("coder", "responder")
 
        # Responder → Critic → Guardrail
        workflow.add_edge("responder", "critic")
        workflow.add_edge("critic", "guardrail")
 
        # Guardrail decides: approve or loop back
        workflow.add_conditional_edges(
            "guardrail",
            self._final_decision,
            {
                "approve": END,
                "revise": "responder",
            },
        )
 
        return workflow.compile()
 
    # --- Node wrappers --
    async def _decomposer_node(self, state: AgentState) -> AgentState:
        return await self.decomposer.execute(state)
 
    async def _route_node(self, state: AgentState) -> AgentState:
        return await self.router.execute(state)
 
    async def _retriever_node(self, state: AgentState) -> AgentState:
        return await self.retriever.execute(state)
 
    async def _web_search_node(self, state: AgentState) -> AgentState:
        return await self.web_searcher.execute(state)
 
    async def _reasoner_node(self, state: AgentState) -> AgentState:
        return await self.reasoner.execute(state)
 
    async def _coder_node(self, state: AgentState) -> AgentState:
        return await self.coder.execute(state)
 
    async def _responder_node(self, state: AgentState) -> AgentState:
        return await self.responder.execute(state)
 
    async def _critic_node(self, state: AgentState) -> AgentState:
        return await self.critic.execute(state)
 
    async def _guardrail_node(self, state: AgentState) -> AgentState:
        return await self.guardrail.execute(state)
 
    # --- Routing logic --
    def _route_decision(self, state: AgentState) -> str:
        route = state.get("route", "retrieval")
        # Adaptive: if no docs in vector store, auto-switch to web search
        if route == "retrieval" and self.vector_store.get_document_count() == 0:
            return "web_search"
        return route
 
    def _final_decision(self, state: AgentState) -> str:
        """Combined critic + guardrail decision."""
        approved = state.get("approved", True)
        verdict = state.get("guardrail_verdict", "PASS")
        revision_count = state.get("revision_count", 0)
 
        if revision_count >= 2:
            return "approve"  # Max retries reached
        if not approved or verdict == "FAIL":
            return "revise"
        return "approve"
 
    # --- Public API --
    async def run(self, query: str, memory: ConversationMemory) -> dict[str, Any]:
        """
        Run the full multi-agent pipeline.
 
        1. Check semantic cache
        2. Run LangGraph agent flow (decompose → route → process → validate)
        3. Store in cache
        4. Update memory & metrics
        """
        start_time = time.time()
 
        # Step 1: Check cache
        cached = await self.cache.get(query)
        if cached:
            elapsed = (time.time() - start_time) * 1000
            memory.add_message("assistant", cached)
            result = {
                "response": cached,
                "from_cache": True,
                "agent_trace": ["⚡ Cache Hit"],
                "confidence": 1.0,
                "sources": [],
                "route": "cached",
                "hallucination_score": 0.0,
                "quality_score": 10.0,
                "latency_ms": elapsed,
            }
            self.metrics.add_query(result, elapsed)
            return result
 
        # Step 2: Run the graph
        initial_state: AgentState = {
            "query": query,
            "chat_history": memory.get_chat_history(),
            "memory_context": memory.get_context_string(),
            "retrieved_docs": [],
            "agent_trace": [],
            "revision_count": 0,
            "approved": False,
            "from_cache": False,
            "sub_queries": [query],
            "is_decomposed": False,
        }
 
        final_state = await self.graph.ainvoke(initial_state)
 
        response = final_state.get("final_response", "I couldn't generate a response. Please try again.")
        elapsed = (time.time() - start_time) * 1000
 
        # Step 3: Cache the response
        await self.cache.put(query, response)
 
        # Step 4: Update memory
        memory.add_message("user", query)
        memory.add_message("assistant", response)
 
        result = {
            "response": response,
            "from_cache": False,
            "agent_trace": final_state.get("agent_trace", []),
            "confidence": final_state.get("confidence", 0.5),
            "quality_score": final_state.get("quality_score", 0),
            "hallucination_score": final_state.get("hallucination_score", 0),
            "guardrail_verdict": final_state.get("guardrail_verdict", "N/A"),
            "sources": final_state.get("citations", []),
            "route": final_state.get("route", "unknown"),
            "sub_queries": final_state.get("sub_queries", []),
            "latency_ms": elapsed,
        }
 
        # Step 5: Track metrics
        self.metrics.add_query(result, elapsed)
 
        logger.info(
            "pipeline_complete",
            route=result["route"],
            confidence=result["confidence"],
            latency_ms=f"{elapsed:.0f}",
            guardrail=result["guardrail_verdict"],
        )
        return result
 
    def get_cache_stats(self) -> dict[str, Any]:
        return self.cache.get_stats()
 
    def get_session_metrics(self) -> dict[str, Any]:
        return self.metrics.to_dict()