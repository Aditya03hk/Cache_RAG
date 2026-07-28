"""Advanced Streamlit Chatbot UI for the Multi-Agent RAG System."""
 
import asyncio
import json
import time
import uuid
from datetime import datetime
 
import streamlit as st
 
from src.graph import MultiAgentGraph
from src.memory import ConversationMemory
from src.retrieval import VectorStore
from src.retrieval.document_loader import DocumentLoader
 
 
# --- Page Config --
st.set_page_config(
    page_title="Multi-Agent RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
# --- Custom CSS --
st.markdown("""
<style>
    .stApp { max-width: 1400px; 0 auto; }
    .agent-trace {
        font-size: 0.72rem; color: #555; padding: 6px 10px;
        background: linear-gradient(135deg, #f0f2f6, #e8eaf6);
        border-radius: 6px; 6px; border-left: 3px solid #5c6bc0;
    }
    .cache-badge {
        display: inline-block; padding: 2px 10px; border-radius: 12px;
        font-size: 0.7rem; font-weight: bold; 8px;
    }
    .cache-hit { background: #c8e6c9; color: #1b5e20; }
    .cache-miss { background: #fff9c4; color: #f57f17; }
    .guardrail-pass { background: #c8e6c9; color: #1b5e20; }
    .guardrail-warn { background: #fff9c4; color: #f57f17; }
    .guardrail-fail { background: #ffcdd2; color: #b71c1c; }
    .metric-box {
        padding: 10px; border-radius: 8px; background: #fafafa;
        border: 1px solid #e0e0e0; text-align: center; 4px 0;
    }
    .source-chip {
        display: inline-block; padding: 2px 8px; 2px;
        border-radius: 12px; background: #e3f2fd; color: #1565c0;
        font-size: 0.7rem;
    }
</style>
""", unsafe_allow_html=True)


# --- Helper --
def run_async(coro):
    """Run async function in sync context."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# --- Session State --
def init_session():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "graph" not in st.session_state:
        graph = MultiAgentGraph()
        graph.initialize()
        st.session_state.graph = graph
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory(session_id=st.session_state.session_id)
    if "query_log" not in st.session_state:
        st.session_state.query_log = []
 
 
init_session()
 
 
# --- Sidebar --
with st.sidebar:
    st.title("🧠 Multi-Agent RAG")
    st.caption("LangGraph • GPTCache • LangChain")
 
    # Tabs in sidebar
    tab_docs, tab_analytics, tab_settings = st.tabs(["📄 Docs", "📊 Stats", "⚙ Settings"])
 
    with tab_docs:
        st.subheader("Knowledge Base")
        st.caption(f"📚 {st.session_state.graph.vector_store.get_document_count()} chunks indexed")
        # Upload or URL ingestion inputs
        uploaded_files = st.file_uploader("Upload files to index", accept_multiple_files=True)
        url_input = st.text_input("Or paste a URL to ingest", "")

        if st.button("📥 Ingest", type="primary"):
            with st.spinner("Processing..."):
                loader = DocumentLoader()
                all_docs = []
                # process uploaded files
                if uploaded_files:
                    for file in uploaded_files:
                        content = file.read().decode("utf-8", errors="ignore")
                        docs = loader.load_text(content, source=getattr(file, 'name', 'uploaded'))
                        all_docs.extend(docs)
                # process url input
                if url_input:
                    docs = loader.load_url(url_input)
                    if docs:
                        all_docs.extend(docs)

                if all_docs:
                    count = run_async(st.session_state.graph.vector_store.add_documents(all_docs))
                    st.success(f"✅ {count} chunks ingested")
                else:
                    st.error("No documents found to ingest")
 
    with tab_analytics:
        st.subheader("Session Analytics")
        metrics = st.session_state.graph.get_session_metrics()
        cache_stats = st.session_state.graph.get_cache_stats()
 
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Queries", metrics["total_queries"])
            st.metric("Cache Hit Rate", cache_stats["hit_rate"])
            st.metric("Avg Confidence", metrics["avg_confidence"])
        with col2:
            st.metric("Cache Hits", cache_stats["hits"])
            st.metric("Avg Latency", metrics["avg_latency_ms"])
            st.metric("Est. Cost", metrics["total_cost_usd"])
 
        # Cache performance details
        st.divider()
        st.caption("⚡ GPTCache Performance")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Time Saved", cache_stats.get("estimated_time_saved_s", "0s"))
            st.metric("Fastest Hit", cache_stats.get("fastest_hit_ms", "N/A"))
        with c2:
            st.metric("Avg Lookup", cache_stats.get("avg_lookup_ms", "N/A"))
            st.metric("Backend", cache_stats.get("backend", "N/A"))
 
        # Cache event log
        event_log = st.session_state.graph.cache.get_event_log(10)
        if event_log:
            st.caption("📋 Recent Cache Events")
            for evt in event_log:
                status_icon = {"HIT": "✅", "MISS": "❌", "EXPIRED": "⏰", "ERROR": "⚠"}.get(evt["status"], "❓")
                st.markdown(
                    f"`{evt['time']}` {status_icon} **{evt['status']}** — {evt['query']} ({evt['lookup_ms']}ms{', saved ~' + evt['saved_ms'] + 'ms' if evt['saved_ms'] != '-' else ''})",
                    unsafe_allow_html=True,
                )
 
        # Route distribution
        if metrics["total_queries"] > 0:
            st.divider()
            st.caption("Query Routes:")
            for route, count in metrics["queries_by_route"].items():
                if count > 0:
                    st.progress(count / max(metrics["total_queries"], 1), text=f"{route}: {count}")
 
    with tab_settings:
        st.subheader("Controls")
        if st.button("🗑 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.memory.clear()
            st.rerun()
 
        if st.button("🧹 Clear Cache", use_container_width=True):
            st.session_state.graph.cache.clear()
            st.toast("Cache cleared!")
 
        if st.button("🗂 Clear Knowledge Base", use_container_width=True):
            st.session_state.graph.vector_store.clear()
            st.toast("Knowledge base cleared!")
 
        st.divider()
        if st.button("💾 Export Chat", use_container_width=True):
            export_data = {
                "session_id": st.session_state.session_id,
                "exported_at": datetime.now().isoformat(),
                "messages": [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ],
                "metrics": metrics,
            }
            st.download_button(
                "📥 Download JSON",
                data=json.dumps(export_data, indent=2),
                file_name=f"chat_export_{st.session_state.session_id}.json",
                mime="application/json",
            )
 
 
# --- Main Chat Area --
st.title("🤖 Advanced Multi-Agent RAG Chatbot")
st.caption(
    "Powered by **LangGraph** • **GPTCache** • **LangChain** | "
    "Features: Web Search • Query Decomposition • Hallucination Detection • Self-Reflection"
)
 
# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("metadata"):
            meta = msg["metadata"]
            cols = st.columns([3, 1, 1, 1])
 
            with cols[0]:
                if meta.get("agent_trace"):
                    trace = " → ".join(meta["agent_trace"])
                    st.markdown(f'<div class="agent-trace">🔗 {trace}</div>', unsafe_allow_html=True)
 
            with cols[1]:
                if meta.get("from_cache"):
                    st.markdown(f'<span class="cache-badge cache-hit">⚡ CACHED ({meta.get("latency_ms", 0):.0f}ms)</span>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="cache-badge cache-miss">🔄 {meta.get("latency_ms", 0):.0f}ms</span>', unsafe_allow_html=True)
 
            with cols[2]:
                conf = meta.get("confidence", 0)
                if conf:
                    color = "#1b5e20" if conf > 0.7 else "#f57f17"
                    st.markdown(f'<span style="font-size:0.7rem;color:{color}">🎯 {conf:.0%}</span>', unsafe_allow_html=True)
 
            with cols[3]:
                verdict = meta.get("guardrail_verdict", "")
                if verdict == "PASS":
                    st.markdown('<span class="cache-badge guardrail-pass">✓</span>',
unsafe_allow_html=True)
                elif verdict == "WARN":
                    st.markdown('<span class="cache-badge guardrail-warn">⚠</span>',
unsafe_allow_html=True)
 
            # Sources
            if meta.get("sources"):
                with st.expander("📎 Sources", expanded=False):
                    for src in meta["sources"][:5]:
                        st.markdown(f'<span class="source-chip">{src[:60]}</span>', unsafe_allow_html=True)
 
 
# --- Chat Input --
if prompt := st.chat_input("Ask anything — I can search docs, the web, write code, or just chat..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
 
    with st.chat_message("assistant"):
        status = st.status("🧠 Processing with multi-agent pipeline...", expanded=True)
 
        start_time = time.time()
 
        with status:
            st.write("🔄 Decomposing query...")
            result = run_async(st.session_state.graph.run(prompt, st.session_state.memory))
            elapsed = time.time() - start_time

            # Show agent trace in status
            if result.get("agent_trace"):
                for step in result["agent_trace"]:
                    st.write(f"✅ {step}")
            st.write(f"⏱ Completed in {elapsed:.1f}s")
 
        status.update(label=f"✅ Done in {elapsed:.1f}s", state="complete", expanded=False)
 
        # Display response
        st.markdown(result["response"])
 
        # Metadata row
        metadata = {
            "agent_trace": result.get("agent_trace", []),
            "from_cache": result.get("from_cache", False),
            "confidence": result.get("confidence", 0),
            "guardrail_verdict": result.get("guardrail_verdict", "N/A"),
            "sources": result.get("sources", []),
            "latency_ms": elapsed * 1000,
            "route": result.get("route", ""),
            "quality_score": result.get("quality_score", 0),
            "hallucination_score": result.get("hallucination_score", 0),
        }
 
        # Prominent cache/timing indicator
        cols = st.columns([3, 1, 1, 1])
        with cols[0]:
            if metadata["agent_trace"]:
                trace = " → ".join(metadata["agent_trace"])
                st.markdown(f'<div class="agent-trace">🔗 {trace}</div>', unsafe_allow_html=True)
        with cols[1]:
            if metadata["from_cache"]:
                st.markdown(
                    f'<span class="cache-badge cache-hit">⚡ CACHE HIT</span><br>'
                    f'<span style="font-size:0.65rem;color:#388e3c">Retrieved in {elapsed*1000:.0f}ms<br>~3000ms saved</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<span class="cache-badge cache-miss">🔄 GENERATED</span><br>'
                    f'<span style="font-size:0.65rem;color:#f57f17">{elapsed*1000:.0f}ms (now cached)</span>',
                    unsafe_allow_html=True,
                )
        with cols[2]:
            conf = metadata["confidence"]
            color = "#1b5e20" if conf > 0.7 else "#f57f17" if conf > 0.4 else "#b71c1c"
            st.markdown(f'<span style="font-size:0.75rem;color:{color}">🎯 {conf:.0%}</span>', unsafe_allow_html=True)
        with cols[3]:
            v = metadata["guardrail_verdict"]
            if v == "PASS":
                st.markdown('<span class="cache-badge guardrail-pass">✓ Verified</span>',
unsafe_allow_html=True)
            elif v == "WARN":
                st.markdown('<span class="cache-badge guardrail-warn">⚠ Warning</span>',
unsafe_allow_html=True)
 
        if metadata.get("sources"):
            with st.expander("📎 Sources", expanded=False):
                for src in metadata["sources"][:5]:
                    st.markdown(f'<span class="source-chip">{src[:80]}</span>', unsafe_allow_html=True)
 
    # Save to session
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "metadata": metadata,
    })
 
    # Log query
    st.session_state.query_log.append({
        "query": prompt,
        "route": result.get("route"),
        "latency": elapsed,
        "cached": result.get("from_cache"),
        "time": datetime.now().isoformat(),
    })