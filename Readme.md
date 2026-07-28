# Advanced Multi-Agent RAG Chatbot with GPTCache
 
A production-grade multi-agent RAG chatbot powered by **LangChain**, **LangGraph**,
**GPTCache**, and **Streamlit**.
 
## Architecture
 
```
┌─────────────────────────────────────────────────────────
────┐
│               Streamlit Chat UI (Real-time)                   │
│    [Cache Status Badge] [Timing] [Confidence] [Guardrail]    │
├─────────────────────────────────────────────────────────
────┤
│                  LangGraph State Machine                      │
│                                                              │
│  ┌───────────┐   ┌──────────────┐                           │
│  │  Query    │──▶│    Router    │                            │
│  │Decomposer│   │    Agent     │                            │
│  └───────────┘   └──────┬───────┘                           │
│                          │                                    │
│        ┌─────────────────┼──────────────────┐                │
│        ▼                 ▼                  ▼                │
│  ┌──────────┐     ┌──────────┐      ┌───────────┐          │
│  │Retriever │     │WebSearch │      │   Coder   │          │
│  │  Agent   │     │  Agent   │      │   Agent   │          │
│  └────┬─────┘     └────┬─────┘      └─────┬─────┘          │
│       └────────┬────────┘                  │                │
│                ▼                           │                │
│         ┌──────────┐                      │                │
│         │ Reasoner │                      │                │
│         │  Agent   │                      │                │
│         └────┬─────┘                      │                │
│              └──────────────┬─────────────┘                │
│                             ▼                               │
│                      ┌──────────┐                           │
│
│
│
│                      
│                      
│                      
│                           
│                      
│                      
│                      
│                      
│                                               
│                            
│                            
│                       
│Responder │                           
│  Agent   │                           
└────┬─────┘                           
▼                                 
│
┌──────────┐      ┌──────────────┐    │
# Advanced Multi-Agent RAG Chatbot

A multi-agent Retrieval-Augmented Generation (RAG) chatbot built with LangGraph, LangChain, GPTCache, and Streamlit.

This repository provides a modular framework with:
- A Streamlit chat UI with cache/latency/confidence indicators
- Multi-agent orchestration (decomposer, router, retriever, web search, reasoner, coder, responder)
- GPTCache-backed semantic cache (FAISS + SQLite)
- Multi-format document ingestion (PDF, TXT, CSV, Markdown, web URLs)
- Token and cost tracking utilities

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure environment:

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY and other settings
```

3. Run the app locally:

```bash
streamlit run app.py
```

## Project Structure

```
Cache_advanced-RAG/
├── app.py
├── Readme.md
├── requirements.txt
├── config/
│   └── setting.yaml
├── src/
│   ├── config.py
│   ├── graph/
│   ├── cache/
│   ├── memory/
│   ├── agents/
│   ├── retrieval/
│   │   └── document_loader.py
│   └── utils/
│       └── token_tracker.py
└── tests/
```

## Key Features

- Multi-agent orchestration via LangGraph
- Semantic caching with GPTCache and FAISS
- Web search integration (DuckDuckGo/Tavily)
- Hallucination guardrails and critic-based quality checks
- Session memory with summarization and cost tracking

## Technologies

- Streamlit — UI
- LangGraph — agent orchestration
- LangChain — LLM utilities and embeddings
- GPTCache — semantic caching
- FAISS — vector index
- OpenAI (GPT) — LLM backend
- tiktoken — token counting

## Notes

- This repo requires several third-party libraries listed in `requirements.txt`.
- Many modules import optional dependencies (FAISS, pypdf, pandas, etc.) that are used only when available.

If you want, I can now run a full syntax scan across the repository and fix any remaining syntax-only issues. 