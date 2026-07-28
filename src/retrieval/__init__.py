"""FAISS vector store with LangChain integration."""
 
from __future__ import annotations
 
import json
from pathlib import Path
from typing import Any
 
import numpy as np
import structlog
from langchain_openai import OpenAIEmbeddings
 
from src.config import get_settings
 
logger = structlog.get_logger(__name__)
 
 
class VectorStore:
    """FAISS-based vector store with async search and hybrid retrieval."""
 
    def __init__(self):
        self.settings = get_settings()
        self.index = None
        self.documents: list[dict[str, Any]] = []
        self._index_path = Path(self.settings.vector_store.index_path)
        self._index_path.mkdir(parents=True, exist_ok=True)
        self.embeddings = OpenAIEmbeddings(
            model=self.settings.embedding.model,
            api_key=self.settings.openai_api_key,
        )
 
    def initialize(self) -> None:
        """Load or create the FAISS index."""
        import faiss
 
        index_file = self._index_path / "index.faiss"
        if index_file.exists():
            self.index = faiss.read_index(str(index_file))
            self._load_documents()
            logger.info("vector_store_loaded", num_docs=len(self.documents))
        else:
            self.index = faiss.IndexFlatIP(self.settings.embedding.dimension)
            logger.info("vector_store_created")
 
    async def add_documents(self, documents: list[dict[str, Any]]) -> int:
        """Add documents (with content field) to the vector store."""
        import faiss
 
        if not self.index:
            self.initialize()
 
        texts = [doc["content"] for doc in documents]
        embeddings = await self.embeddings.aembed_documents(texts)
 
        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.documents.extend(documents)
        self._save()
 
        logger.info("documents_indexed", count=len(documents), total=len(self.documents))
        return len(documents)
 
    async def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Search for similar documents."""
        import faiss
 
        if not self.index or self.index.ntotal == 0:
            return []
 
        k = top_k or self.settings.vector_store.top_k
        query_embedding = await self.embeddings.aembed_query(query)
        query_vector = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)
 
        scores, indices = self.index.search(query_vector, min(k, self.index.ntotal))
 
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if score >= self.settings.vector_store.score_threshold:
                doc = self.documents[idx].copy()
                doc["score"] = float(score)
                results.append(doc)
 
        logger.info("vector_search", query=query[:50], results=len(results))
        return results
 
    def get_document_count(self) -> int:
        """Return number of indexed documents."""
        return len(self.documents)
 
    def _save(self) -> None:
        import faiss
        faiss.write_index(self.index, str(self._index_path / "index.faiss"))
        with open(self._index_path / "documents.json", "w") as f:
            json.dump(self.documents, f)
 
    def _load_documents(self) -> None:
        docs_file = self._index_path / "documents.json"
        if docs_file.exists():
            with open(docs_file, "r") as f:
                self.documents = json.load(f)
 
    def clear(self) -> None:
        """Clear the vector store."""
        import faiss
        self.index = faiss.IndexFlatIP(self.settings.embedding.dimension)
        self.documents = []
        self._save()
        logger.info("vector_store_cleared")