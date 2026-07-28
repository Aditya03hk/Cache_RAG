"""Multi-format document loader and chunker."""
 
from __future__ import annotations
 
from pathlib import Path
from typing import Any
 
import structlog
 
from src.config import get_settings
 
logger = structlog.get_logger(__name__)
 
 
class DocumentLoader:
    """Loads documents from multiple formats and chunks them."""
 
    def __init__(self):
        self.settings = get_settings()
 
    def load_file(self, file_path: str) -> list[dict[str, Any]]:
        """Load a file based on its extension."""
        path = Path(file_path)
        ext = path.suffix.lower()
 
        if ext == ".pdf":
            return self._load_pdf(path)
        elif ext == ".csv":
            return self._load_csv(path)
        elif ext in (".txt", ".md", ".rst"):
            return self._load_text(path)
        else:
            return self._load_text(path)
 
    def load_text(self, text: str, source: str = "direct_input") -> list[dict[str, Any]]:
        """Load raw text and chunk it."""
        chunks = self._split_text(text)
        return [
            {"content": chunk, "metadata": {"source": source, "chunk_index": i}}
            for i, chunk in enumerate(chunks)
        ]
 
    def load_url(self, url: str) -> list[dict[str, Any]]:
        """Load content from a URL."""
        try:
            import requests
            from bs4 import BeautifulSoup
 
            response = requests.get(url, timeout=30)
            soup = BeautifulSoup(response.text, "html.parser")
 
            # Remove scripts and styles
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
 
            text = soup.get_text(separator="\n", strip=True)
            chunks = self._split_text(text)
 
            return [
                {"content": chunk, "metadata": {"source": url, "chunk_index": i}}
                for i, chunk in enumerate(chunks)
            ]
        except Exception as e:
            logger.error("url_load_error", url=url, error=str(e))
            return []
 
    def _load_pdf(self, path: Path) -> list[dict[str, Any]]:
        """Load PDF file."""
        try:
            from pypdf import PdfReader
 
            reader = PdfReader(str(path))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
            chunks = self._split_text(text)
 
            return [
                {"content": chunk, "metadata": {"source": str(path), "chunk_index": i, "type": "pdf"}}
                for i, chunk in enumerate(chunks)
            ]
        except ImportError:
            logger.error("pypdf_not_installed")
            return self._load_text(path)
 
    def _load_csv(self, path: Path) -> list[dict[str, Any]]:
        """Load CSV file as text chunks."""
        try:
            import pandas as pd
 
            df = pd.read_csv(path)
            # Convert each row to a text representation
            documents = []
            for i, row in df.iterrows():
                content = " | ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
                documents.append({
                    "content": content,
                    "metadata": {"source": str(path), "row_index": i, "type": "csv"},
                })
            return documents
        except ImportError:
            logger.error("pandas_not_installed")
            return self._load_text(path)
 
    def _load_text(self, path: Path) -> list[dict[str, Any]]:
        """Load plain text file."""
        content = path.read_text(encoding="utf-8")
        chunks = self._split_text(content)
        return [
            {"content": chunk, "metadata": {"source": str(path), "chunk_index": i, "type": "text"}}
            for i, chunk in enumerate(chunks)
        ]
 
    def _split_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks."""
        chunk_size = self.settings.chunking.chunk_size
        overlap = self.settings.chunking.chunk_overlap
        separator = self.settings.chunking.separator
 
        sections = text.split(separator)
        chunks = []
        current = ""
 
        for section in sections:
            if len(current) + len(section) <= chunk_size:
                current += section + separator
            else:
                if current:
                    chunks.append(current.strip())
                if len(section) > chunk_size:
                    for k in range(0, len(section), chunk_size - overlap):
                        sub = section[k:k + chunk_size].strip()
                        if sub:
                            chunks.append(sub)
                    current = ""
                else:
                    current = section + separator
 
        if current.strip():
            chunks.append(current.strip())
 
        return chunks if chunks else [text.strip()] if text.strip() else []