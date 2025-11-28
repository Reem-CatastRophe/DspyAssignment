from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocChunk:
    doc_id: str
    chunk_id: int
    text: str

    @property
    def citation_id(self) -> str:
        """Simple human-readable citation id like 'marketing_calendar.md#0'."""
        return f"{self.doc_id}#{self.chunk_id}"


class TfidfRetriever:
    """Minimal TF-IDF retriever over markdown docs in docs/ directory.

    This is intentionally simple and transparent enough for a homework-style project.
    """

    def __init__(self, docs_path: str | os.PathLike = "docs", chunk_size: int = 400):
        self.docs_path = Path(docs_path)
        self.chunk_size = chunk_size
        self.chunks: List[DocChunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None

        self._load_and_index()

    def _iter_markdown_files(self) -> List[Path]:
        return sorted(self.docs_path.glob("*.md"))

    def _chunk_text(self, text: str, doc_id: str) -> List[DocChunk]:
        words = text.split()
        chunks: List[DocChunk] = []
        for i in range(0, len(words), self.chunk_size):
            piece = " ".join(words[i : i + self.chunk_size])
            chunk_id = len(chunks)
            chunks.append(DocChunk(doc_id=doc_id, chunk_id=chunk_id, text=piece))
        if not chunks:
            chunks.append(DocChunk(doc_id=doc_id, chunk_id=0, text=text))
        return chunks

    def _load_and_index(self) -> None:
        all_texts: List[str] = []
        for path in self._iter_markdown_files():
            doc_id = path.name
            text = path.read_text(encoding="utf-8")
            doc_chunks = self._chunk_text(text, doc_id=doc_id)
            self.chunks.extend(doc_chunks)
            all_texts.extend([c.text for c in doc_chunks])

        if all_texts:
            self.vectorizer = TfidfVectorizer(stop_words="english")
            self.tfidf_matrix = self.vectorizer.fit_transform(all_texts)

    def retrieve(self, query: str, k: int = 4) -> List[Tuple[DocChunk, float]]:
        if not self.vectorizer or self.tfidf_matrix is None or not self.chunks:
            return []

        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        ranked_indices = sims.argsort()[::-1][:k]

        results: List[Tuple[DocChunk, float]] = []
        for idx in ranked_indices:
            chunk = self.chunks[int(idx)]
            score = float(sims[int(idx)])
            results.append((chunk, score))
        return results



