"""Minimal Retrieval-Augmented Generation (RAG) chunking, TF-IDF retrieval & prompt builder."""

from __future__ import annotations

import math
import re
from collections import Counter


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_text(text: str, chunk_size_words: int = 40, overlap_words: int = 8) -> list[str]:
    """Split text into overlapping word chunks for retrieval indexing."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        segment = words[start : start + chunk_size_words]
        chunks.append(" ".join(segment))
        if start + chunk_size_words >= len(words):
            break
    return chunks


class MiniRAGRetriever:
    """In-memory TF-IDF cosine-similarity retriever + grounded prompt builder."""

    def __init__(self, documents: list[str]) -> None:
        self.chunks: list[str] = []
        for doc in documents:
            self.chunks.extend(chunk_text(doc))

        self._tokenized = [_tokenize(chunk) for chunk in self.chunks]
        self._idf = self._compute_idf(self._tokenized)
        self._vectors = [self._tfidf(tokens) for tokens in self._tokenized]

    @staticmethod
    def _compute_idf(tokenized_docs: list[list[str]]) -> dict[str, float]:
        n_docs = len(tokenized_docs)
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))
        return {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }

    def _tfidf(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = max(1, len(tokens))
        return {
            term: (cnt / total) * self._idf.get(term, 1.0)
            for term, cnt in counts.items()
        }

    @staticmethod
    def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        shared = set(vec_a) & set(vec_b)
        dot = sum(vec_a[t] * vec_b[t] for t in shared)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[str, float]]:
        """Return top-k relevant chunks paired with cosine similarity scores."""
        q_vec = self._tfidf(_tokenize(query))
        scored = [
            (chunk, self._cosine_similarity(q_vec, c_vec))
            for chunk, c_vec in zip(self.chunks, self._vectors)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def build_grounded_prompt(self, query: str, top_k: int = 2) -> str:
        """Assemble a grounded LLM prompt combining retrieved context and user query."""
        hits = self.retrieve(query, top_k=top_k)
        context_block = "\n".join(
            f"[Context {idx} | score={score:.3f}] {chunk}"
            for idx, (chunk, score) in enumerate(hits, start=1)
        )
        return (
            "Answer the question strictly using the retrieved context below.\n\n"
            f"{context_block}\n\n"
            f"Question: {query}\nAnswer:"
        )
