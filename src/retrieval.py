"""Retrieval strategies behind a common interface, so the naive-vs-hybrid
experiment is a config switch, not a rewrite. This is the core of the W3 experiment.
"""
from __future__ import annotations
from typing import Protocol
from .store import Chunk, connect, vector_search, keyword_search, embed_texts
from .config import settings


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[Chunk]: ...


class NaiveRetriever:
    """Pure vector similarity (top-k)."""
    def retrieve(self, query: str, k: int = None) -> list[Chunk]:
        k = k or settings.top_k
        with connect() as conn:
            qvec = embed_texts([query], input_type="query")[0]
            return vector_search(conn, qvec, k)


class HybridRetriever:
    """BM25 (keyword) + vector, fused. TODO(W3): implement reciprocal-rank fusion
    (RRF) over keyword_search + vector_search results, then return top-k."""
    def retrieve(self, query: str, k: int = None) -> list[Chunk]:
        raise NotImplementedError


def get_retriever(name: str) -> Retriever:
    return {"naive": NaiveRetriever(), "hybrid": HybridRetriever()}[name]
