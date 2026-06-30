"""Storage + embedding boundary.

Embeddings note: Anthropic does not serve an embeddings endpoint. Pick ONE provider
in embed_texts() and keep EMBED_DIM in .env / schema.sql in sync with it. Common
choices: Voyage AI (voyage-3, 1024-d — Anthropic's recommended partner), OpenAI
text-embedding-3-small (1536-d), or a local sentence-transformers model. Whatever you
pick, this is the only function that should know about it.
"""
from __future__ import annotations
from dataclasses import dataclass
import psycopg
from pgvector.psycopg import register_vector
from .config import settings


@dataclass
class Chunk:
    id: int | None
    source: str
    section: str | None
    ordinal: int
    content: str


def connect():
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return one embedding per input text.
    TODO(W1): implement with your chosen provider. Must return vectors of length
    settings.embed_dim. Batch the calls.
    """
    raise NotImplementedError("Pick an embedding provider — see module docstring.")


def insert_chunks(conn, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    """TODO(W1): bulk-insert chunks + embeddings. Use executemany / COPY."""
    raise NotImplementedError


def vector_search(conn, query_vec: list[float], k: int) -> list[Chunk]:
    """TODO(W1): cosine nearest-neighbour search via pgvector (<=> operator)."""
    raise NotImplementedError


def keyword_search(conn, query: str, k: int) -> list[Chunk]:
    """TODO(W3): full-text search via the tsv column (ts_rank). BM25 half of hybrid."""
    raise NotImplementedError
