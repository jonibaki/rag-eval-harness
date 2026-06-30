"""Storage + embedding boundary.

Embeddings note: Anthropic does not serve an embeddings endpoint. Pick ONE provider
in embed_texts() and keep EMBED_DIM in .env / schema.sql in sync with it. Common
choices: Voyage AI (voyage-3, 1024-d — Anthropic's recommended partner), OpenAI
text-embedding-3-small (1536-d), or a local sentence-transformers model. Whatever you
pick, this is the only function that should know about it.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import psycopg
import voyageai
from pgvector.psycopg import register_vector
from .config import settings

# One Voyage client for the process. The SDK reads VOYAGE_API_KEY from the env by
# default; we pass it explicitly so the key lives in our single Settings object.
_voyage = voyageai.Client(api_key=settings.voyage_api_key)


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


def embed_texts(texts: list[str], input_type: str = "document") -> list[list[float]]:
    """Return one embedding per input text, using Voyage AI.

    input_type matters for retrieval quality: Voyage embeds the SAME text slightly
    differently depending on whether it's a stored passage ("document") or a search
    query ("query"). It prepends an internal instruction so that a question and the
    passage that answers it land closer together in vector space than naive symmetric
    encoding would put them. So: ingest passes "document" (the default), the query
    path passes "query". Get this wrong and recall quietly degrades.

    Voyage caps each request at 128 texts, so we batch. Returned vectors are length
    settings.embed_dim (1024 for voyage-3.5) — kept in sync with sql/schema.sql.
    """
    out: list[list[float]] = []
    for start in range(0, len(texts), 128):
        batch = texts[start:start + 128]
        resp = _voyage.embed(batch, model=settings.voyage_model, input_type=input_type)
        out.extend(resp.embeddings)
    return out


def insert_chunks(conn, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    """Bulk-insert chunks together with their embeddings.

    chunks[i] and embeddings[i] must describe the same text — they are produced as
    parallel lists in ingest, so a misalignment here would silently store the wrong
    vector for a chunk and corrupt every future search. We assert the lengths match
    rather than let zip() truncate the longer one.

    We let the DB assign id (BIGSERIAL) and never insert into the generated tsv
    column. Embeddings are wrapped as numpy arrays because pgvector's psycopg adapter
    (enabled by register_vector in connect()) serialises numpy arrays into the
    VECTOR wire format.
    """
    assert len(chunks) == len(embeddings), (
        f"{len(chunks)} chunks but {len(embeddings)} embeddings — parallel lists drifted"
    )
    rows = [
        (c.source, c.section, c.ordinal, c.content, np.asarray(emb, dtype=np.float32))
        for c, emb in zip(chunks, embeddings)
    ]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (source, section, ordinal, content, embedding) "
            "VALUES (%s, %s, %s, %s, %s)",
            rows,
        )
    conn.commit()


def vector_search(conn, query_vec: list[float], k: int) -> list[Chunk]:
    """Return the k chunks whose embeddings are nearest the query vector.

    `<=>` is pgvector's cosine-distance operator (0.0 = identical direction, 2.0 =
    opposite). ORDER BY ... <=> q LIMIT k is the textbook nearest-neighbour query;
    because the column has an HNSW index (vector_cosine_ops), Postgres answers it
    approximately — fast, but it can occasionally miss a true nearest neighbour.
    That approximation is one real source of the recall misses the eval harness
    is built to measure.
    """
    qvec = np.asarray(query_vec, dtype=np.float32)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, source, section, ordinal, content "
            "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
            (qvec, k),
        )
        return [Chunk(*row) for row in cur.fetchall()]


def keyword_search(conn, query: str, k: int) -> list[Chunk]:
    """TODO(W3): full-text search via the tsv column (ts_rank). BM25 half of hybrid."""
    raise NotImplementedError
