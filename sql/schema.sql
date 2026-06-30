-- pgvector store. EMBED_DIM must match your embedding model's output (default 1024).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT        NOT NULL,   -- file/doc the chunk came from
    section     TEXT,                   -- logical section heading, for citations
    ordinal     INT         NOT NULL,   -- position within source
    content     TEXT        NOT NULL,
    embedding   VECTOR(1024),           -- keep in sync with EMBED_DIM
    tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
