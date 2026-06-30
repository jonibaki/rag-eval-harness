"""Build the index: corpus files -> chunks -> embeddings -> pgvector.

Usage: python -m src.ingest --corpus ./corpus
The corpus is the Natipost docs + a selected set of source files you understand well
(so you can author the golden set accurately). Keep it bounded — a few dozen files.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .store import connect, insert_chunks, embed_texts, Chunk
from .chunking import chunk_by_section


def load_corpus(root: Path) -> list[tuple[str, str]]:
    """Return (source_name, text) for each .md / .py / .txt file under root.
    TODO(W1): walk the dir, read text files, skip binaries/large files."""
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    args = ap.parse_args()

    all_chunks: list[Chunk] = []
    for source, text in load_corpus(args.corpus):
        all_chunks.extend(chunk_by_section(source, text))

    embeddings = embed_texts([c.content for c in all_chunks])
    with connect() as conn:
        insert_chunks(conn, all_chunks, embeddings)
    print(f"ingested {len(all_chunks)} chunks")


if __name__ == "__main__":
    main()
