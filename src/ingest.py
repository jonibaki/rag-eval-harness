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

# Only ingest text formats we can read as-is. Anything else (images, PDFs, binaries)
# is skipped rather than fed as garbage bytes into the embedder.
_TEXT_EXTENSIONS = {".md", ".py", ".txt"}
# Guard against a single stray huge file quietly ballooning embedding cost/time.
# The corpus is meant to be a few dozen ordinary source/doc files.
_MAX_FILE_BYTES = 1_000_000  # 1 MB


def load_corpus(root: Path) -> list[tuple[str, str]]:
    """Return (source_name, text) for each text file under root.

    source_name is the path *relative to root* (e.g. "docs/billing.md"), not the
    absolute path — it becomes the citation label the user sees, so it should be
    short and portable across machines.

    Files are returned in sorted order. That determinism matters: chunk ordinals and
    therefore chunk ids fall out of ingest order, and a stable corpus makes eval runs
    reproducible instead of shifting every time the filesystem hands back files in a
    different order.
    """
    corpus: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _TEXT_EXTENSIONS:
            continue
        if path.stat().st_size > _MAX_FILE_BYTES:
            print(f"skipping {path} — larger than {_MAX_FILE_BYTES} bytes")
            continue
        # errors="replace" so one file with an odd byte doesn't abort the whole run.
        text = path.read_text(encoding="utf-8", errors="replace")
        corpus.append((str(path.relative_to(root)), text))
    return corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    args = ap.parse_args()

    all_chunks: list[Chunk] = []
    for source, text in load_corpus(args.corpus):
        all_chunks.extend(chunk_by_section(source, text))

    embeddings = embed_texts([c.content for c in all_chunks])
    with connect() as conn:
        # Rebuild the index from scratch each run so the table always mirrors
        # ./corpus exactly. Ingest is otherwise append-only, which would duplicate
        # every chunk on a re-run and silently corrupt eval numbers. RESTART IDENTITY
        # resets the id sequence so chunk ids stay stable/reproducible across runs.
        # (Trade-off: re-embeds the whole corpus every time — fine at this size.)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE chunks RESTART IDENTITY")
        insert_chunks(conn, all_chunks, embeddings)
    print(f"ingested {len(all_chunks)} chunks")


if __name__ == "__main__":
    main()
