"""Chunking strategies. Keep them swappable so chunk size is an experiment knob."""
from __future__ import annotations
from .store import Chunk
from .config import settings


# Boundaries we prefer to cut on, best first: paragraph break, then line break,
# then a plain space. Snapping the window edge to one of these keeps chunks from
# slicing through the middle of a word or sentence, which would otherwise muddy the
# embedding (a vector of half a sentence) and make citations read awkwardly.
_BOUNDARIES = ("\n\n", "\n", " ")


def _snap_end(text: str, start: int, hard_end: int) -> int:
    """Find a clean place to end a chunk at or before hard_end.

    We only look backwards from hard_end, and only within the latter part of the
    window (we won't pull the cut earlier than the window's midpoint), so snapping
    never produces a tiny chunk just because the text happens to be one long line.
    If no boundary is found in that zone we fall back to the hard character cut.
    """
    if hard_end >= len(text):
        return len(text)
    floor = start + (hard_end - start) // 2  # don't snap back past the midpoint
    for sep in _BOUNDARIES:
        idx = text.rfind(sep, floor, hard_end)
        if idx != -1:
            return idx + len(sep)  # cut *after* the separator
    return hard_end


def chunk_by_section(source: str, text: str) -> list[Chunk]:
    """Split a document into overlapping fixed-size chunks (W1: simple, swappable).

    Sliding character window of settings.chunk_chars with settings.chunk_overlap,
    except each window end is snapped to the nearest natural boundary (see _snap_end)
    so we don't bisect words or sentences. The overlap means a fact sitting on a
    chunk boundary still appears whole in at least one chunk — important for recall.

    section is left None for now; heading-awareness (capturing the real section so
    citations can point at it) is the deliberately-deferred next upgrade.
    """
    size = settings.chunk_chars
    overlap = settings.chunk_overlap

    text = text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    ordinal = 0
    start = 0
    while start < len(text):
        end = _snap_end(text, start, start + size)
        content = text[start:end].strip()
        if content:  # skip windows that were pure whitespace
            chunks.append(Chunk(id=None, source=source, section=None,
                                ordinal=ordinal, content=content))
            ordinal += 1
        if end >= len(text):
            break
        # Step forward by (snapped end - overlap). Using the *snapped* end keeps the
        # real overlap close to the configured value and guarantees forward progress.
        start = max(end - overlap, start + 1)
    return chunks
