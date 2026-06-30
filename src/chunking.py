"""Chunking strategies. Keep them swappable so chunk size is an experiment knob."""
from __future__ import annotations
from .store import Chunk
from .config import settings


def chunk_by_section(source: str, text: str) -> list[Chunk]:
    """Split a document into chunks on logical sections (headings), falling back to
    a sliding character window of settings.chunk_chars with chunk_overlap.

    Preserve the section heading on each chunk — it's what citations point at.
    TODO(W1): implement. Start simple (fixed window); add heading-awareness once the
    pipeline runs end to end.
    """
    raise NotImplementedError
