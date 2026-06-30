"""Answer generation. The model must (a) answer ONLY from retrieved context,
(b) cite the chunk ids it used, and (c) refuse when the answer isn't present.
The refusal behaviour is tested directly by the unanswerable golden-set questions.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from anthropic import Anthropic
from .store import Chunk
from .config import settings

_client = Anthropic(api_key=settings.anthropic_api_key)

SYSTEM = """You answer questions using ONLY the provided context chunks.
Rules:
- If the answer is not fully supported by the context, set "grounded" to false and
  say you cannot answer from the provided material. Do NOT use outside knowledge.
- Cite the id of every chunk you used in "citations".
- Be concise.
Return ONLY valid JSON: {"answer": str, "citations": [int], "grounded": bool}
No markdown, no preamble."""


@dataclass
class Answer:
    answer: str
    citations: list[int]
    grounded: bool
    usage: dict  # input/output tokens — feeds the $/query metric


def _format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[chunk {c.id} | {c.source} :: {c.section}]\n{c.content}"
                       for c in chunks)


def answer(query: str, chunks: list[Chunk]) -> Answer:
    """Single generation call. TODO(W1): wire up, parse JSON defensively (strip any
    stray fences), and surface token usage from the API response for cost tracking."""
    msg = _client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1000,
        system=SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Context:\n{_format_context(chunks)}\n\nQuestion: {query}",
        }],
    )
    raw = "".join(b.text for b in msg.content if b.type == "text")
    data = json.loads(raw)  # TODO: harden parsing
    return Answer(
        answer=data["answer"],
        citations=data.get("citations", []),
        grounded=data.get("grounded", False),
        usage={"input_tokens": msg.usage.input_tokens,
               "output_tokens": msg.usage.output_tokens},
    )
