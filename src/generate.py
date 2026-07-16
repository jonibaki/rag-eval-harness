"""Answer generation. The model must (a) answer ONLY from retrieved context,
(b) cite the chunk ids it used, and (c) refuse when the answer isn't present.
The refusal behaviour is tested directly by the unanswerable golden-set questions.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import re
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


# Matches a leading/trailing markdown code fence, e.g. ```json ... ``` . Even when
# the system prompt says "no markdown", models sometimes wrap JSON in a fence — you
# cannot assume format instructions are followed 100% of the time, so we parse
# defensively rather than trust the model. This is a core "LLM output is not an API
# response" lesson: treat the text as untrusted and extract what we need.
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _parse_answer(raw: str) -> dict:
    """Best-effort extraction of the {answer, citations, grounded} JSON from the
    model's text. Tries, in order: (1) the raw string, (2) the string with a
    surrounding code fence stripped, (3) the first {...} object found anywhere in the
    text. Raises ValueError only if none of those yield valid JSON.
    """
    candidates = [raw.strip(), _FENCE.sub("", raw.strip())]
    # Last resort: grab the outermost brace-delimited span. Non-greedy would stop at
    # the first "}", so we use greedy .*? ... actually we want the widest object, so
    # match from the first "{" to the last "}".
    brace = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace:
        candidates.append(brace.group(0))

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not parse JSON from model output: {raw!r}")


def answer(query: str, chunks: list[Chunk]) -> Answer:
    """Ask Claude to answer the query using ONLY the retrieved chunks.

    Returns an Answer with the parsed fields plus token usage (which feeds the
    $/query cost metric later). Parsing is defensive — see _parse_answer — because
    the "JSON" the model returns is just text that usually looks like JSON.
    """
    msg = _client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1000,
        system=SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Context:\n{_format_context(chunks)}\n\nQuestion: {query}",
        }],
    )
    # The SDK returns a list of content blocks; concatenate the text ones. (A
    # well-behaved response here is a single text block, but joining is safe.)
    raw = "".join(b.text for b in msg.content if b.type == "text")
    data = _parse_answer(raw)

    # Coerce defensively: a missing/malformed field should degrade gracefully, not
    # crash the endpoint. In particular an unparseable "grounded" defaults to False
    # (safer to treat an unclear answer as a refusal than as a confident answer), and
    # citations are normalised to a list of ints.
    raw_citations = data.get("citations") or []
    citations = [int(c) for c in raw_citations if str(c).lstrip("-").isdigit()]
    return Answer(
        answer=str(data.get("answer", "")).strip(),
        citations=citations,
        grounded=bool(data.get("grounded", False)),
        usage={"input_tokens": msg.usage.input_tokens,
               "output_tokens": msg.usage.output_tokens},
    )
