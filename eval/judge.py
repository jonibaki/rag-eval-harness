"""LLM-as-judge scoring. Keep rubrics strict and return a number, not prose, so the
metrics are aggregatable. Use a low max_tokens and ask for JSON {"score": float}.

Judge with the same provider as generation is fine for a portfolio piece; note the
limitation in the README (self-judging bias) — naming that limitation is itself a
signal of maturity.
"""
from __future__ import annotations
import json
from anthropic import Anthropic
from src.config import settings

_client = Anthropic(api_key=settings.anthropic_api_key)


def _judge(prompt: str) -> float:
    msg = _client.messages.create(
        model=settings.anthropic_model,
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = "".join(b.text for b in msg.content if b.type == "text")
    return float(json.loads(raw)["score"])


FAITHFULNESS_RUBRIC = """Score 0.0-1.0 how well the ANSWER is supported by the CONTEXT.
1.0 = every claim is directly supported; 0.0 = unsupported or contradicted.
Penalise any claim not present in the context, even if true in general.
Return ONLY: {"score": <float>}

CONTEXT:
{context}

ANSWER:
{answer}"""

# TODO(W2): add CORRECTNESS_RUBRIC and CITATION_RUBRIC in the same shape,
# then expose score_faithfulness / score_correctness / score_citation here.
