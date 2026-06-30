"""Metrics. Retrieval metrics are implemented as worked examples (they're simple and
deterministic). Answer-quality metrics are LLM-as-judge — see judge.py — and have
clear signatures for you to fill in.

Understand every function here cold: this module is what an interviewer will probe.
"""
from __future__ import annotations
from statistics import mean


# ---- retrieval metrics (implemented) ------------------------------------------

def recall_at_k(retrieved_sources: list[str], gold_source: str, k: int) -> float:
    """1.0 if the gold source appears in the top-k retrieved chunks, else 0.0."""
    return 1.0 if gold_source in retrieved_sources[:k] else 0.0


def reciprocal_rank(retrieved_sources: list[str], gold_source: str) -> float:
    """1/rank of the first correct chunk (0 if not retrieved). Mean over the set = MRR."""
    for i, src in enumerate(retrieved_sources, start=1):
        if src == gold_source:
            return 1.0 / i
    return 0.0


def aggregate_retrieval(per_query: list[dict], k: int) -> dict:
    """per_query items: {'retrieved': [src,...], 'gold': src, 'answerable': bool}."""
    ans = [q for q in per_query if q["answerable"]]
    return {
        "recall@k": mean(recall_at_k(q["retrieved"], q["gold"], k) for q in ans),
        "mrr": mean(reciprocal_rank(q["retrieved"], q["gold"]) for q in ans),
    }


# ---- behaviour metric (implemented) -------------------------------------------

def refusal_accuracy(per_query: list[dict]) -> float:
    """On UNanswerable questions, correct behaviour is grounded == False.
    per_query items need: {'answerable': bool, 'grounded': bool}."""
    una = [q for q in per_query if not q["answerable"]]
    if not una:
        return float("nan")
    return mean(1.0 if q["grounded"] is False else 0.0 for q in una)


# ---- answer-quality metrics (LLM-as-judge — implement with judge.py) ----------

def faithfulness(answer: str, retrieved_text: str) -> float:
    """Is every claim in the answer supported by the retrieved text? 0..1.
    TODO(W2): call judge.score_faithfulness with a strict rubric."""
    raise NotImplementedError


def correctness(answer: str, reference_answer: str) -> float:
    """Does the answer match the reference? 0..1.
    TODO(W2): call judge.score_correctness."""
    raise NotImplementedError


def citation_accuracy(cited_chunk_texts: list[str], reference_answer: str) -> float:
    """Do the cited chunks actually contain the answer? 0..1.
    TODO(W2): judge whether the cited text supports the reference answer."""
    raise NotImplementedError
