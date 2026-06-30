# rag-eval-harness

_A retrieval-augmented Q&A system over the Natipost codebase and docs — built to be
**measured, not just demoed**. The interesting part isn't the retrieval — it's the
evaluation harness that scores answer faithfulness, citation accuracy, and refusal
behaviour, and lets me compare retrieval strategies with real numbers.

> Built solo with AI-assisted development (Claude Code). Architecture, evaluation
> design, and the experiments are my own.

---

## Results

> Fill this in from `eval/run_eval.py` output. **This table is the point of the repo —
> lead with it.** Recruiters read the table first.

| Config | Recall@5 | MRR | Faithfulness | Correctness | Citation acc. | Refusal acc. | p50 latency | $/query |
|--------|---------:|----:|-------------:|------------:|--------------:|-------------:|------------:|--------:|
| Naive top-k (k=5, 800-char chunks) | – | – | – | – | – | – | – | – |
| Hybrid (BM25 + vector, k=5)        | – | – | – | – | – | – | – | – |

**Headline finding:** _e.g. "Hybrid retrieval cut bad citations from X% to Y% with no
latency penalty."_ ← write this once you have numbers; it's your interview one-liner.

---

## What it does

1. Ingests a bounded corpus (Natipost docs + selected source files) → chunks by
   logical section → embeds → stores in Postgres/pgvector.
2. `POST /query` retrieves the most relevant chunks and asks Claude to answer
   **using only the retrieved context**, returning: `answer`, `citations`
   (which chunks it used), and `grounded` (false ⇒ it refused because the answer
   wasn't in the corpus).
3. `eval/` scores the whole pipeline against a hand-authored golden set.

## Design decisions

- **Postgres + pgvector**, not a toy vector DB — closer to production, and reuses
  Postgres depth from prior work.
- **Forced citation + refusal**: the model must cite the chunk it used and must say
  "not in the provided context" rather than guess. The golden set tests this directly.
- **Swappable retrieval and chunking** behind small interfaces, so the experiment
  (naive vs hybrid) is a config change, not a rewrite.
- **No UI.** Out of scope on purpose — the API and the evals are the deliverable.

## Architecture

```
corpus ──> ingest.py ──> chunking.py ──> embeddings ──> store.py (pgvector)
                                                              │
query ──> api.py ──> retrieval.py ──(chunks)──> generate.py ──┘──> {answer, citations, grounded}
                                                              │
                              eval/run_eval.py ──> metrics.py ──> results table
```

## Quickstart

```bash
cp .env.example .env            # add your ANTHROPIC_API_KEY
docker compose up -d            # postgres + pgvector
pip install -r requirements.txt
python -m src.ingest --corpus ./corpus    # build the index
uvicorn src.api:app --reload    # serve POST /query
python -m eval.run_eval --config naive    # score it
python -m eval.run_eval --config hybrid   # compare
```

## Evaluation

The golden set (`eval/golden_set.jsonl`) is hand-authored:
- ~40 answerable questions, each with a reference answer and the exact source chunk.
- ~10 **unanswerable** questions (answer not in the corpus) to test refusal.

Metrics (`eval/metrics.py`):
- **Retrieval:** recall@k, MRR — did we fetch the right chunk at all?
- **Answer:** faithfulness (every claim supported by retrieved text), correctness
  vs reference (LLM-as-judge with a rubric), citation accuracy (does the cited chunk
  actually contain the answer?).
- **Behaviour:** refusal accuracy on the unanswerable set.
- **Ops:** cost and latency per query.

## Scope (deliberately excluded)

No fine-tuning, no agents/tool-loops, no frontend, no multi-corpus. One corpus,
RAG only, evaluation deep.

## What I'd improve next

- _e.g. reranking, query rewriting, chunk-size sweep, larger golden set, eval on a
  second corpus to test generalisation._ ← shows judgment; fill in last.

## Build log (weekend by weekend)

- **W1** — ingest → chunk → embed → retrieve → `/query` returning cited answers, end to end.
- **W2** — the eval harness: golden set, all metrics, running in CI. _The weekend that matters._
- **W3** — naive-vs-hybrid experiment, results table, cost/latency notes, polish.
