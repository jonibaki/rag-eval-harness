"""Run the golden set through a chosen retrieval config and print the metrics table.

Usage:
  python -m eval.run_eval --config naive
  python -m eval.run_eval --config hybrid

Run both and paste the two rows into the README results table. That table is the
deliverable.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from tabulate import tabulate

from src.retrieval import get_retriever
from src.generate import answer as generate_answer
from src.config import settings
from . import metrics

GOLDEN = Path(__file__).parent / "golden_set.jsonl"

# rough per-1M-token prices for the $/query estimate — keep current.
PRICE_IN_PER_M = 3.0
PRICE_OUT_PER_M = 15.0


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]


def cost(usage: dict) -> float:
    return (usage["input_tokens"] / 1e6) * PRICE_IN_PER_M + \
           (usage["output_tokens"] / 1e6) * PRICE_OUT_PER_M


def run(config: str) -> dict:
    retriever = get_retriever(config)
    rows, latencies, costs = [], [], []

    for item in load_golden():
        t0 = time.perf_counter()
        chunks = retriever.retrieve(item["question"], settings.top_k)
        a = generate_answer(item["question"], chunks)
        latencies.append(time.perf_counter() - t0)
        costs.append(cost(a.usage))

        rows.append({
            "retrieved": [c.source for c in chunks],
            "gold": item["gold_source"],
            "answerable": item["answerable"],
            "grounded": a.grounded,
            # TODO(W2): also collect faithfulness/correctness/citation scores here
        })

    r = metrics.aggregate_retrieval(rows, settings.top_k)
    out = {
        "config": config,
        "recall@k": round(r["recall@k"], 3),
        "mrr": round(r["mrr"], 3),
        "refusal_acc": round(metrics.refusal_accuracy(rows), 3),
        "p50_latency_s": round(sorted(latencies)[len(latencies) // 2], 3),
        "usd_per_query": round(sum(costs) / len(costs), 5),
        # TODO(W2): faithfulness / correctness / citation_acc means
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["naive", "hybrid"], default="naive")
    args = ap.parse_args()
    result = run(args.config)
    print(tabulate([result], headers="keys", tablefmt="github"))


if __name__ == "__main__":
    main()
