"""Ranking metrics computed from a run (ranked doc ids per query) and graded relevance labels."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

Run = Mapping[str, Sequence[str]]
Qrels = Mapping[str, Mapping[str, int]]


def ndcg_at_k(ranked: Sequence[str], rels: Mapping[str, int], k: int = 10) -> float:
    """nDCG@k with linear gain, the definition used by BEIR and trec_eval."""
    dcg = sum(rels.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranked[:k]))
    ideal = sorted((g for g in rels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked: Sequence[str], rels: Mapping[str, int], k: int = 10) -> float:
    for i, doc in enumerate(ranked[:k]):
        if rels.get(doc, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked: Sequence[str], rels: Mapping[str, int], k: int = 100) -> float:
    relevant = {d for d, g in rels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def evaluate_run(run: Run, qrels: Qrels) -> dict[str, float]:
    """Mean metrics over every query that has at least one relevant document.

    A query missing from the run scores zero rather than being skipped, so a broken run cannot look good.
    """
    queries = [q for q, rels in qrels.items() if any(g > 0 for g in rels.values())]
    if not queries:
        raise ValueError("no query has a relevant document")
    totals = {"ndcg@10": 0.0, "mrr@10": 0.0, "recall@100": 0.0}
    for q in queries:
        ranked = run.get(q, [])
        totals["ndcg@10"] += ndcg_at_k(ranked, qrels[q], 10)
        totals["mrr@10"] += mrr_at_k(ranked, qrels[q], 10)
        totals["recall@100"] += recall_at_k(ranked, qrels[q], 100)
    return {name: value / len(queries) for name, value in totals.items()} | {"queries": len(queries)}
