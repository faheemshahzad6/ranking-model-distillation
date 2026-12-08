"""Turning retrieved candidates and teacher scores into listwise training examples."""

from __future__ import annotations

import random
from collections.abc import Sequence


def merge_candidates(*ranked_lists: Sequence[int]) -> list[int]:
    """Union of several ranked lists, first occurrence wins, order kept."""
    seen: set[int] = set()
    out: list[int] = []
    for ranked in ranked_lists:
        for doc in ranked:
            if doc not in seen:
                seen.add(doc)
                out.append(int(doc))
    return out


def select_listwise(
    candidates: Sequence[int], scores: Sequence[float], n_others: int, rng: random.Random
) -> tuple[list[int], list[float]] | None:
    """One training list: the teacher's top candidate first, then `n_others` drawn from the rest.

    Every candidate came from a retriever, so all of them are hard negatives. Drawing at random from the
    whole teacher ranking, not only its next few, gives the student close calls and clear misses in one list.
    Returns None when a query has too few candidates to fill the list.
    """
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores differ in length")
    if len(candidates) < n_others + 1:
        return None
    ranked = sorted(range(len(candidates)), key=lambda i: -scores[i])
    picked = [ranked[0], *sorted(rng.sample(ranked[1:], n_others), key=lambda i: -scores[i])]
    return [int(candidates[i]) for i in picked], [float(scores[i]) for i in picked]
