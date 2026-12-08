"""Loading SciFact from the BEIR copies on Hugging Face, and the split bookkeeping around it."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DATASET_NAME = "SciFact"
CORPUS_REPO = "BeIR/scifact"
QRELS_REPO = "BeIR/scifact-qrels"
QRELS_SPLITS = ("train", "test")


@dataclass
class Beir:
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, dict[str, int]]]  # split -> query id -> doc id -> grade


def doc_text(title: str | None, text: str | None) -> str:
    return " ".join(part.strip() for part in (title or "", text or "") if part and part.strip())


def parse_qrels(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, int]]:
    """Turn BEIR qrel rows into {query id: {doc id: grade}}. Ids are cast to str because the TSVs parse as ints."""
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        q, d, g = str(row["query-id"]), str(row["corpus-id"]), int(row["score"])
        out.setdefault(q, {})[d] = g
    return out


def normalise_query(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def drop_overlapping_queries(train: list[str], held_out: list[str], queries: Mapping[str, str]) -> list[str]:
    """Drop training queries whose normalised text equals a held-out query, so no test question leaks into training."""
    held = {normalise_query(queries[q]) for q in held_out}
    return [q for q in train if normalise_query(queries[q]) not in held]


def seeded_shuffle(ids: list[str], seed: int) -> list[str]:
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    return shuffled


def split_off(ids: list[str], n: int, seed: int) -> tuple[list[str], list[str]]:
    """Seeded split into (n held-out ids, the rest), both sorted; independent of input order."""
    if not 0 < n < len(ids):
        raise ValueError("n must be between 1 and len(ids) - 1")
    shuffled = seeded_shuffle(ids, seed)
    return sorted(shuffled[:n]), sorted(shuffled[n:])


def sample_fraction(ids: list[str], fraction: float, seed: int) -> list[str]:
    """A seeded subset; smaller fractions are prefixes of larger ones, so the learning curve uses nested data."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    shuffled = seeded_shuffle(ids, seed)
    return shuffled[: max(1, round(len(shuffled) * fraction))]


def load_beir() -> Beir:
    from datasets import load_dataset

    corpus = load_dataset(CORPUS_REPO, "corpus", split="corpus")
    queries = load_dataset(CORPUS_REPO, "queries", split="queries")
    qrels = {}
    for split in QRELS_SPLITS:
        rows = load_dataset(QRELS_REPO, data_files={split: f"{split}.tsv"}, split=split, delimiter="\t")
        qrels[split] = parse_qrels(rows)
    return Beir(
        doc_ids=[str(i) for i in corpus["_id"]],
        doc_texts=[doc_text(t, x) for t, x in zip(corpus["title"], corpus["text"], strict=True)],
        queries={str(i): t for i, t in zip(queries["_id"], queries["text"], strict=True)},
        qrels=qrels,
    )
