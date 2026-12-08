"""Shared steps of the scripts: loading the data, running a retriever over held-out queries, timing single queries."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from rmd import config
from rmd.data import Beir, drop_overlapping_queries, load_beir, split_off
from rmd.metrics import evaluate_run
from rmd.retrieval import dense_search, encode_corpus, encode_queries, sync
from rmd.teacher import score_pairs

SMOKE = os.environ.get("RMD_SMOKE") == "1"
if SMOKE:
    config.RESULTS = config.ROOT / "work" / "smoke" / "results"
    config.WORK = config.ROOT / "work" / "smoke"

LATENCY_QUERIES = 10 if SMOKE else 100
RERANK_LATENCY_QUERIES = 10 if SMOKE else 30  # each takes seconds, so fewer are timed


def splits_path() -> Path:
    return config.WORK / "splits.json"


def load_data() -> Beir:
    """SciFact, cut down to a small slice when RMD_SMOKE=1 so the whole pipeline runs in a few minutes."""
    data = load_beir()
    # Dev ids are a held-out slice of BEIR's train split; their labels are only read for those ids.
    data.qrels["dev"] = data.qrels["train"]
    if not SMOKE:
        return data
    rng = random.Random(config.SEED)
    keep = {"train": 80, "test": 30}
    for split, n in keep.items():
        ids = sorted(data.qrels[split])[:n]
        data.qrels[split] = {q: data.qrels[split][q] for q in ids}
    data.qrels["dev"] = data.qrels["train"]
    needed = {d for name, split in data.qrels.items() if name != "dev" for rels in split.values() for d in rels}
    pool = [i for i, d in enumerate(data.doc_ids) if d in needed]
    pool += rng.sample(range(len(data.doc_ids)), 1000)
    pool = sorted(set(pool))
    data.doc_ids = [data.doc_ids[i] for i in pool]
    data.doc_texts = [data.doc_texts[i] for i in pool]
    return data


def make_splits(data: Beir) -> dict:
    """SciFact has no dev split, so a seeded share of the training queries becomes dev; test stays BEIR's test."""
    test = sorted(data.qrels["test"])
    labelled_train = sorted(data.qrels["train"])
    dev, train_all = split_off(labelled_train, 20 if SMOKE else config.DEV_QUERIES, config.SEED)
    train = drop_overlapping_queries(train_all, test + dev, data.queries)
    return {"train": train, "dev": dev, "test": test, "train_dropped_for_overlap": len(train_all) - len(train)}


def load_splits() -> dict:
    return json.loads(splits_path().read_text())


def run_from_indices(query_ids: list[str], indices: np.ndarray, doc_ids: list[str]) -> dict[str, list[str]]:
    return {q: [doc_ids[i] for i in row] for q, row in zip(query_ids, indices, strict=True)}


def evaluate_student(
    model, data: Beir, query_ids: list[str], qrels: dict, depth: int = config.RERANK_DEPTH, corpus=None
) -> dict:
    """Full-corpus dense retrieval for the given queries; returns metrics, timings and the top-`depth` indices.

    Pass `corpus` (embeddings, seconds) from an earlier call with the same model to skip re-encoding.
    """
    doc_emb, corpus_seconds = corpus if corpus is not None else encode_corpus(model, data.doc_texts)
    texts = [data.queries[q] for q in query_ids]
    sync()
    start = time.perf_counter()
    q_emb = encode_queries(model, texts)
    idx, _ = dense_search(q_emb, doc_emb, depth)
    sync()
    batch_seconds = time.perf_counter() - start
    latency = one_at_a_time_student(model, texts[:LATENCY_QUERIES], doc_emb, depth)
    metrics = evaluate_run(run_from_indices(query_ids, idx, data.doc_ids), {q: qrels[q] for q in query_ids})
    return {
        "metrics": metrics,
        "corpus_docs": len(data.doc_texts),
        "corpus_encode_seconds": round(corpus_seconds, 1),
        "corpus_docs_per_second": round(len(data.doc_texts) / corpus_seconds, 1),
        "batched_queries_per_second": round(len(texts) / batch_seconds, 1),
        "one_at_a_time": latency,
        "_indices": idx,
        "_doc_emb": doc_emb,
        "_corpus": (doc_emb, corpus_seconds),
    }


def one_at_a_time_student(model, texts: list[str], doc_emb: torch.Tensor, depth: int) -> dict:
    """What one search costs online: encode one query and search the precomputed corpus index."""
    encode_queries(model, texts[:2])  # warm-up
    times = []
    for text in texts:
        sync()
        start = time.perf_counter()
        dense_search(encode_queries(model, [text]), doc_emb, depth)
        sync()
        times.append(time.perf_counter() - start)
    return latency_summary(times)


def one_at_a_time_rerank(
    student, teacher, texts: list[str], doc_emb: torch.Tensor, doc_texts: list[str], depth: int
) -> dict:
    """The upper reference pipeline for one query: student retrieves `depth` passages, the teacher rescores them all."""
    times = []
    for text in texts:
        sync()
        start = time.perf_counter()
        idx, _ = dense_search(encode_queries(student, [text]), doc_emb, depth)
        score_pairs(teacher, [(text, doc_texts[i]) for i in idx[0]], batch_size=depth)
        sync()
        times.append(time.perf_counter() - start)
    return latency_summary(times)


def latency_summary(times: list[float]) -> dict:
    arr = np.asarray(times) * 1000
    return {
        "queries_timed": len(times),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "queries_per_second": round(len(times) / float(np.sum(arr) / 1000), 2),
    }


def rerank_run(
    teacher, data: Beir, query_ids: list[str], indices: np.ndarray
) -> tuple[dict[str, list[str]], float, int]:
    """Teacher rescoring of each query's student top-k; returns the reordered run, seconds and pairs scored."""
    pairs, owners = [], []
    for qi, q in enumerate(query_ids):
        for i in indices[qi]:
            pairs.append((data.queries[q], data.doc_texts[i]))
            owners.append((qi, int(i)))
    scores, seconds = score_pairs(teacher, pairs)
    by_query: dict[int, list[tuple[float, int]]] = {}
    for (qi, i), s in zip(owners, scores, strict=True):
        by_query.setdefault(qi, []).append((float(s), i))
    run = {
        query_ids[qi]: [data.doc_ids[i] for _, i in sorted(items, key=lambda x: -x[0])]
        for qi, items in by_query.items()
    }
    return run, seconds, len(pairs)
