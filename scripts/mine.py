"""Stage 3: build the training data from training queries alone, with no human labels.

For each training query the untrained student and BM25 each retrieve candidates, the teacher scores every
merged candidate, and each query yields listwise examples labelled with the teacher's scores.
"""

import json
import random

from rmd import config
from rmd.experiment import load_data, load_splits
from rmd.mining import merge_candidates, select_listwise
from rmd.retrieval import Bm25, dense_search, encode_corpus, encode_queries, load_student
from rmd.teacher import load_teacher, score_pairs


def main() -> None:
    watch = config.Stopwatch()
    gpu = config.GpuMemoryPeak()
    data = load_data()
    train = load_splits()["train"]
    texts = [data.queries[q] for q in train]
    k = config.CANDIDATES_PER_SOURCE

    student = load_student(config.STUDENT)
    doc_emb, _ = encode_corpus(student, data.doc_texts)
    dense_idx, _ = dense_search(encode_queries(student, texts), doc_emb, k)
    del student, doc_emb
    bm25_idx = Bm25(data.doc_texts).search(texts, k)
    candidates = [merge_candidates(d, b) for d, b in zip(dense_idx, bm25_idx, strict=True)]
    retrieve_seconds = watch.seconds()

    teacher = load_teacher(config.teacher_name())
    pairs = [(text, data.doc_texts[i]) for text, cands in zip(texts, candidates, strict=True) for i in cands]
    scores, teacher_seconds = score_pairs(teacher, pairs)

    rng = random.Random(config.SEED)
    rows, offset, skipped = [], 0, 0
    for q, cands in zip(train, candidates, strict=True):
        q_scores = scores[offset : offset + len(cands)].tolist()
        offset += len(cands)
        for _ in range(config.LISTS_PER_QUERY):
            picked = select_listwise(cands, q_scores, config.LIST_SIZE - 1, rng)
            if picked is None:
                skipped += 1
                continue
            rows.append({"query_id": q, "doc_indices": picked[0], "teacher_scores": picked[1]})

    path = config.WORK / "train_lists.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    spread = [max(r["teacher_scores"]) - min(r["teacher_scores"]) for r in rows]
    config.write_result(
        "mining",
        {
            "teacher": config.teacher_name(),
            "train_queries": len(train),
            "candidates_per_source": k,
            "mean_candidates_per_query": round(len(pairs) / len(train), 1),
            "teacher_pairs_scored": len(pairs),
            "teacher_seconds": round(teacher_seconds, 1),
            "teacher_pairs_per_second": round(len(pairs) / teacher_seconds, 1),
            "training_lists": len(rows),
            "lists_skipped_too_few_candidates": skipped,
            "list_size": config.LIST_SIZE,
            "mean_teacher_score_spread_in_list": round(sum(spread) / len(spread), 2),
            "retrieval_seconds": retrieve_seconds,
            "peak_gpu_memory_gb": gpu.gb(),
            "peak_rss_gb": round(config.peak_rss_gb(), 2),
            "seconds": watch.seconds(),
        },
    )
    print(config.read_result("mining"))


if __name__ == "__main__":
    main()
