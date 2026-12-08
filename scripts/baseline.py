"""Stage 2: measure the untrained student, and the upper reference of the student plus teacher reranking.

Both are measured on the human-labelled test queries with full-corpus retrieval, before any training happens.
"""

import numpy as np

from rmd import config
from rmd.experiment import (
    RERANK_LATENCY_QUERIES,
    evaluate_student,
    load_data,
    load_splits,
    one_at_a_time_rerank,
    rerank_run,
)
from rmd.metrics import evaluate_run
from rmd.retrieval import load_student
from rmd.teacher import load_teacher


def public(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def main() -> None:
    watch = config.Stopwatch()
    gpu = config.GpuMemoryPeak()
    data = load_data()
    splits = load_splits()
    student = load_student(config.STUDENT)

    dev = evaluate_student(student, data, splits["dev"], data.qrels["dev"])
    test = evaluate_student(student, data, splits["test"], data.qrels["test"], corpus=dev["_corpus"])
    config.write_result(
        "before",
        {"model": config.STUDENT, "dev": public(dev), "test": public(test), "seconds": watch.seconds()},
    )
    config.WORK.mkdir(parents=True, exist_ok=True)
    np.save(config.WORK / "test_top100_untrained.npy", test["_indices"])

    teacher = load_teacher(config.teacher_name())
    run, seconds, pairs = rerank_run(teacher, data, splits["test"], test["_indices"])
    metrics = evaluate_run(run, {q: data.qrels["test"][q] for q in splits["test"]})
    texts = [data.queries[q] for q in splits["test"][:RERANK_LATENCY_QUERIES]]
    latency = one_at_a_time_rerank(student, teacher, texts, test["_doc_emb"], data.doc_texts, config.RERANK_DEPTH)
    config.write_result(
        "reference",
        {
            "student": config.STUDENT,
            "teacher": config.teacher_name(),
            "rerank_depth": config.RERANK_DEPTH,
            "test": {
                "metrics": metrics,
                "teacher_pairs_scored": pairs,
                "teacher_seconds": round(seconds, 1),
                "teacher_pairs_per_second": round(pairs / seconds, 1),
                "one_at_a_time": latency,
            },
            "peak_gpu_memory_gb": gpu.gb(),
            "peak_rss_gb": round(config.peak_rss_gb(), 2),
            "seconds": watch.seconds(),
        },
    )
    print("before", dev["metrics"], test["metrics"])
    print("reference", metrics, latency)


if __name__ == "__main__":
    main()
