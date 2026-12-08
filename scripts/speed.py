"""Stage 6: time the three systems interleaved, query by query, so they share the same machine conditions.

The other stages also time their systems, but minutes or hours apart on a GPU shared with other jobs. Here each
test query is run through the untrained student, the trained student and (for the first queries) the reference
pipeline in turn, so contention affects all three alike.

Usage: uv run scripts/speed.py   (or --run student-f100 to time a given trained model)
"""

import argparse
import time

from rmd import config
from rmd.experiment import RERANK_LATENCY_QUERIES, latency_summary, load_data, load_splits
from rmd.retrieval import dense_search, encode_corpus, encode_queries, load_student, sync
from rmd.teacher import load_teacher, score_pairs

STUDENT_QUERIES = 100


def timed(fn) -> float:
    sync()
    start = time.perf_counter()
    fn()
    sync()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="defaults to the run picked on dev")
    args = parser.parse_args()
    args.run = args.run or config.main_run()
    watch = config.Stopwatch()
    data = load_data()
    test = load_splits()["test"]
    texts = [data.queries[q] for q in test[:STUDENT_QUERIES]]
    depth = config.RERANK_DEPTH

    before = load_student(config.STUDENT)
    after = load_student(str(config.WORK / "models" / args.run))
    teacher = load_teacher(config.teacher_name())
    emb_before, _ = encode_corpus(before, data.doc_texts)
    emb_after, _ = encode_corpus(after, data.doc_texts)

    def student(model, emb, text):
        return dense_search(encode_queries(model, [text]), emb, depth)

    def reference(text):
        idx, _ = student(before, emb_before, text)
        score_pairs(teacher, [(text, data.doc_texts[i]) for i in idx[0]], batch_size=depth)

    for text in texts[:2]:  # warm-up, not timed
        student(before, emb_before, text), student(after, emb_after, text), reference(text)
    times = {"before": [], "after": [], "reference": []}
    for i, text in enumerate(texts):
        times["before"].append(timed(lambda t=text: student(before, emb_before, t)))
        times["after"].append(timed(lambda t=text: student(after, emb_after, t)))
        if i < RERANK_LATENCY_QUERIES:
            times["reference"].append(timed(lambda t=text: reference(t)))

    config.write_result(
        "speed",
        {
            "trained_run": args.run,
            "teacher": config.teacher_name(),
            "rerank_depth": depth,
            "one_at_a_time": {k: latency_summary(v) for k, v in times.items()},
            "machine": config.machine(),
            "seconds": watch.seconds(),
        },
    )
    print(config.read_result("speed")["one_at_a_time"])


if __name__ == "__main__":
    main()
