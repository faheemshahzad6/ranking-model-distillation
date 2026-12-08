"""Stage 2: choose the teacher on dev queries only (never test).

Each candidate cross-encoder reranks the untrained student's top 20 for the dev queries; we record nDCG@10 and
pairs per second. The teacher is the candidate with the best dev nDCG@10 among those that beat the student alone
by at least MIN_GAIN (a teacher that ranks no better has nothing to teach) and score at least MIN_PAIRS_PER_SECOND
(the run scores about 40,000 pairs, which must fit the compute budget on a laptop GPU shared with other jobs).
"""

import gc
import sys

import torch

from rmd import config
from rmd.experiment import load_data, load_splits, rerank_run, run_from_indices
from rmd.metrics import evaluate_run
from rmd.retrieval import dense_search, encode_corpus, encode_queries, load_student
from rmd.teacher import load_teacher

# Open rerankers under Apache-2.0 or MIT. MS MARCO cross-encoders are left out: their training data is non-commercial.
CANDIDATES = (
    "BAAI/bge-reranker-base",
    "Alibaba-NLP/gte-reranker-modernbert-base",
    "mixedbread-ai/mxbai-rerank-base-v2",
    "BAAI/bge-reranker-v2-m3",
)
DEPTH = 20
MIN_GAIN = 0.01
MIN_PAIRS_PER_SECOND = 10.0


def pick(student_ndcg: float, teachers: dict) -> str | None:
    eligible = [
        n
        for n, t in teachers.items()
        if t["metrics"]["ndcg@10"] >= student_ndcg + MIN_GAIN and t["pairs_per_second"] >= MIN_PAIRS_PER_SECOND
    ]
    return max(eligible, key=lambda n: teachers[n]["metrics"]["ndcg@10"], default=None)


def repick() -> None:
    """Apply the rule again to saved measurements, for example after changing MIN_PAIRS_PER_SECOND."""
    out = config.read_result("teacher_choice")
    out["min_gain"], out["min_pairs_per_second"] = MIN_GAIN, MIN_PAIRS_PER_SECOND
    out["chosen"] = pick(out["student_only"]["ndcg@10"], out["teachers"])
    config.write_result("teacher_choice", out)
    print("chosen:", out["chosen"])


def main() -> None:
    if "--repick" in sys.argv:
        return repick()
    watch = config.Stopwatch()
    data = load_data()
    dev = load_splits()["dev"]
    qrels = {q: data.qrels["dev"][q] for q in dev}
    student = load_student(config.STUDENT)
    doc_emb, _ = encode_corpus(student, data.doc_texts)
    idx, _ = dense_search(encode_queries(student, [data.queries[q] for q in dev]), doc_emb, DEPTH)
    out = {
        "dev_queries": len(dev),
        "depth": DEPTH,
        "min_gain": MIN_GAIN,
        "min_pairs_per_second": MIN_PAIRS_PER_SECOND,
        "student_only": evaluate_run(run_from_indices(dev, idx, data.doc_ids), qrels),
        "teachers": {},
    }
    for name in CANDIDATES:
        teacher = load_teacher(name)
        run, seconds, pairs = rerank_run(teacher, data, dev, idx)
        out["teachers"][name] = {"metrics": evaluate_run(run, qrels), "pairs_per_second": round(pairs / seconds, 1)}
        print(name, out["teachers"][name], flush=True)
        del teacher
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    out["chosen"] = pick(out["student_only"]["ndcg@10"], out["teachers"])
    out["seconds"] = watch.seconds()
    config.write_result("teacher_choice", out)
    print("chosen:", out["chosen"])


if __name__ == "__main__":
    main()
