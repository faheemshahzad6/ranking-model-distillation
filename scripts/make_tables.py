"""Stage 6: write the README tables from results/*.json, so the README cannot drift from what was measured."""

import re

from rmd import config
from rmd.data import DATASET_NAME

FRACTIONS = (0.25, 0.5, 1.0)


def name(fraction: float) -> str:
    return f"student-f{int(fraction * 100):03d}"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def table(header: list[str], align: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def results_table() -> str:
    before = config.read_result("before")["test"]
    after = config.read_result(f"after_{name(1.0)}")["test"]
    ref = config.read_result("reference")
    depth = ref["rerank_depth"]
    systems = [
        ("Student before training (bge-small-en-v1.5)", before["metrics"], before["one_at_a_time"]),
        ("Student after distillation", after["metrics"], after["one_at_a_time"]),
        (
            f"Reference: untrained student, then the teacher reranks its top {depth}",
            ref["test"]["metrics"],
            ref["test"]["one_at_a_time"],
        ),
    ]
    rows = [
        [
            label,
            pct(m["ndcg@10"]),
            pct(m["mrr@10"]),
            pct(m["recall@100"]),
            f"{t['queries_per_second']:.1f}",
            f"{t['median_ms']:.0f}",
        ]
        for label, m, t in systems
    ]
    body = table(
        ["System", "nDCG@10 (%)", "MRR@10 (%)", "Recall@100 (%)", "Queries per second", "Median latency (ms)"],
        ["---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )
    note = (
        f"Measured on the {before['metrics']['queries']} {DATASET_NAME} test queries and their human relevance "
        f"labels, retrieving from all {before['corpus_docs']:,} abstracts. Speed is one query at a time, with the "
        f"corpus already encoded: {before['one_at_a_time']['queries_timed']} test queries for the student rows and "
        f"{ref['test']['one_at_a_time']['queries_timed']} for the reference row, on a laptop GPU shared with other "
        f"jobs, so treat the speeds as a ratio rather than absolute figures. Recall@100 is the same for the first and "
        f"third rows because reranking only reorders the same {depth} abstracts."
    )
    return body + "\n\n" + note


def teacher_table() -> str:
    choice = config.read_result("teacher_choice")
    rows = [["Student alone (no reranking)", pct(choice["student_only"]["ndcg@10"]), "", ""]]
    for model, t in sorted(choice["teachers"].items(), key=lambda kv: -kv[1]["metrics"]["ndcg@10"]):
        rows.append(
            [
                f"`{model}`",
                pct(t["metrics"]["ndcg@10"]),
                f"{t['pairs_per_second']:.1f}",
                "chosen" if model == choice["chosen"] else "",
            ]
        )
    body = table(
        ["Candidate teacher", "Dev nDCG@10 (%)", "Pairs scored per second", ""],
        ["---", "---:", "---:", "---"],
        rows,
    )
    note = (
        f"Each candidate reranks the untrained student's top {choice['depth']} for the {choice['dev_queries']} dev "
        f"queries. The rule: the best dev nDCG@10 among candidates that beat the student by at least "
        f"{pct(choice['min_gain'])} points and score at least {choice['min_pairs_per_second']:.0f} pairs per second."
    )
    return body + "\n\n" + note


def curve_table() -> str:
    before = config.read_result("before")
    rows = [
        [
            "0% (untrained)",
            "0",
            "0",
            "0",
            pct(before["dev"]["metrics"]["ndcg@10"]),
            pct(before["test"]["metrics"]["ndcg@10"]),
        ]
    ]
    for f in FRACTIONS:
        try:
            train = config.read_result(f"train_{name(f)}")
            after = config.read_result(f"after_{name(f)}")
        except FileNotFoundError:
            continue
        rows.append(
            [
                f"{int(f * 100)}%",
                f"{train['train_queries']:,}",
                f"{train['query_passage_pairs']:,}",
                f"{train['train_seconds'] / 60:.1f}",
                pct(after["dev"]["metrics"]["ndcg@10"]),
                pct(after["test"]["metrics"]["ndcg@10"]),
            ]
        )
    return table(
        [
            "Share of training queries",
            "Training queries",
            "Teacher-scored pairs seen",
            "Training time (minutes)",
            "Dev nDCG@10 (%)",
            "Test nDCG@10 (%)",
        ],
        ["---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def setup_table() -> str:
    data = config.read_result("data")
    mining = config.read_result("mining")
    ref = config.read_result("reference")
    train = config.read_result(f"train_{name(1.0)}")
    k = mining["candidates_per_source"]
    rows = [
        ["Corpus", f"{data['corpus_passages']:,} abstracts"],
        ["Training queries (text only; their labels are never read)", f"{data['train_queries']:,}"],
        [
            "Training queries dropped because their text matches a dev or test query",
            str(data["train_queries_dropped_for_overlap"]),
        ],
        ["Dev queries (held out of the train split; used to pick the teacher)", f"{data['dev_queries']:,}"],
        [
            "Test queries (human labels; used only for the final measurement)",
            f"{data['test_queries']:,} with {data['test_relevance_labels']:,} relevance labels",
        ],
        ["Teacher", f"`{mining['teacher']}`"],
        [
            f"Candidates per training query (student top {k} plus BM25 top {k}, merged)",
            f"{mining['mean_candidates_per_query']} on average",
        ],
        [
            "Query and abstract pairs scored by the teacher for training",
            f"{mining['teacher_pairs_scored']:,} in {mining['teacher_seconds'] / 60:.1f} minutes",
        ],
        [
            f"Training lists (teacher's top abstract plus {mining['list_size'] - 1} others)",
            f"{mining['training_lists']:,}",
        ],
        [
            "Student training",
            f"{train['steps']} steps, batch {train['batch_size']}, {train['epochs']} epoch(s), "
            f"{train['train_seconds'] / 60:.1f} minutes",
        ],
        [
            "Teacher pairs scored to rerank the test set",
            f"{ref['test']['teacher_pairs_scored']:,} at {ref['test']['teacher_pairs_per_second']:.0f} per second",
        ],
    ]
    return table(["Item", "Value"], ["---", "---"], rows)


def headline() -> str:
    before = config.read_result("before")["test"]
    after = config.read_result(f"after_{name(1.0)}")["test"]
    ref = config.read_result("reference")["test"]
    speed = after["one_at_a_time"]["queries_per_second"] / ref["one_at_a_time"]["queries_per_second"]
    return (
        f"On the {before['metrics']['queries']} human-labelled {DATASET_NAME} test queries, nDCG@10 went from "
        f"{pct(before['metrics']['ndcg@10'])}% before distillation to {pct(after['metrics']['ndcg@10'])}% after, "
        f"against {pct(ref['metrics']['ndcg@10'])}% for the untrained student with the teacher reranking its top 100. "
        f"The distilled student answers {after['one_at_a_time']['queries_per_second']:.0f} queries per second one at "
        f"a time, about {speed:.0f} times the {ref['one_at_a_time']['queries_per_second']:.2f} queries per second of "
        f"the pipeline that runs the teacher on every search."
    )


def timing() -> str:
    stages = [
        ("Prepare data", "data"),
        ("Choose the teacher", "teacher_choice"),
        ("Baseline and reference", "reference"),
    ]
    stages += [("Mine and score training data", "mining")]
    for f in FRACTIONS:
        share = f"{int(f * 100)}%"
        stages += [(f"Train on {share}", f"train_{name(f)}"), (f"Evaluate {share}", f"after_{name(f)}")]
    rows, total, peaks = [], 0.0, []
    for label, key in stages:
        try:
            r = config.read_result(key)
        except FileNotFoundError:
            continue
        total += r["seconds"]
        rows.append([label, f"{r['seconds'] / 60:.1f}"])
        peaks += [r[k] for k in ("peak_rss_gb", "peak_gpu_memory_gb") if r.get(k) is not None]
    rows.append(["Total", f"{total / 60:.1f}"])
    note = (
        f"Wall-clock time of our run, on {config.machine()['chip']}"
        f" with the GPU shared with other jobs. The highest memory reading of any stage was {max(peaks):.1f} GB."
    )
    return table(["Stage", "Minutes"], ["---", "---:"], rows) + "\n\n" + note


def replace_block(text: str, key: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {key}:start -->\n).*?(\n?<!-- {key}:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"README has no {key} block")
    return pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2).lstrip("\n"), text)


def main() -> None:
    readme = config.ROOT / "README.md"
    text = readme.read_text()
    for key, build in (
        ("headline", headline),
        ("results", results_table),
        ("teacher", teacher_table),
        ("curve", curve_table),
        ("setup", setup_table),
        ("timing", timing),
    ):
        text = replace_block(text, key, build())
    readme.write_text(text)
    print("README tables updated")


if __name__ == "__main__":
    main()
