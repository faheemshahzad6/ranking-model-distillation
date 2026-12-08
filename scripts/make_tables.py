"""Stage 6: write the README tables from results/*.json, so the README cannot drift from what was measured."""

import json
import re

from rmd import config
from rmd.data import DATASET_NAME

FRACTIONS = (0.25, 0.5, 1.0)


VARIANT_EPOCHS = config.VARIANT_EPOCHS
trained_runs, main_run = config.trained_runs, config.main_run


def name(fraction: float, epochs: int = config.EPOCHS) -> str:
    return config.run_name(fraction, epochs)


def epochs_label(epochs: int) -> str:
    return f"{epochs} epoch" + ("" if epochs == 1 else "s")


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def table(header: list[str], align: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def results_table() -> str:
    before = config.read_result("before")["test"]
    ref = config.read_result("reference")
    speed = config.read_result("speed")
    timed = speed["one_at_a_time"]
    depth = ref["rerank_depth"]
    systems = [("Student before training (bge-small-en-v1.5)", before["metrics"], timed["before"])]
    for run, epochs in trained_runs():
        after = config.read_result(f"after_{run}")["test"]
        is_main = run == speed["trained_run"]
        mark = ", picked on dev" if is_main and len(trained_runs()) > 1 else ""
        systems.append(
            (
                f"Student after distillation ({epochs_label(epochs)}{mark})",
                after["metrics"],
                timed["after"] if is_main else None,
            )
        )
    systems.append(
        (
            f"Reference: untrained student, then the teacher reranks its top {depth}",
            ref["test"]["metrics"],
            timed["reference"],
        )
    )
    rows = []
    for label, m, t in systems:
        speed_cells = (
            [f"{t['queries_per_second']:.2f}", f"{t['median_ms']:.0f}"] if t else ["not timed (same model size)", ""]
        )
        rows.append([label, pct(m["ndcg@10"]), pct(m["mrr@10"]), pct(m["recall@100"]), *speed_cells])
    body = table(
        ["System", "nDCG@10 (%)", "MRR@10 (%)", "Recall@100 (%)", "Queries per second", "Median latency (ms)"],
        ["---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )
    note = (
        f"Quality is measured on all {before['metrics']['queries']} {DATASET_NAME} test queries and their human "
        f"relevance labels, retrieving from all {before['corpus_docs']:,} abstracts. Speed is one query at a time with "
        f"the corpus already encoded, the systems interleaved query by query so they share the same conditions: "
        f"{timed['before']['queries_timed']} test queries for the students and {timed['reference']['queries_timed']} "
        f"for the reference, on a laptop GPU shared with other jobs, so the ratio between rows means more than the "
        f"absolute figures. Recall@100 is the same for the untrained student and the reference because reranking only "
        f"reorders the same {depth} abstracts. Which trained student the headline reports was decided by dev "
        f"nDCG@10, not by these test figures."
    )
    return body + "\n\n" + note + repeat_note()


def repeat_note() -> str:
    """Compare with the first full run, kept in results/first_run/, as a measure of run-to-run variation."""
    first = config.RESULTS / "first_run"
    parts = []
    for run, epochs in trained_runs():
        path = first / f"after_{run}.json"
        if path.exists():
            old = json.loads(path.read_text())["test"]["metrics"]["ndcg@10"]
            new = config.read_result(f"after_{run}")["test"]["metrics"]["ndcg@10"]
            parts.append(f"{pct(old)}% against {pct(new)}% for {epochs_label(epochs)}")
    if not parts:
        return ""
    return (
        " An earlier full run of the same training, identical except that it held all activations in memory instead "
        f"of recomputing them (files in `results/first_run/`), gave test nDCG@10 of {' and '.join(parts)}, with the "
        "same seed. Treat differences of that size between rows as noise."
    )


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
    train = config.read_result(f"train_{main_run()}")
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
            f"{train['steps']} steps, batch {train['batch_size']}, {epochs_label(train['epochs'])}, "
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
    after = config.read_result(f"after_{main_run()}")["test"]
    ref = config.read_result("reference")["test"]
    timed = config.read_result("speed")["one_at_a_time"]
    ratio = timed["after"]["queries_per_second"] / timed["reference"]["queries_per_second"]
    return (
        f"On the {before['metrics']['queries']} human-labelled {DATASET_NAME} test queries, nDCG@10 went from "
        f"{pct(before['metrics']['ndcg@10'])}% before distillation to {pct(after['metrics']['ndcg@10'])}% after, "
        f"against {pct(ref['metrics']['ndcg@10'])}% for the untrained student with the teacher reranking its top 100. "
        f"The distilled student answers {timed['after']['queries_per_second']:.1f} queries per second one at a time, "
        f"about {ratio:.0f} times the {timed['reference']['queries_per_second']:.2f} queries per second of the "
        f"pipeline that runs the teacher on every search, measured side by side on the same machine."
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
    variant = epochs_label(VARIANT_EPOCHS)
    stages += [(f"Train on 100%, {variant}", f"train_{name(1.0, VARIANT_EPOCHS)}")]
    stages += [(f"Evaluate 100%, {variant}", f"after_{name(1.0, VARIANT_EPOCHS)}")]
    stages += [("Speed, interleaved", "speed")]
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
