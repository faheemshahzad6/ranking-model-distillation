"""Stage 1: download SciFact, fix the query splits, and record their sizes."""

import json

from rmd import config
from rmd.experiment import SMOKE, load_data, make_splits, splits_path


def main() -> None:
    watch = config.Stopwatch()
    data = load_data()
    splits = make_splits(data)
    config.WORK.mkdir(parents=True, exist_ok=True)
    splits_path().write_text(json.dumps(splits))
    test_labels = sum(len(data.qrels["test"][q]) for q in splits["test"])
    config.write_result(
        "data",
        {
            "dataset": "SciFact (BeIR/scifact, BeIR/scifact-qrels)",
            "smoke": SMOKE,
            "corpus_passages": len(data.doc_ids),
            "train_queries": len(splits["train"]),
            "train_queries_dropped_for_overlap": splits["train_dropped_for_overlap"],
            "dev_queries": len(splits["dev"]),
            "test_queries": len(splits["test"]),
            "test_relevance_labels": test_labels,
            "train_labels_used": False,
            "seconds": watch.seconds(),
        },
    )
    print(config.read_result("data"))


if __name__ == "__main__":
    main()
