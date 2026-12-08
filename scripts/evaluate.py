"""Stage 5: measure a trained student exactly as the untrained one was measured.

Usage: uv run scripts/evaluate.py --fraction 1.0
"""

import argparse

from rmd import config
from rmd.experiment import evaluate_student, load_data, load_splits
from rmd.retrieval import load_student


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()
    watch = config.Stopwatch()
    name = config.run_name(args.fraction, args.epochs)

    data = load_data()
    splits = load_splits()
    model = load_student(str(config.WORK / "models" / name))
    result = {"model": name, "fraction": args.fraction, "epochs": args.epochs}
    corpus = None
    for split in ("dev", "test"):
        measured = evaluate_student(model, data, splits[split], data.qrels[split], corpus=corpus)
        corpus = measured["_corpus"]
        result[split] = {k: v for k, v in measured.items() if not k.startswith("_")}
    result["seconds"] = watch.seconds()
    config.write_result(f"after_{name}", result)
    print(name, "dev", result["dev"]["metrics"], "test", result["test"]["metrics"])


if __name__ == "__main__":
    main()
