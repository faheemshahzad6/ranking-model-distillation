"""Stage 4: fine-tune the student to copy the teacher's ranking with a listwise KL distillation loss.

Usage: uv run scripts/train.py --fraction 1.0   (0.25 and 0.5 give the learning curve; smaller sets are nested)
"""

import argparse
import json

from datasets import Dataset
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.util import pairwise_cos_sim

from rmd import config
from rmd.data import sample_fraction
from rmd.experiment import load_data
from rmd.loss import ListwiseKLLoss
from rmd.retrieval import QUERY_PROMPT, load_student


def build_dataset(rows: list[dict], data) -> Dataset:
    columns: dict[str, list] = {"query": [data.queries[r["query_id"]] for r in rows]}
    for j in range(config.LIST_SIZE):
        columns[f"doc_{j}"] = [data.doc_texts[r["doc_indices"][j]] for r in rows]
    columns["label"] = [r["teacher_scores"] for r in rows]
    return Dataset.from_dict(columns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()
    watch = config.Stopwatch()
    gpu = config.GpuMemoryPeak()

    data = load_data()
    rows = [json.loads(line) for line in (config.WORK / "train_lists.jsonl").read_text().splitlines()]
    keep = set(sample_fraction(sorted({r["query_id"] for r in rows}), args.fraction, config.SEED))
    rows = [r for r in rows if r["query_id"] in keep]
    dataset = build_dataset(rows, data).shuffle(seed=config.SEED)

    model = load_student(config.STUDENT)
    loss = ListwiseKLLoss(
        model,
        similarity_fct=pairwise_cos_sim,
        student_temperature=config.STUDENT_TEMPERATURE,
        teacher_temperature=config.TEACHER_TEMPERATURE,
    )
    name = config.run_name(args.fraction, args.epochs)
    out = config.WORK / "models" / name
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(config.WORK / "checkpoints" / name),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        warmup_steps=0.1,
        lr_scheduler_type="linear",
        weight_decay=0.01,
        seed=config.SEED,
        data_seed=config.SEED,
        prompts={"query": QUERY_PROMPT},
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
        # Recompute activations in the backward pass: same gradients, about 8 GB instead of about 46 GB held.
        gradient_checkpointing=True,
    )
    trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=dataset, loss=loss)
    output = trainer.train()
    model.save(str(out))

    losses = [{"step": h["step"], "loss": round(h["loss"], 5)} for h in trainer.state.log_history if "loss" in h]
    config.write_result(
        f"train_{name}",
        {
            "student": config.STUDENT,
            "teacher": config.teacher_name(),
            "fraction": args.fraction,
            "train_queries": len(keep),
            "training_lists": len(rows),
            "query_passage_pairs": len(rows) * config.LIST_SIZE,
            "epochs": args.epochs,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "student_temperature": config.STUDENT_TEMPERATURE,
            "teacher_temperature": config.TEACHER_TEMPERATURE,
            "gradient_checkpointing": True,
            "steps": output.global_step,
            "train_seconds": round(output.metrics["train_runtime"], 1),
            "loss_curve": losses,
            "peak_gpu_memory_gb": gpu.gb(),
            "peak_rss_gb": round(config.peak_rss_gb(), 2),
            "seconds": watch.seconds(),
        },
    )
    print(name, output.metrics)


if __name__ == "__main__":
    main()
