"""Train a context-window intent classifier and report stratified test metrics.

Run the same script with --field current_text, history_1, history_3, or history_all.
Use identical train/validation/test examples for a controlled ablation.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datasets.metrics import classification_summary


def load_examples(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                row["_line"] = line_no
                rows.append(row)
    return rows


def summarize_subset(rows: list[dict], logits, label_names: list[str]) -> dict:
    import numpy as np

    if not rows:
        return {"n": 0}
    order = np.argsort(-np.asarray(logits), axis=-1)
    gold = [row["label"] for row in rows]
    ranked = [[label_names[int(index)] for index in item] for item in order]
    pred = [item[0] for item in ranked]
    return classification_summary(gold, pred, ranked, ks=(1, 3, 5, 7))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=ROOT / "data/processed/context_examples.jsonl")
    parser.add_argument("--field", choices=("current_text", "history_1", "history_3", "history_all"), default="history_3")
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    import numpy as np

    rows = load_examples(args.examples)
    splits = {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}
    if not splits["train"] or not splits["val"] or not splits["test"]:
        raise ValueError("Context experiment requires non-empty train, val, and test splits.")
    labels = sorted({row["label"] for row in splits["train"]})
    label_set = set(labels)
    for split, items in splits.items():
        unknown = sorted({row["label"] for row in items} - label_set)
        if unknown:
            raise ValueError(f"Labels in {split} absent from train: {unknown}")

    label2id = {name: index for index, name in enumerate(labels)}
    id2label = {index: name for name, index in label2id.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    # Preserve the current user message at the end of long serialized histories.
    tokenizer.truncation_side = "left"

    def make_dataset(items: list[dict]) -> Dataset:
        payload = {
            "text": [row[args.field] for row in items],
            "label": [label2id[row["label"]] for row in items],
        }
        dataset = Dataset.from_dict(payload)

        def tokenize(batch):
            return tokenizer(
                batch["text"],
                truncation=True,
                padding="max_length",
                max_length=args.max_length,
            )

        dataset = dataset.map(tokenize, batched=True)
        dataset = dataset.remove_columns(["text"])
        dataset.set_format("torch")
        return dataset

    train_ds = make_dataset(splits["train"])
    val_ds = make_dataset(splits["val"])
    test_ds = make_dataset(splits["test"])
    output_dir = args.output_dir or (ROOT / "services/bert-classifier/context-model" / args.field)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_kwargs = dict(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        save_strategy="no",
        logging_steps=50,
        seed=args.seed,
        report_to=[],
        learning_rate=args.learning_rate,
    )
    try:
        training_args = TrainingArguments(eval_strategy="epoch", **training_kwargs)
    except TypeError:
        training_args = TrainingArguments(evaluation_strategy="epoch", **training_kwargs)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred):
        logits, gold_ids = eval_pred
        gold_ids = np.asarray(gold_ids)
        order = np.argsort(-np.asarray(logits), axis=-1)
        y_true = [id2label[int(index)] for index in gold_ids]
        ranked = [[id2label[int(index)] for index in item] for item in order]
        y_pred = [item[0] for item in ranked]
        summary = classification_summary(y_true, y_pred, ranked)
        return {
            "accuracy": summary["accuracy"],
            "macro_f1": summary["macro_f1"],
            "weighted_f1": summary["weighted_f1"],
            "mrr": summary["mrr"],
            **summary["recall_at_k"],
        }

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    try:
        trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    prediction = trainer.predict(test_ds)
    logits = prediction.predictions
    overall = summarize_subset(splits["test"], logits, labels)
    history_indices = [i for i, row in enumerate(splits["test"]) if row["has_history"]]
    history_rows = [splits["test"][i] for i in history_indices]
    history_logits = np.asarray(logits)[history_indices] if history_indices else []
    with_history = summarize_subset(history_rows, history_logits, labels)

    result = {
        "field": args.field,
        "n_train": len(splits["train"]),
        "n_validation": len(splits["val"]),
        "n_test": len(splits["test"]),
        "n_test_with_history": len(history_rows),
        "test": overall,
        "test_with_history": with_history,
        "test_by_source": {
            source: summarize_subset(
                [row for row in splits["test"] if row.get("source") == source],
                np.asarray(logits)[[i for i, row in enumerate(splits["test"]) if row.get("source") == source]],
                labels,
            )
            for source in sorted({row.get("source") for row in splits["test"]})
        },
        "metadata": {
            "base_model": args.base_model,
            "max_length": args.max_length,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "labels": labels,
        },
    }
    (output_dir / "context_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "training_metadata.json").write_text(json.dumps(result["metadata"] | {"field": args.field}, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("test_by_source", "metadata")}, indent=2))


if __name__ == "__main__":
    main()
