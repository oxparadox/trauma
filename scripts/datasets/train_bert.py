"""Fine-tune an English sequence classifier on counseling/trauma intents."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=ROOT / "data/processed/bert_labels.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "services/bert-classifier/model",
    )
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from datasets import Dataset, DatasetDict
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    rows = []
    with args.labels_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise FileNotFoundError(f"No BERT rows in {args.labels_path}")

    labels = sorted({row["label"] for row in rows})
    label2id = {name: index for index, name in enumerate(labels)}
    id2label = {index: name for name, index in label2id.items()}

    def to_split(name: str) -> list[dict]:
        return [
            {"text": row["text"], "label": label2id[row["label"]]}
            for row in rows
            if row["split"] == name
        ]

    train_rows = to_split("train")
    val_from_split = to_split("val")
    val_is_train_prefix = not bool(val_from_split)
    val_rows = val_from_split or train_rows[: max(1, len(train_rows) // 10)]
    test_rows = to_split("test")
    splits = {
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
    }
    if test_rows:
        splits["test"] = Dataset.from_list(test_rows)
    dataset = DatasetDict(splits)
    if val_is_train_prefix:
        logging.warning(
            "No val split in labels; using first 10%% of train. "
            "These numbers are not an independent generalization estimate."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
        )

    tokenized = dataset.map(tokenize, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format("torch")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ta_kwargs = dict(
        output_dir=str(args.output_dir / "checkpoints"),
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
        training_args = TrainingArguments(eval_strategy="epoch", **ta_kwargs)
    except TypeError:
        training_args = TrainingArguments(evaluation_strategy="epoch", **ta_kwargs)
    def compute_metrics(eval_pred) -> dict:
        logits, gold_ids = eval_pred
        import numpy as np

        gold_ids = np.asarray(gold_ids)
        logits = np.asarray(logits)
        pred_ids = logits.argmax(axis=-1)
        order = np.argsort(-logits, axis=-1)
        y_true = [id2label[int(i)] for i in gold_ids]
        y_pred = [id2label[int(i)] for i in pred_ids]
        ranked = [[id2label[int(i)] for i in row] for row in order]
        summary = classification_summary(y_true, y_pred, ranked)
        metrics = {
            "accuracy": summary["accuracy"],
            "macro_f1": summary["macro_f1"],
            "weighted_f1": summary["weighted_f1"],
            "mrr": summary["mrr"],
        }
        metrics.update(summary["recall_at_k"])
        return metrics

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
    )
    try:
        trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    def eval_split(name: str) -> dict | None:
        if name not in tokenized:
            return None
        metrics = trainer.evaluate(tokenized[name])
        predictions = trainer.predict(tokenized[name])
        import numpy as np

        gold_ids = np.asarray(predictions.label_ids)
        logits = np.asarray(predictions.predictions)
        pred_ids = logits.argmax(axis=-1)
        order = np.argsort(-logits, axis=-1)
        y_true = [id2label[int(i)] for i in gold_ids]
        y_pred = [id2label[int(i)] for i in pred_ids]
        ranked = [[id2label[int(i)] for i in row] for row in order]
        summary = classification_summary(y_true, y_pred, ranked)
        summary["trainer_metrics"] = {
            key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))
        }
        return summary

    eval_payload = {
        "validation": eval_split("validation"),
        "test": eval_split("test"),
        "val_is_train_prefix": val_is_train_prefix,
        "independent_test": bool(test_rows),
    }
    (args.output_dir / "bert_eval.json").write_text(
        json.dumps(eval_payload, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "base_model": args.base_model,
        "num_labels": len(labels),
        "label_names": labels,
        "label2id": label2id,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "test_size": len(test_rows),
        "val_is_train_prefix": val_is_train_prefix,
        "domain": "counseling_trauma_playground",
    }
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    logging.info("Saved BERT model to %s (%s labels)", args.output_dir, len(labels))
    if eval_payload["test"]:
        logging.info(
            "Test accuracy=%.3f macro_f1=%.3f recall@7=%.3f",
            eval_payload["test"]["accuracy"],
            eval_payload["test"]["macro_f1"],
            eval_payload["test"]["recall_at_k"]["recall@7"],
        )


if __name__ == "__main__":
    main()
