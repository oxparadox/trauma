"""Fine-tune an English sequence classifier on counseling/trauma intents."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
    val_rows = to_split("val") or train_rows[: max(1, len(train_rows) // 10)]
    dataset = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "validation": Dataset.from_list(val_rows),
        }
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
        learning_rate=5e-5,
    )
    try:
        training_args = TrainingArguments(eval_strategy="epoch", **ta_kwargs)
    except TypeError:
        training_args = TrainingArguments(evaluation_strategy="epoch", **ta_kwargs)
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
    )
    try:
        trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    metadata = {
        "base_model": args.base_model,
        "num_labels": len(labels),
        "label_names": labels,
        "label2id": label2id,
        "max_length": args.max_length,
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "domain": "counseling_trauma_playground",
    }
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    logging.info("Saved BERT model to %s (%s labels)", args.output_dir, len(labels))


if __name__ == "__main__":
    main()
