"""Score BERT (optional) and BM25 against the independent gold set.

Does not call the LLM. Use this as the first experimental baseline before
cascade ablations that require OpenAI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datasets.metrics import classification_summary, intent_in_acceptable


def _load_gold(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _bert_rankings(model_dir: Path, texts: list[str], top_k: int) -> list[list[str]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    ranked: list[list[str]] = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=128,
                return_tensors="pt",
            )
            logits = model(**inputs).logits[0]
            order = torch.argsort(logits, descending=True).tolist()
            ranked.append([id2label[i] for i in order[: max(top_k, 10)]])
    return ranked


def _bm25_stats(texts: list[str], gold_intents: list[str], responses_path: Path, top_k: int) -> dict:
    from app.responses import ResponseIndex, ResponseRecord

    payload = json.loads(responses_path.read_text(encoding="utf-8"))
    records = [ResponseRecord(**item) for item in payload.get("responses", [])]
    index = ResponseIndex(records)
    gold_in_pool = 0
    zero_score_chosen_slot = 0
    n_candidates = 0
    n_zero = 0
    for text, intent in zip(texts, gold_intents):
        l1 = intent.split("_", 1)[0] if "_" in intent else intent
        retrieved = index.retrieve(text, intent_name=intent, l1=l1, top_k=top_k)
        n_candidates += len(retrieved)
        n_zero += sum(1 for _record, score in retrieved if score <= 0)
        ids_intents = {record.intent_name for record, _score in retrieved}
        if intent in ids_intents:
            gold_in_pool += 1
        if retrieved and retrieved[0][1] <= 0:
            zero_score_chosen_slot += 1
    n = len(texts) or 1
    return {
        "n": len(texts),
        "gold_intent_in_bm25_pool": gold_in_pool / n,
        "mean_candidates": n_candidates / n,
        "zero_score_candidate_rate": n_zero / n_candidates if n_candidates else 0.0,
        "top1_zero_score_rate": zero_score_chosen_slot / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold-path",
        type=Path,
        default=ROOT / "data/eval/gold_turns.jsonl",
    )
    parser.add_argument(
        "--bert-model-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--responses-path",
        type=Path,
        default=ROOT / "app/data/responses.json",
    )
    parser.add_argument("--top-k-intents", type=int, default=7)
    parser.add_argument("--top-k-responses", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/eval/last_gold_eval.json",
    )
    args = parser.parse_args()

    gold = _load_gold(args.gold_path)
    texts = [row["user_text"] for row in gold]
    y_true = [row["gold_intent_name"] for row in gold]
    payload: dict = {
        "n": len(gold),
        "annotators": sorted({row.get("annotator", "unknown") for row in gold}),
        "note": "Seed labels until annotator != seed. acceptable_intents is the multi-label view.",
    }

    if args.bert_model_dir and args.bert_model_dir.exists():
        ranked = _bert_rankings(args.bert_model_dir, texts, args.top_k_intents)
        y_pred = [row[0] if row else "noMatch" for row in ranked]
        strict = classification_summary(y_true, y_pred, ranked, ks=(1, 3, 5, 7, 10))
        relaxed_hits = [
            intent_in_acceptable(pred, true, row.get("acceptable_intents"))
            for pred, true, row in zip(y_pred, y_true, gold)
        ]
        payload["bert"] = {
            "strict": strict,
            "acceptable_accuracy": sum(relaxed_hits) / len(relaxed_hits),
        }
    else:
        payload["bert"] = {
            "skipped": True,
            "reason": "Pass --bert-model-dir after training.",
        }

    if args.responses_path.exists():
        payload["bm25"] = _bm25_stats(
            texts, y_true, args.responses_path, args.top_k_responses
        )
    else:
        payload["bm25"] = {"skipped": True, "reason": f"Missing {args.responses_path}"}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2)[:4000])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
