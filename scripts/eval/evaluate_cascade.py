"""Run cascade ablations against the gold set. Requires API env (OpenAI + BERT URL).

Configurations follow experiment A in the research notes:

  full     BERT + BM25 + LLM + catalog supplement
  no_llm   BERT + BM25, first BERT intent, no response auto-pick
  no_bm25  BERT + LLM, unscored intent-bucket responses
  no_bert  catalog intents + BM25 + LLM
  llm_only loaded intents, unscored responses, LLM
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datasets.metrics import intent_in_acceptable

CONFIGS = {
    "full": dict(use_bert=True, use_bm25=True, use_llm=True, supplement_non_bert_intents=True),
    "no_llm": dict(use_bert=True, use_bm25=True, use_llm=False, supplement_non_bert_intents=False),
    "no_bm25": dict(use_bert=True, use_bm25=False, use_llm=True, supplement_non_bert_intents=True),
    "no_bert": dict(use_bert=False, use_bm25=True, use_llm=True, supplement_non_bert_intents=True),
    "llm_only": dict(use_bert=False, use_bm25=False, use_llm=True, supplement_non_bert_intents=True),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold-path",
        type=Path,
        default=ROOT / "data/eval/gold_turns.jsonl",
    )
    parser.add_argument("--configs", nargs="+", default=["full"])
    parser.add_argument("--top-k-intents", type=int, default=7)
    parser.add_argument("--top-k-responses", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/eval/last_cascade_eval.json",
    )
    args = parser.parse_args()

    from app.classifier import ClassifyOptions, classify

    gold = []
    with args.gold_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                gold.append(json.loads(line))

    results: dict = {"n": len(gold), "runs": {}}
    for name in args.configs:
        if name not in CONFIGS:
            raise SystemExit(f"Unknown config {name}. Choose from {list(CONFIGS)}")
        options = ClassifyOptions(
            **CONFIGS[name],
            top_k_intents=args.top_k_intents,
            top_k_responses=args.top_k_responses,
        )
        rows = []
        latencies = []
        intent_hits = 0
        acceptable_hits = 0
        nomatch = 0
        null_response = 0
        zero_match_chosen = 0
        for item in gold:
            t0 = time.monotonic()
            result = classify(item["user_text"], options)
            latencies.append(time.monotonic() - t0)
            ranked = result.ranked_responses or []
            chosen = next((r for r in ranked if r.id == result.chosen_response_id), None)
            if result.intent_name == "noMatch":
                nomatch += 1
            if result.chosen_response_id is None:
                null_response += 1
            elif chosen is not None and not chosen.retrieval_match:
                zero_match_chosen += 1
            if result.intent_name == item["gold_intent_name"]:
                intent_hits += 1
            if intent_in_acceptable(
                result.intent_name,
                item["gold_intent_name"],
                item.get("acceptable_intents"),
            ):
                acceptable_hits += 1
            rows.append(
                {
                    "id": item["id"],
                    "pred_intent": result.intent_name,
                    "gold_intent": item["gold_intent_name"],
                    "classification_source": result.classification_source,
                    "no_match_reason": result.no_match_reason,
                    "response_selection_source": result.response_selection_source,
                    "chosen_response_id": result.chosen_response_id,
                    "selection_score": result.selection_score,
                    "n_responses": len(ranked),
                    "n_zero_bm25": sum(1 for r in ranked if not r.retrieval_match),
                }
            )
        n = len(gold) or 1
        results["runs"][name] = {
            "intent_accuracy": intent_hits / n,
            "acceptable_intent_accuracy": acceptable_hits / n,
            "nomatch_rate": nomatch / n,
            "null_response_rate": null_response / n,
            "zero_bm25_chosen_rate": zero_match_chosen / n,
            "mean_latency_s": sum(latencies) / n,
            "items": rows,
        }

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary = {
        name: {k: v[k] for k in v if k != "items"}
        for name, v in results["runs"].items()
    }
    print(json.dumps({"n": results["n"], "runs": summary}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
