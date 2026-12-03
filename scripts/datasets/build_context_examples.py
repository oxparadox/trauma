"""Build leakage-checked dialogue-context examples for next-turn strategy prediction.

Each row predicts the strategy of the response to the current user message.
Only earlier user/assistant pairs and the current user message enter model input.
The current gold_response is never serialized into the model input.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_rows(processed_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for split in ("train", "val", "test"):
        path = processed_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    row = json.loads(line)
                    row["_split_file"] = split
                    row["_line"] = line_no
                    rows.append(row)
    return rows


def validate_dialogue_splits(rows: list[dict]) -> None:
    split_by_dialogue: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split_by_dialogue[row["dialogue_id"]].add(row["split"])
    leaked = {
        dialogue: sorted(splits)
        for dialogue, splits in split_by_dialogue.items()
        if len(splits) > 1
    }
    if leaked:
        examples = list(leaked.items())[:10]
        raise ValueError(
            "Dialogue leakage: dialogue_id occurs in multiple splits. "
            f"Examples: {examples}"
        )


def build_examples(rows: list[dict]) -> list[dict]:
    validate_dialogue_splits(rows)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["dialogue_id"]].append(row)

    output: list[dict] = []
    skipped_placeholders = 0
    for dialogue_id, dialogue in grouped.items():
        ordered = sorted(dialogue, key=lambda row: (int(row["turn_id"]), row["_line"]))
        seen_turns: set[int] = set()
        for index, row in enumerate(ordered):
            if row.get("extra", {}).get("placeholder", False):
                skipped_placeholders += 1
                continue
            turn_id = int(row["turn_id"])
            if turn_id in seen_turns:
                raise ValueError(
                    f"Duplicate turn_id={turn_id} in dialogue_id={dialogue_id}"
                )
            seen_turns.add(turn_id)
            previous = ordered[:index]
            # Keep only records that are strictly earlier in the dialogue.
            previous = [item for item in previous if int(item["turn_id"]) < turn_id]

            def serialize(history: list[dict]) -> str:
                parts: list[str] = []
                for item in history:
                    parts.append(f"[USER] {item['user_text']}")
                    parts.append(f"[ASSISTANT] {item['gold_response']}")
                parts.append(f"[CURRENT_USER] {row['user_text']}")
                return "\n".join(parts)

            history_1 = serialize(previous[-1:])
            history_3 = serialize(previous[-3:])
            history_all = serialize(previous)
            # The serializer always includes the current user turn, even at turn 0.
            output.append(
                {
                    "id": f"{dialogue_id}:{turn_id}",
                    "dialogue_id": dialogue_id,
                    "turn_id": turn_id,
                    "split": row["split"],
                    "source": row.get("source"),
                    "synthetic": bool(row.get("synthetic", False)),
                    "placeholder": bool(row.get("extra", {}).get("placeholder", False)),
                    "domain": row.get("domain"),
                    "current_text": row["user_text"],
                    "history_1": history_1,
                    "history_3": history_3,
                    "history_all": history_all,
                    "has_history": bool(previous),
                    "label": row["labels"][0] + "_" + row["labels"][1]
                    if len(row.get("labels", [])) >= 2
                    else (row.get("labels") or ["support_general"])[0],
                }
            )
    return sorted(output, key=lambda item: (item["split"], item["dialogue_id"], item["turn_id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/processed/context_examples.jsonl",
    )
    args = parser.parse_args()
    rows = load_rows(args.processed_dir)
    if not rows:
        raise FileNotFoundError(f"No processed split files in {args.processed_dir}")
    examples = build_examples(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in examples:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    counts = {
        split: sum(item["split"] == split for item in examples)
        for split in ("train", "val", "test")
    }
    history_counts = {
        split: sum(item["split"] == split and item["has_history"] for item in examples)
        for split in ("train", "val", "test")
    }
    print(json.dumps({"rows": len(examples), "splits": counts, "with_history": history_counts}, indent=2))


if __name__ == "__main__":
    main()
