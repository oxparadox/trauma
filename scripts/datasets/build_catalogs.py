"""Build intents.json, glossary.json, and the therapist response index."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datasets.labels import L1_DESCRIPTIONS, L2_DESCRIPTIONS
from scripts.datasets.schema import ID_PREFIX, SOURCE_DISPLAY, DialogueTurn

RESPONSE_PROVENANCE = {
    "Amod": {
        "synthetic": False,
        "domain": "general",
        "role": "human/public counselling reference: retrieval quality and response-selection gold",
    },
    "TIDE": {
        "synthetic": True,
        "domain": "trauma",
        "role": "synthetic trauma coverage for pipeline and domain experiments",
    },
    "TVT": {
        "synthetic": True,
        "domain": "trauma",
        "role": "synthetic PE-stage coverage; not a human reference",
    },
}

MIN_EXAMPLES = 8
MAX_EXAMPLES = 80
MAX_RESPONSES_PER_INTENT = 40


def _load_jsonl(path: Path) -> list[DialogueTurn]:
    rows: list[DialogueTurn] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(DialogueTurn.model_validate_json(line))
    return rows


def _intent_description(l1: str, l2: str) -> str:
    return (
        f"Response strategy: {L1_DESCRIPTIONS.get(l1, l1)} "
        f"Topic: {L2_DESCRIPTIONS.get(l2, l2)}"
    )


def build_intents(rows: list[DialogueTurn]) -> list[dict]:
    grouped: dict[str, dict] = {}
    for row in rows:
        if row.split != "train":
            continue
        name = row.intent_name
        bucket = grouped.setdefault(
            name,
            {"name": name, "l1": row.labels[0], "l2": row.labels[1], "examples": []},
        )
        if row.user_text not in bucket["examples"]:
            bucket["examples"].append(row.user_text)

    intents = []
    for name, bucket in sorted(grouped.items()):
        examples = bucket["examples"]
        if len(examples) < MIN_EXAMPLES:
            continue
        intents.append(
            {
                "name": name,
                "description": _intent_description(bucket["l1"], bucket["l2"]),
                "examples": examples[:MAX_EXAMPLES],
            }
        )
    return intents


def build_responses(
    rows: list[DialogueTurn],
    allowed_intents: set[str],
) -> list[dict]:
    per_intent: dict[str, int] = defaultdict(int)
    synthetic_per_intent: dict[str, int] = defaultdict(int)
    seq: dict[str, int] = defaultdict(int)
    items: list[dict] = []
    ordered = sorted(
        rows,
        key=lambda row: (0 if row.source == "amod" else 1, row.dialogue_id, row.turn_id),
    )
    for row in ordered:
        if row.split != "train":
            continue
        intent = row.intent_name
        if intent not in allowed_intents:
            continue
        if row.source == "amod":
            if per_intent[intent] >= MAX_RESPONSES_PER_INTENT:
                continue
        else:
            if synthetic_per_intent[intent] >= 12:
                continue
        prefix = ID_PREFIX.get(row.source, row.source)
        seq[prefix] += 1
        display_source = SOURCE_DISPLAY.get(row.source, row.source)
        domain = "trauma" if row.domain == "trauma" or row.source in {"tide", "tvt"} else "general"
        synthetic = bool(row.synthetic or row.source in {"tide", "tvt"})
        items.append(
            {
                "id": f"{prefix}_{seq[prefix]:05d}",
                "text": row.gold_response,
                "source": display_source,
                "synthetic": synthetic,
                "domain": domain,
                "intent_name": intent,
                "l1": row.labels[0],
                "l2": row.labels[1],
                "therapy_stage": row.therapy_stage,
            }
        )
        if row.source == "amod":
            per_intent[intent] += 1
        else:
            synthetic_per_intent[intent] += 1
    return items


def build_lookup(responses: list[dict]) -> dict:
    by_intent: dict[str, list[str]] = defaultdict(list)
    by_l1: dict[str, list[str]] = defaultdict(list)
    for item in responses:
        by_intent[item["intent_name"]].append(item["id"])
        by_l1[item["l1"]].append(item["id"])
    return {"by_intent": dict(by_intent), "by_l1": dict(by_l1)}


def build_glossary() -> list[dict]:
    return [
        {
            "definition": "PTSD — post-traumatic stress; used as a domain tag, not the whole product.",
            "synonyms": ["ptsd", "post-traumatic", "trauma disorder"],
        },
        {
            "definition": "Prolonged Exposure (PE) — staged trauma therapy; TVT dialogues follow PE phases.",
            "synonyms": ["prolonged exposure", "pe therapy", "imaginal exposure"],
        },
        {
            "definition": "SUDS — subjective units of distress, often monitored during exposure.",
            "synonyms": ["suds", "distress rating", "subjective units"],
        },
        {
            "definition": "Grounding — present-moment coping skill (breath, senses, safe place).",
            "synonyms": ["grounding", "5-4-3-2-1", "safe place", "body scan"],
        },
        {
            "definition": "Support strategy — empathic validation without a new skill or reframe.",
            "synonyms": ["validation", "empathy", "i hear you"],
        },
        {
            "definition": "Explore strategy — questions that gather affect or context.",
            "synonyms": ["tell me more", "what was that like"],
        },
        {
            "definition": "Coping strategy — a concrete skill or behavioral next step.",
            "synonyms": ["coping skill", "technique", "try this"],
        },
        {
            "definition": "Risk — safety / crisis classification only; not clinical advice.",
            "synonyms": ["suicide", "self-harm", "crisis", "hotline"],
        },
    ]


def run(processed_dir: Path, app_data_dir: Path) -> dict:
    rows: list[DialogueTurn] = []
    for split in ("train", "val", "test"):
        path = processed_dir / f"{split}.jsonl"
        if path.exists():
            rows.extend(_load_jsonl(path))
    if not rows:
        raise FileNotFoundError(f"No processed JSONL in {processed_dir}")

    intents = build_intents(rows)
    allowed = {item["name"] for item in intents}
    responses = build_responses(rows, allowed)
    lookup = build_lookup(responses)
    glossary = build_glossary()

    app_data_dir.mkdir(parents=True, exist_ok=True)
    (app_data_dir / "intents.json").write_text(
        json.dumps(intents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (app_data_dir / "glossary.json").write_text(
        json.dumps(glossary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (app_data_dir / "responses.json").write_text(
        json.dumps(
            {"provenance": RESPONSE_PROVENANCE, "responses": responses},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (app_data_dir / "lookup.json").write_text(
        json.dumps(lookup, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    label_rows = [
        {
            "text": row.user_text,
            "label": row.intent_name,
            "split": row.split,
            "source": row.source,
            "domain": row.domain,
        }
        for row in rows
        if row.intent_name in allowed
    ]
    (processed_dir / "bert_labels.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in label_rows) + "\n",
        encoding="utf-8",
    )

    stats = {
        "turns": len(rows),
        "intents": len(intents),
        "responses": len(responses),
        "bert_rows": len(label_rows),
    }
    (processed_dir / "catalog_stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--app-data-dir", type=Path, default=ROOT / "app/data")
    args = parser.parse_args()
    stats = run(args.processed_dir, args.app_data_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
