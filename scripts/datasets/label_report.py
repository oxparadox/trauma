"""Class and heuristic-assignment stats for processed JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datasets.labels import infer_l1_with_reason
from scripts.datasets.schema import DialogueTurn


def _load_dir(path: Path) -> list[DialogueTurn]:
    rows: list[DialogueTurn] = []
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    for file in files:
        if file.name == "ingest_stats.json":
            continue
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(DialogueTurn.model_validate_json(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=ROOT / "data/processed",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/processed/label_report.json",
    )
    args = parser.parse_args()
    rows = _load_dir(args.labels_path)
    if not rows:
        raise SystemExit(f"No JSONL rows under {args.labels_path}")

    by_intent: Counter[str] = Counter()
    by_l1: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    by_source_l1: dict[str, Counter[str]] = defaultdict(Counter)
    by_split: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    fallback = 0

    for row in rows:
        intent = row.intent_name
        by_intent[intent] += 1
        by_l1[row.labels[0] if row.labels else "unknown"] += 1
        by_source[row.source] += 1
        by_split[row.split] += 1
        by_source_l1[row.source][row.labels[0] if row.labels else "unknown"] += 1
        _l1, reason = infer_l1_with_reason(row.user_text, row.gold_response)
        reasons[reason] += 1
        if reason == "fallback":
            fallback += 1

    report = {
        "n": len(rows),
        "fallback_l1": fallback,
        "fallback_rate": fallback / len(rows),
        "l1_assignment_reasons": dict(reasons),
        "by_split": dict(by_split),
        "by_source": dict(by_source),
        "by_l1": dict(by_l1),
        "by_source_l1": {source: dict(counts) for source, counts in by_source_l1.items()},
        "by_intent": dict(by_intent.most_common()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n", "fallback_rate", "by_l1", "by_source")}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
