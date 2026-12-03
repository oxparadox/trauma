# Datasets

Open corpora used by this playground. **PTSD is one domain, not the product.**

| Source field | HF id | Role | `synthetic` | `domain` | License notes |
|---|---|---|---|---|---|
| Amod | `Amod/mental_health_counseling_conversations` | Human/public counselling pairs: retrieval quality and response-selection gold | `false` | `general` | RAIL-D, gated on the Hub; ingest uses it when `HF_TOKEN` has access, otherwise the public CounselChat CSV (`nbertagnolli/counsel-chat`) of the same Q/A type |
| TIDE | `yenopoya/TIDE` | Synthetic trauma coverage and pipeline debug | `true` | `trauma` | Hub may be gated; ingest falls back to schema-compatible templates (`placeholder: true`) |
| TVT | `yenopoya/thousand-voices-trauma` | Synthetic PE-stage / state-change coverage | `true` | `trauma` | Hub may be gated; ingest falls back to PE-stage templates |

TIDE and TVT are **not** human reference. Amod (or CounselChat fallback) is the public counselling source.

DAIC-WOZ and IndieMH are out of scope (access request).

L1 labels are response strategies (`support`, `explore`, `reframe`, `coping`, `info`, `risk`, `process`).

## Commands

```bash
poetry install --with data
python scripts/datasets/ingest.py
python scripts/datasets/build_catalogs.py
python scripts/datasets/train_bert.py
```

Processed JSONL lives in `data/processed/` (train/val/test split **by dialogue/persona**, not by row). This is not a clinical product.

`ingest_stats.json` records, per source: dataset id, Hub revision SHA when available, fallback status, loader, row counts, synthetic/placeholder counts, download time, and a SHA-256 of the CounselChat CSV when that fallback is used. Compare that file with `training_metadata.json` / `bert_eval.json` before interpreting a trained model.

Independent gold turns for cascade evaluation: `data/eval/gold_turns.jsonl`. Heuristic label diagnostics: `python scripts/datasets/label_report.py`.
