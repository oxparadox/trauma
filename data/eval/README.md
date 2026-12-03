# Gold evaluation set

Independent of heuristic labels in `labels.py`. BERT training still uses those heuristics; this set is the first human-reviewable reference for cascade experiments.

Each row is one user turn. `gold_intent_name` is the primary label. `acceptable_intents` lists other strategy/topic names that remain reasonable for that turn. That split exists because L1 is a next-response strategy, not a unique function of the user text.

`annotator` is `seed` until a person reviews the row. Do not treat seed labels as clinical gold.

```bash
python scripts/eval/evaluate_gold.py --bert-model-dir services/bert-classifier/model
python scripts/datasets/label_report.py --labels-path data/processed
```
