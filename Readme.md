# counseling-dialogue playground

BERT classification → BM25 response retrieval → LLM reranker.

Public mental-health and trauma corpora. **PTSD is one domain, not the product.** This is research routing for next-turn strategy selection, not a clinical service.

Datasets and licenses: [data/DATASETS.md](data/DATASETS.md). Pipeline narrative: [intent-classification-pipeline.md](intent-classification-pipeline.md).

## Data provenance

Each reply in `app/data/responses.json` carries `source`, `synthetic`, and `domain` so human reference and synthetic coverage stay separable:

| Source | `synthetic` | `domain` | Use in experiments |
|---|---|---|---|
| **Amod** | `false` | `general` | Retrieval quality; human/public counselling gold |
| **TIDE** | `true` | `trauma` | Domain coverage; pipeline debug |
| **TVT** | `true` | `trauma` | PE therapy-stage coverage |

Do not treat TIDE/TVT as human reference. File-level `provenance` in `responses.json` repeats this.

## Pipeline

```text
                         user text
                            │
                            ▼
                    ┌───────────────┐
                    │     BERT      │
                    │ intent space  │
                    └───────┬───────┘
                            │ top-k
                            ▼
                    ┌───────────────┐
                    │     BM25      │
                    │ response text │
                    └───────┬───────┘
                            │ top-k
                            ▼
                    ┌───────────────┐
                    │      LLM      │
                    │    reranker   │
                    └───────┬───────┘
                            │
                    intent + response
```

1. **BERT classification** — top-k strategy/topic intents (`POST {BERT_SERVICE_URL}/classify`).
2. **Response retrieval** — BM25 over candidate therapist responses in `app/data/responses.json`.
3. **LLM reranking** — `intent_name` (`strategy_topic` or `noMatch`) plus `chosen_response_id`.

BERT is classification over intent space. Retrieval is the BM25 step over response text.

If BERT is not configured the process does not start. If BERT is down or returns no known candidates → `noMatch`.

Intent names: `{l1}_{l2}` where L1 is a response strategy (`support`, `explore`, `reframe`, `coping`, `info`, `risk`, `process`) and L2 is a topic (`anxiety`, `trauma`, `general`, …). Trauma is `domain=trauma` and optional PE `therapy_stage` on replies, not a separate product taxonomy.

Component knobs for ablations:

```text
BERT top-k = 1 / 3 / 5 / 7 / 10     (TOP_K_INTENTS)
BM25 top-k = 3 / 5 / 10             (TOP_K_RESPONSES)
LLM reranker = yes / no
```

## Environment

Template: **`env.sample`**. Required: `OPENAI_API_KEY`, `OPENAI_MODEL`, `BERT_SERVICE_URL`.

| Variable | Default | Role |
|---|---|---|
| `TOP_K_INTENTS` | `7` | BERT classification shortlist |
| `TOP_K_RESPONSES` | `5` | BM25 response candidates |
| `SELECTION_LOW_THRESHOLD` | `6` | `low_confidence` if `selection_score` is below this (0–10) |
| `RESPONSES_JSON_PATH` | `app/data/responses.json` | Response index |

`selection_score` is the reranker’s self-score, not a calibrated probability. `low_confidence` is an operational flag for review (`selection_score < SELECTION_LOW_THRESHOLD`). Use the name confidence only after calibration on a labeled set.

## Rebuild catalogs and BERT

```bash
poetry install --with data
python scripts/datasets/ingest.py
python scripts/datasets/build_catalogs.py
python scripts/datasets/train_bert.py
```

Writes `app/data/intents.json`, `glossary.json`, `responses.json`, `lookup.json`, and English DistilBERT weights under `services/bert-classifier/model/`. Training also writes `bert_eval.json` (accuracy, macro-F1, Recall@k, confusion matrix) on val and, when present, the held-out test split.

```bash
python scripts/datasets/label_report.py
python scripts/eval/evaluate_gold.py --bert-model-dir services/bert-classifier/model
# full cascade / ablations (needs .env with OpenAI + BERT)
python scripts/eval/evaluate_cascade.py --configs full no_llm no_bm25 no_bert llm_only
```

`data/eval/gold_turns.jsonl` is a seed set (`annotator=seed`) until reviewed. `chosen_response_id` stays null when the reranker does not pick a reply; the API no longer substitutes the first BM25 hit. Ranked responses include `retrieval_match` (false when BM25 score is 0).

## Local run

```bash
cp env.sample .env
# set OPENAI_API_KEY, OPENAI_MODEL
poetry install
./launch.sh
```

```bash
curl -s http://localhost:8501/ready
curl -s -X POST http://localhost:8501/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"I keep having flashbacks and I cannot sleep"}'
```

BERT image (build context = repo root):

```bash
docker build -f services/bert-classifier/Dockerfile -t chatbot-bert:local .
docker run --rm -p 8080:8080 chatbot-bert:local
```

`.env`: `BERT_SERVICE_URL=http://localhost:8080`

## API

`POST /classify` body: `{"text": "..."}`.

Response includes `intent_name`, `taxonomy` (`l1` strategy, `l2` topic), `ranked_responses` (each with `source`, `synthetic`, `domain`), `chosen_response_id`, `core_query`, `selection_score`, `low_confidence`.

See `openapi.yaml`.
