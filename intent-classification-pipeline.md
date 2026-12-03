# Next-turn routing (research playground)

The user sends a counseling-style message. The system returns:

- an intent `strategy_topic` from `app/data/intents.json`, or `noMatch`;
- a shortlist of therapist replies from public corpora;
- the reranker’s chosen reply id.

This is not a clinical product. **PTSD is one domain, not the product.** Amod is public counselling Q/A (`synthetic=false`, `domain=general`). TIDE and Thousand Voices of Trauma (TVT) are synthetic trauma dialogues (`synthetic=true`, `domain=trauma`).

Processing has three steps. The bot calls `chatbot-llm` (`POST /classify`). BERT is a separate **classifier**. BM25 retrieval and the LLM reranker run inside `chatbot-llm`.

**chatbot-llm is not the LLM.** It is the routing service. The LLM reranker is one OpenAI call inside it.

## 1. BERT classification — intent space

English DistilBERT returns top-k `strategy_topic` labels. That shortlist is not the final answer.

If BERT is down or the shortlist is empty → `intent_name: noMatch`, no reranker call.

## 2. BM25 retrieval — response text

For the shortlisted intents, BM25 retrieves candidate replies. Each candidate keeps `source` / `synthetic` / `domain` so Amod gold is not mixed with synthetic TIDE/TVT as if they were the same reference.

## 3. LLM reranking — intent + response

The prompt contains the user message, BERT intents, extra catalog intents not in BERT, a glossary, and retrieved replies. The model returns `intent_name` or `noMatch`, `chosen_response_id`, and `selection_score` (0–10 self-score, not a calibrated probability). `low_confidence` is true when that score is below `SELECTION_LOW_THRESHOLD`.

`taxonomy` in the API is `l1` (strategy) and `l2` (topic) parsed from the intent name.

## Result

| Step | Who | Space | Result |
|---|---|---|---|
| 1 | chatbot-bert | intents | top-k strategy/topic labels |
| 2 | BM25 | response text | candidate therapist replies |
| 3 | OpenAI reranker | both | final intent + chosen reply |

Technical settings: [Readme.md](Readme.md). Data: [data/DATASETS.md](data/DATASETS.md).
