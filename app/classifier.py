import json
import logging
import openai
from dataclasses import dataclass, field
from typing import Optional

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed
from pydantic import BaseModel, Field
from openai.types.chat import ChatCompletionMessageParam

import time as _time

from app.config import config
from app.models.errors import OpenAIResponseError, OpenAIAPIError, OpenAITimeoutError
from app.models.models import (
    GlossaryModel,
    IntentModel,
    RankedResponseModel,
    TaxonomyInfo,
)
from app.metrics import (
    bert_duration,
    classification_source_total,
    reranker_duration,
    nomatch_total,
    openai_errors_total,
    low_confidence_total,
)
from app.bert_client import bert_client
from app.bert_labels import DEFAULT_BERT_LABELS_PATH, load_bert_label_names, non_bert_intents
from app.responses import ResponseRecord, load_response_index

logger = logging.getLogger(__name__)

client = openai.OpenAI(
    api_key=config.OPENAI_API_KEY,
    timeout=config.OPENAI_TIMEOUT,
    max_retries=2,
)


class IntentResponse(BaseModel):
    core_query: str = Field(
        description="1-2 sentence core of the user message without extra detail"
    )
    intent_name: str = Field(
        description="Intent name from the candidate list, or noMatch"
    )
    selection_score: float = Field(
        ge=0,
        le=10,
        description="Reranker self-score for this selection (0-10), not a calibrated probability",
    )
    chosen_intent_in_candidate_list: bool = Field(
        description="True if the chosen intent is in the candidate list (or noMatch)",
    )
    chosen_response_id: Optional[str] = Field(
        default=None,
        description="Id of the best therapist-response candidate, or null",
    )


@dataclass
class ClassifyOptions:
    """Ablation knobs. API serving uses defaults (BERT + BM25 + LLM + catalog supplement)."""

    use_bert: bool = True
    use_bm25: bool = True
    use_llm: bool = True
    supplement_non_bert_intents: bool = True
    top_k_intents: Optional[int] = None
    top_k_responses: Optional[int] = None


@dataclass
class ClassifyResult:
    intent_name: str
    core_query: Optional[str] = None
    selection_score: Optional[float] = None
    chosen_intent_in_candidate_list: Optional[bool] = None
    low_confidence: bool = False
    classification_source: Optional[str] = None
    no_match_reason: Optional[str] = None
    response_selection_source: Optional[str] = None
    taxonomy: Optional[TaxonomyInfo] = None
    articles: Optional[list] = None
    ranked_responses: Optional[list[RankedResponseModel]] = None
    chosen_response_id: Optional[str] = None
    extra: dict = field(default_factory=dict)


RERANKER_SYSTEM_MESSAGE = """You classify counseling dialogue turns. Return structured JSON only: core query, one intent_name or noMatch, selection_score (0-10 self-score, not a probability), and the best candidate therapist response id. Prefer non-synthetic (Amod) replies as human reference when they fit; synthetic TIDE/TVT replies are for trauma-domain coverage. No greetings or extra prose. This is research routing, not clinical advice."""


def is_other_intent(intent: IntentModel) -> bool:
    return intent.name.endswith("_general")


def load_intents() -> list[IntentModel]:
    with open("app/data/intents.json", "r", encoding="utf-8") as file:
        return [IntentModel(**intent) for intent in json.load(file)]


def load_glossary() -> list[GlossaryModel]:
    with open("app/data/glossary.json", "r", encoding="utf-8") as file:
        return [GlossaryModel(**word) for word in json.load(file)]


loaded_intents = load_intents()
glossary = load_glossary()
other_intents = [intent for intent in loaded_intents if is_other_intent(intent)]
_bert_label_names = load_bert_label_names(DEFAULT_BERT_LABELS_PATH)
_bert_rerank_intents = non_bert_intents(loaded_intents, _bert_label_names)

_intent_lookup: dict[str, IntentModel] = {
    intent.name: intent for intent in loaded_intents
}

if _bert_label_names:
    logger.info(
        "BERT rerank supplement: %d intents not in BERT labels",
        len(_bert_rerank_intents),
    )
else:
    logger.warning(
        "BERT labels not loaded; reranker will not receive non-BERT intents"
    )


def _on_llm_retry(retry_state) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "Retrying LLM call (attempt %s): %s",
        retry_state.attempt_number,
        exc,
    )


@retry(
    retry=retry_if_exception_type((openai.OpenAIError, openai.APITimeoutError)),
    stop=stop_after_attempt(3),
    wait=wait_fixed(2),
    before_sleep=_on_llm_retry,
    reraise=True,
)
def _ask_llm_structured(
    prompt: str,
    response_model: type[BaseModel],
    system_message: Optional[str] = None,
    *,
    model: Optional[str] = None,
):
    system_content = system_message or "You are a helpful assistant."
    llm_model = model or config.OPENAI_MODEL
    try:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ]

        temperature = config.TEMPERATURE
        parse_kwargs: dict = {
            "model": llm_model,
            "messages": messages,
            "response_format": response_model,
        }
        if temperature != 1:
            parse_kwargs["temperature"] = temperature
        if config.REASONING_EFFORT:
            parse_kwargs["reasoning_effort"] = config.REASONING_EFFORT

        logger.info(
            "Calling LLM structured: model=%s timeout=%s format=%s reasoning_effort=%s",
            llm_model,
            config.OPENAI_TIMEOUT,
            response_model.__name__,
            config.REASONING_EFFORT or "-",
        )
        completion = client.beta.chat.completions.parse(**parse_kwargs)
        choice = completion.choices[0]
        parsed = choice.message.parsed
        if parsed is None:
            raise OpenAIResponseError("empty structured LLM response")
        return parsed

    except openai.RateLimitError:
        openai_errors_total.labels(error_type="rate_limit").inc()
        raise OpenAIAPIError("rate limit exceeded")

    except openai.APITimeoutError as e:
        openai_errors_total.labels(error_type="timeout").inc()
        logger.error("OpenAI timeout: %s", e)
        raise OpenAITimeoutError(f"openai timeout: {e}")

    except openai.OpenAIError as e:
        openai_errors_total.labels(error_type="api_error").inc()
        logger.error("OpenAI error: %s", e)
        raise OpenAIAPIError(f"openai error: {e}")

    except Exception as e:
        openai_errors_total.labels(error_type="response_error").inc()
        logger.error("Unexpected error: %s", e)
        raise OpenAIResponseError(f"unexpected error: {e}")


def _examples_for_rerank(examples: list[str]) -> list[str]:
    if not examples:
        return []
    return [examples[i] for i in range(9, len(examples), 15)][:5] or examples[:5]


def _intent_to_prompt_entry(intent: IntentModel) -> dict:
    return {
        "name": intent.name,
        "description": intent.description,
        "examples": _examples_for_rerank(intent.examples),
    }


def _intents_prompt_json(intents: list[IntentModel]) -> str:
    ordered = sorted(intents, key=lambda intent: intent.name)
    payload = [_intent_to_prompt_entry(intent) for intent in ordered]
    return json.dumps(payload, ensure_ascii=False)


_GLOSSARY_JSON = json.dumps(
    [g.model_dump() for g in glossary], ensure_ascii=False
)
_NON_BERT_CANDIDATES_JSON = _intents_prompt_json(_bert_rerank_intents)

_RERANK_PROMPT_PREFIX = f"""
Context: research playground for a conversational assistant that picks the next
response strategy from counseling / trauma-informed dialogue. Not a clinical
product. PTSD is one domain among others.

Intent names are `strategy_topic` (L1_L2):
- L1 strategy: support, explore, reframe, coping, info, risk, process
- L2 topic: anxiety, depression, relationships, trauma, grief, sleep, substance,
  self_esteem, anger, work, family, general

### Instructions
Step 0: Fill core_query with the user's main need.
Step 1: Score BERT and non-BERT intent candidates using descriptions and examples.
Step 2: Pick the single best intent_name, or noMatch. Set selection_score 0-10
as your self-score for that choice (not a calibrated probability).
Step 3: From therapist-response candidates, pick chosen_response_id.
Prefer synthetic=false (Amod) when it fits; synthetic=true (TIDE/TVT) is
trauma-domain coverage, not a human gold reply. If none fit, set id to null.
Never invent medical advice. risk is classification only.

**Glossary:**
{_GLOSSARY_JSON}

**Non-BERT intent candidates (fixed catalog supplement):**
{_NON_BERT_CANDIDATES_JSON}
"""


def _split_intent(name: str) -> tuple[str, str]:
    if "_" not in name:
        return name, "general"
    l1, l2 = name.split("_", 1)
    return l1, l2


def _to_ranked(record: ResponseRecord, score: float) -> RankedResponseModel:
    return RankedResponseModel(
        id=record.id,
        text=record.text,
        source=record.source,
        synthetic=record.synthetic,
        intent_name=record.intent_name,
        domain=record.domain,
        score=round(score, 4),
        retrieval_match=score > 0,
        therapy_stage=record.therapy_stage,
    )


def _rerank(
    text: str,
    candidates: list[IntentModel],
    response_candidates: list[RankedResponseModel],
) -> IntentResponse:
    valid_names = [c.name for c in candidates] + ["noMatch"]
    valid_names_json = json.dumps(sorted(valid_names), ensure_ascii=False)
    valid_response_ids = [item.id for item in response_candidates] + [None]

    bert_candidates = [
        candidate
        for candidate in candidates
        if candidate.name in _bert_label_names
    ]
    bert_candidates_json = _intents_prompt_json(bert_candidates)
    responses_json = json.dumps(
        [
            {
                "id": item.id,
                "intent_name": item.intent_name,
                "source": item.source,
                "synthetic": item.synthetic,
                "text": item.text[:600],
            }
            for item in response_candidates
        ],
        ensure_ascii=False,
    )

    prompt = (
        f"{_RERANK_PROMPT_PREFIX}\n"
        f"**BERT intent candidates (top-k):**\n"
        f"{bert_candidates_json}\n\n"
        f"**Allowed intent_name values:**\n"
        f"{valid_names_json}\n\n"
        f"**Therapist response candidates:**\n"
        f"{responses_json}\n\n"
        f"**User message:**\n"
        f'"{text}"\n'
    )

    result = _ask_llm_structured(
        prompt, IntentResponse, system_message=RERANKER_SYSTEM_MESSAGE
    )

    if result.intent_name not in valid_names:
        raise OpenAIResponseError(
            f"invalid intent_name: {result.intent_name}"
        )
    if (
        result.chosen_response_id is not None
        and result.chosen_response_id not in valid_response_ids
    ):
        logger.warning(
            "Reranker returned unknown response id %s",
            result.chosen_response_id,
        )
        result.chosen_response_id = None
    return result


def _append_intents(
    rerank_candidates: list[IntentModel],
    extra_intents: list[IntentModel],
) -> list[IntentModel]:
    names = {c.name for c in rerank_candidates}
    for intent in extra_intents:
        if intent.name not in names:
            rerank_candidates.append(intent)
            names.add(intent.name)
    return rerank_candidates


def _classify_intents_bert(
    text: str,
    *,
    top_k: Optional[int] = None,
) -> list[IntentModel] | None:
    if not bert_client.is_configured:
        return None

    t0 = _time.monotonic()
    try:
        bert_result = bert_client.classify(text)
    finally:
        bert_duration.observe(_time.monotonic() - t0)

    if bert_result is None or not bert_result.top_k:
        return None

    candidates: list[IntentModel] = []
    seen: set[str] = set()
    for pred in bert_result.top_k:
        if pred.intent_name in seen:
            continue
        intent = _intent_lookup.get(pred.intent_name)
        if intent is None:
            continue
        seen.add(pred.intent_name)
        candidates.append(intent)
        limit = top_k if top_k is not None else config.TOP_K_INTENTS
        if len(candidates) >= limit:
            break

    if not candidates:
        logger.warning("BERT returned no known intents")
        return None
    return candidates


def _taxonomy_for_intent(intent_name: str) -> TaxonomyInfo | None:
    if intent_name == "noMatch":
        return None
    l1, l2 = _split_intent(intent_name)
    return TaxonomyInfo(l1=l1, l2=l2)


def _response_candidates(
    text: str,
    intent_candidates: list[IntentModel],
    *,
    use_bm25: bool = True,
    top_k_responses: Optional[int] = None,
) -> list[RankedResponseModel]:
    index = load_response_index()
    k = top_k_responses if top_k_responses is not None else config.TOP_K_RESPONSES
    collected: dict[str, RankedResponseModel] = {}
    for intent in intent_candidates:
        l1, _ = _split_intent(intent.name)
        if use_bm25:
            scored = index.retrieve(
                text,
                intent_name=intent.name,
                l1=l1,
                top_k=k,
            )
        else:
            scored = [
                (record, 0.0)
                for record in index.records.values()
                if record.intent_name == intent.name
            ][:k]
            if len(scored) < k:
                extra = [
                    (record, 0.0)
                    for record in index.records.values()
                    if record.l1 == l1
                    and record.id not in {item[0].id for item in scored}
                ]
                scored.extend(extra[: k - len(scored)])
        for record, score in scored:
            if record.id not in collected:
                collected[record.id] = _to_ranked(record, score)
    ranked = sorted(
        collected.values(),
        key=lambda item: item.score or 0,
        reverse=True,
    )
    return ranked[: max(k, 8)]


def classify(
    text: str,
    options: Optional[ClassifyOptions] = None,
) -> ClassifyResult:
    options = options or ClassifyOptions()
    top_k_intents = options.top_k_intents or config.TOP_K_INTENTS
    top_k_responses = options.top_k_responses or config.TOP_K_RESPONSES

    bert_candidates: list[IntentModel] | None = None
    if options.use_bert:
        bert_candidates = _classify_intents_bert(text, top_k=top_k_intents)

    if options.use_bert and bert_candidates is None:
        logger.info("BERT unavailable or returned no candidates")
        nomatch_total.labels(source="threshold").inc()
        classification_source_total.labels(source="threshold").inc()
        return ClassifyResult(
            intent_name="noMatch",
            classification_source="threshold",
            no_match_reason="bert_unavailable_or_empty",
            response_selection_source="none",
        )

    if bert_candidates:
        rerank_candidates = list(bert_candidates[:top_k_intents])
    else:
        rerank_candidates = list(loaded_intents)

    if options.supplement_non_bert_intents:
        rerank_candidates = _append_intents(
            rerank_candidates,
            _bert_rerank_intents,
        )
    response_candidates = _response_candidates(
        text,
        rerank_candidates,
        use_bm25=options.use_bm25,
        top_k_responses=top_k_responses,
    )

    if not options.use_llm:
        intent = rerank_candidates[0] if rerank_candidates else None
        if intent is None:
            nomatch_total.labels(source="threshold").inc()
            classification_source_total.labels(source="threshold").inc()
            return ClassifyResult(
                intent_name="noMatch",
                classification_source="threshold",
                no_match_reason="empty_intent_candidates",
                ranked_responses=response_candidates,
                response_selection_source="none",
            )
        classification_source_total.labels(source="bert").inc()
        return ClassifyResult(
            intent_name=intent.name,
            classification_source="bert",
            taxonomy=_taxonomy_for_intent(intent.name),
            ranked_responses=response_candidates,
            chosen_response_id=None,
            response_selection_source="none",
            extra={"ablation": "no_llm"},
        )

    t1 = _time.monotonic()
    rerank_result = _rerank(text, rerank_candidates, response_candidates)
    reranker_duration.observe(_time.monotonic() - t1)

    intent_name = rerank_result.intent_name
    low_conf = rerank_result.selection_score < config.SELECTION_LOW_THRESHOLD
    if low_conf:
        low_confidence_total.inc()

    chosen_id = rerank_result.chosen_response_id
    response_source = "reranker" if chosen_id is not None else "none"

    if intent_name == "noMatch":
        nomatch_total.labels(source="reranker").inc()
        classification_source_total.labels(source="reranker").inc()
        return ClassifyResult(
            intent_name="noMatch",
            core_query=rerank_result.core_query,
            selection_score=rerank_result.selection_score,
            chosen_intent_in_candidate_list=rerank_result.chosen_intent_in_candidate_list,
            low_confidence=low_conf,
            classification_source="reranker",
            no_match_reason="reranker",
            response_selection_source=response_source,
            ranked_responses=response_candidates,
            chosen_response_id=chosen_id,
        )

    classification_source_total.labels(source="llm").inc()
    return ClassifyResult(
        intent_name=intent_name,
        core_query=rerank_result.core_query,
        selection_score=rerank_result.selection_score,
        chosen_intent_in_candidate_list=rerank_result.chosen_intent_in_candidate_list,
        low_confidence=low_conf,
        classification_source="llm",
        response_selection_source=response_source,
        taxonomy=_taxonomy_for_intent(intent_name),
        ranked_responses=response_candidates,
        chosen_response_id=chosen_id,
    )
