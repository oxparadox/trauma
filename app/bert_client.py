import logging
from dataclasses import dataclass

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.config import config
from app.metrics import dependency_retries_total

logger = logging.getLogger(__name__)


@dataclass
class BertIntentPrediction:
    intent_name: str
    confidence: float


@dataclass
class BertClassifyResult:
    intent_name: str
    confidence: float
    top_k: list[BertIntentPrediction]


class BertClient:
    """Sync HTTP client for BERT Unitservice (chatbot-bert)."""

    def __init__(self, base_url: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._http = httpx.Client(timeout=timeout) if self.base_url else None

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _on_bert_retry(self, retry_state) -> None:
        dependency_retries_total.labels(resource="bert").inc()
        logger.warning(
            "Retrying BERT call (attempt %s): %s",
            retry_state.attempt_number,
            retry_state.outcome.exception() if retry_state.outcome else None,
        )

    def _post_classify(self, text: str) -> BertClassifyResult:
        @retry(
            retry=retry_if_exception_type(
                (httpx.HTTPError, httpx.TimeoutException)
            ),
            stop=stop_after_attempt(config.BERT_RETRY_ATTEMPTS),
            wait=wait_exponential_jitter(initial=0.5, max=5),
            before_sleep=self._on_bert_retry,
            reraise=True,
        )
        def _do_post() -> BertClassifyResult:
            assert self._http is not None
            logger.info(
                "Calling BERT classify: url=%s/classify timeout=%s",
                self.base_url,
                self.timeout,
            )
            response = self._http.post(
                f"{self.base_url}/classify",
                json={"text": text},
            )
            logger.info(
                "BERT classify response: status=%s",
                response.status_code,
            )
            response.raise_for_status()
            data = response.json()
            top_k = [
                BertIntentPrediction(
                    intent_name=item["intent_name"],
                    confidence=float(item["confidence"]),
                )
                for item in data.get("top_k", [])
            ]
            logger.info("BERT classify parsed: candidates=%s", len(top_k))
            return BertClassifyResult(
                intent_name=data["intent_name"],
                confidence=float(data["confidence"]),
                top_k=top_k,
            )

        return _do_post()

    def classify(self, text: str) -> BertClassifyResult | None:
        if not self.is_configured:
            return None

        try:
            return self._post_classify(text)
        except Exception as e:
            logger.warning("BERT service call failed: %s", e)
            return None


bert_client = BertClient(
    base_url=config.BERT_SERVICE_URL,
    timeout=config.BERT_TIMEOUT,
)
