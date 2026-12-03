import logging
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer as HfTextEncoder

from app.bert_text import (
    DEFAULT_REQUEST_CHAR_LIMIT,
    estimate_bert_max_length,
    load_bert_max_length,
)

logger = logging.getLogger(__name__)


class BertIntentClassifier:
    def __init__(self, model_path: Path, top_k: int = 7):
        self.model_path = model_path
        self.top_k = top_k
        self._encoder = None
        self._model = None
        self._id2label: dict[int, str] = {}
        self._max_length = 128

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._encoder is not None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_path}")

        logger.info("Loading BERT classifier from %s", self.model_path)
        self._encoder = HfTextEncoder.from_pretrained(self.model_path)
        estimated = estimate_bert_max_length(
            self._encoder,
            DEFAULT_REQUEST_CHAR_LIMIT,
        )
        self._max_length = load_bert_max_length(self.model_path, estimated)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path
        )
        self._model.eval()
        self._id2label = {
            int(k): v for k, v in self._model.config.id2label.items()
        }
        logger.info(
            "BERT classifier loaded: %s labels, max_length=%s",
            len(self._id2label),
            self._max_length,
        )

    def classify(self, text: str) -> tuple[str, float, list[tuple[str, float]]]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        logger.info(
            "BERT classify encode: text_len=%s max_length=%s",
            len(text),
            self._max_length,
        )
        inputs = self._encoder(
            text,
            truncation=True,
            padding=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        seq_len = int(inputs["input_ids"].shape[-1])
        logger.info("BERT classify encoded: input_ids_len=%s", seq_len)

        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1)

        top_k = min(self.top_k, probs.shape[0])
        values, indices = torch.topk(probs, k=top_k)

        predictions: list[tuple[str, float]] = []
        for score, idx in zip(values.tolist(), indices.tolist()):
            intent_name = self._id2label.get(idx, f"unknown_{idx}")
            predictions.append((intent_name, float(score)))

        best_intent, best_conf = predictions[0]
        logger.info(
            "BERT classify inference done: intent=%s confidence=%.4f top_k=%s",
            best_intent,
            best_conf,
            [(name, round(score, 4)) for name, score in predictions],
        )
        return best_intent, best_conf, predictions
