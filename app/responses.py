"""Retrieve candidate therapist responses for a classified strategy/topic."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class ResponseRecord:
    id: str
    text: str
    intent_name: str
    l1: str
    l2: str
    domain: str
    synthetic: bool
    source: str
    therapy_stage: Optional[str] = None


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class ResponseIndex:
    def __init__(self, records: list[ResponseRecord]):
        self.records = {item.id: item for item in records}
        self.by_intent: dict[str, list[str]] = defaultdict(list)
        self.by_l1: dict[str, list[str]] = defaultdict(list)
        self._df: Counter[str] = Counter()
        self._tf: dict[str, Counter[str]] = {}
        self._doc_len: dict[str, int] = {}
        for item in records:
            self.by_intent[item.intent_name].append(item.id)
            self.by_l1[item.l1].append(item.id)
            tokens = _tokenize(item.text)
            counts = Counter(tokens)
            self._tf[item.id] = counts
            self._doc_len[item.id] = max(len(tokens), 1)
            self._df.update(set(counts))
        self.n_docs = max(len(records), 1)
        self.avg_len = sum(self._doc_len.values()) / self.n_docs

    def get(self, response_id: str) -> ResponseRecord | None:
        return self.records.get(response_id)

    def _bm25(self, query: str, candidate_ids: list[str]) -> list[tuple[str, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not candidate_ids:
            return []
        k1 = 1.5
        b = 0.75
        scored: list[tuple[str, float]] = []
        q_set = set(q_tokens)
        for response_id in candidate_ids:
            tf = self._tf.get(response_id)
            if not tf:
                continue
            score = 0.0
            dl = self._doc_len[response_id]
            for token in q_set:
                if token not in tf:
                    continue
                df = self._df.get(token, 0)
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf[token]
                denom = freq + k1 * (1 - b + b * dl / self.avg_len)
                score += idf * (freq * (k1 + 1) / denom)
            if score > 0:
                scored.append((response_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def retrieve(
        self,
        query: str,
        *,
        intent_name: str | None,
        l1: str | None,
        top_k: int,
    ) -> list[tuple[ResponseRecord, float]]:
        candidate_ids: list[str] = []
        if intent_name and intent_name in self.by_intent:
            candidate_ids.extend(self.by_intent[intent_name])
        if l1 and l1 in self.by_l1:
            for response_id in self.by_l1[l1]:
                if response_id not in candidate_ids:
                    candidate_ids.append(response_id)
        if not candidate_ids:
            candidate_ids = list(self.records.keys())
        ranked = self._bm25(query, candidate_ids)[:top_k]
        if len(ranked) < top_k:
            seen = {item[0] for item in ranked}
            for response_id in candidate_ids:
                if response_id in seen:
                    continue
                ranked.append((response_id, 0.0))
                if len(ranked) >= top_k:
                    break
        return [
            (self.records[response_id], score)
            for response_id, score in ranked
            if response_id in self.records
        ]


_index: ResponseIndex | None = None


def load_response_index(
    responses_path: str | None = None,
) -> ResponseIndex:
    global _index
    if _index is not None:
        return _index
    if responses_path is None:
        from app.config import config

        responses_path = config.RESPONSES_JSON_PATH
    path = Path(responses_path)
    if not path.exists():
        logger.warning("Response index not found: %s", path)
        _index = ResponseIndex([])
        return _index
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = [ResponseRecord(**item) for item in payload.get("responses", [])]
    _index = ResponseIndex(records)
    logger.info("Loaded %s therapist responses from %s", len(records), path)
    return _index
