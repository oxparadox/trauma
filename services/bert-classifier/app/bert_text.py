"""BERT text limits (mirror of repo app/bert_text.py for standalone service)."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_REQUEST_CHAR_LIMIT = 1000

_ESTIMATE_WORD = "билет "


def estimate_bert_max_length(
    encoder,
    char_limit: int = DEFAULT_REQUEST_CHAR_LIMIT,
) -> int:
    char_limit = max(1, char_limit)
    repeats = max(1, char_limit // len(_ESTIMATE_WORD))
    sample = (_ESTIMATE_WORD * repeats)[:char_limit]
    seq_len = len(encoder.encode(sample, truncation=False))
    model_cap = getattr(encoder, "model_max_length", 512) or 512
    if model_cap > 10_000:
        model_cap = 512
    return min(seq_len, model_cap)


def load_bert_max_length(model_path: Path, fallback: int) -> int:
    meta_path = model_path / "training_metadata.json"
    if not meta_path.is_file():
        return fallback
    try:
        with open(meta_path, encoding="utf-8") as f:
            data = json.load(f)
        value = data.get("max_length")
        if isinstance(value, int) and value > 0:
            return value
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return fallback
