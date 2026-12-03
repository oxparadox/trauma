import json
import logging
from pathlib import Path

from app.models.models import IntentModel

logger = logging.getLogger(__name__)

DEFAULT_BERT_LABELS_PATH = (
    Path(__file__).resolve().parent.parent
    / "services/bert-classifier/model/config.json"
)


def load_bert_label_names(
    labels_path: Path = DEFAULT_BERT_LABELS_PATH,
) -> frozenset[str]:
    """Load intent names supported by the BERT classifier model."""
    if not labels_path.exists():
        logger.warning("BERT labels file not found: %s", labels_path)
        return frozenset()

    with open(labels_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    label2id = config.get("label2id")
    if not isinstance(label2id, dict):
        logger.warning("BERT labels file has no label2id: %s", labels_path)
        return frozenset()

    return frozenset(label2id.keys())


def non_bert_intents(
    all_intents: list[IntentModel],
    bert_labels: frozenset[str],
) -> list[IntentModel]:
    """Intents absent from BERT labels — always offered to reranker on BERT path."""
    return [intent for intent in all_intents if intent.name not in bert_labels]
