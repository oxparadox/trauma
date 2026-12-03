from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

SOURCES = ("amod", "tide", "tvt")
SOURCE_DISPLAY = {"amod": "Amod", "tide": "TIDE", "tvt": "TVT"}
ID_PREFIX = {"amod": "amod", "tide": "tide", "tvt": "tvt"}
DOMAINS = ("general", "trauma")
SPLITS = ("train", "val", "test")

L1_STRATEGIES = (
    "support",
    "explore",
    "reframe",
    "coping",
    "info",
    "risk",
    "process",
)

L2_TOPICS = (
    "anxiety",
    "depression",
    "relationships",
    "trauma",
    "grief",
    "sleep",
    "substance",
    "self_esteem",
    "anger",
    "work",
    "family",
    "general",
)

PE_STAGE_BY_CODE = {
    "P5": "orientation_imaginal",
    "P6": "monitoring_suds",
    "P7": "reinforcing_exposure",
    "P8": "eliciting_thoughts",
    "P10": "full_imaginal",
    "P11": "processing_exposure",
}


class DialogueTurn(BaseModel):
    source: str
    split: str
    domain: str
    dialogue_id: str
    turn_id: int
    user_text: str
    gold_response: str
    synthetic: bool
    persona_id: Optional[str] = None
    therapy_stage: Optional[str] = None
    labels: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def intent_name(self) -> str:
        if len(self.labels) >= 2:
            return f"{self.labels[0]}_{self.labels[1]}"
        if self.labels:
            return self.labels[0]
        return "support_general"
