from pydantic import BaseModel, field_validator
from typing import List, Optional


class IntentModel(BaseModel):
    description: str
    name: str
    examples: List[str]


class GlossaryModel(BaseModel):
    definition: str
    synonyms: List[str]


class RequestModel(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def validate_text_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text must not be empty")
        return v


class TaxonomyInfo(BaseModel):
    """Strategy (l1) and topic (l2); l3 unused in this playground."""

    l1: str
    l2: str
    l3: Optional[str] = None
    article_ids: List[int] = []


class ArticleInfoModel(BaseModel):
    title: str
    breadcrumbs: str


class RankedResponseModel(BaseModel):
    id: str
    text: str
    source: str
    synthetic: bool
    intent_name: str
    domain: str
    score: Optional[float] = None
    retrieval_match: bool = True
    therapy_stage: Optional[str] = None


class ResponseModel(BaseModel):
    intent_name: str
    total_duration_seconds: float
    low_confidence: bool = False
    core_query: Optional[str] = None
    selection_score: Optional[float] = None
    classification_source: Optional[str] = None
    no_match_reason: Optional[str] = None
    response_selection_source: Optional[str] = None
    taxonomy: Optional[TaxonomyInfo] = None
    articles: Optional[List[ArticleInfoModel]] = None
    ranked_responses: Optional[List[RankedResponseModel]] = None
    chosen_response_id: Optional[str] = None
