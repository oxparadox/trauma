from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1)


class IntentPrediction(BaseModel):
    intent_name: str
    confidence: float


class ClassifyResponse(BaseModel):
    intent_name: str
    confidence: float
    top_k: list[IntentPrediction] = Field(default_factory=list)
