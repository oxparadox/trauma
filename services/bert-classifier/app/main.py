import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest
from starlette.responses import Response

from app.model import BertIntentClassifier
from app.schemas import ClassifyRequest, ClassifyResponse, IntentPrediction

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_PATH = Path(
    os.getenv("BERT_MODEL_PATH", "/app/model")
).expanduser()
# Keep >= chatbot-llm TOP_K_INTENTS (default 7) so the cascade can use full shortlist.
TOP_K = int(os.getenv("BERT_TOP_K", "7"))

classifier = BertIntentClassifier(model_path=MODEL_PATH, top_k=TOP_K)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading BERT intent classifier...")
    classifier.load()
    logger.info("BERT classifier ready")
    yield


app = FastAPI(title="chatbot-bert", lifespan=lifespan)


@app.get("/health")
async def health():
    if classifier.is_loaded:
        return JSONResponse({"status": "ok"})
    return JSONResponse({"status": "loading"}, status_code=503)


@app.get("/ready")
async def ready():
    if classifier.is_loaded:
        return JSONResponse({"status": "ready"})
    return JSONResponse({"status": "not ready"}, status_code=503)


@app.post("/classify", response_model=ClassifyResponse)
async def classify(request: ClassifyRequest):
    if not classifier.is_loaded:
        logger.warning("Classify rejected: model not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded")

    text_len = len(request.text)
    logger.info(
        "Classify request: text_len=%s top_k=%s model_path=%s",
        text_len,
        TOP_K,
        MODEL_PATH,
    )
    t0 = time.monotonic()
    try:
        intent_name, confidence, top_predictions = await asyncio.to_thread(
            classifier.classify, request.text
        )
    except Exception:
        logger.exception(
            "Classify failed after %.3fs (text_len=%s)",
            time.monotonic() - t0,
            text_len,
        )
        raise HTTPException(status_code=500, detail="Classification failed")

    elapsed = time.monotonic() - t0
    logger.info(
        "Classify response: intent=%s confidence=%.4f top_k=%s elapsed=%.3fs",
        intent_name,
        confidence,
        len(top_predictions),
        elapsed,
    )
    return ClassifyResponse(
        intent_name=intent_name,
        confidence=confidence,
        top_k=[
            IntentPrediction(intent_name=name, confidence=score)
            for name, score in top_predictions
        ],
    )


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")
