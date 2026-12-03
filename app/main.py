from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, JSONResponse
from contextlib import asynccontextmanager
import asyncio
import time
import logging
from prometheus_client import generate_latest

from app.models.errors import OpenAIAPIError, OpenAIResponseError, InternalServerError, OpenAITimeoutError
from app.models.models import RequestModel, ResponseModel
from app.classifier import classify as classify_intent
from app.bert_client import bert_client
from app.config import config
from app.metrics import (
    request_duration,
    classify_in_flight,
    classify_rejected_total,
)

logging.getLogger("httpx").setLevel(logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

_app_ready = False
_classify_in_flight = asyncio.Semaphore(config.CLASSIFY_MAX_IN_FLIGHT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _app_ready
    logger.info("Application startup")

    if not bert_client.is_configured:
        raise RuntimeError("BERT_SERVICE_URL is not configured")

    logger.info("Intents and reranker prompt loaded")
    _app_ready = True
    logger.info("Application is ready to handle requests")

    yield

    _app_ready = False
    logger.info("Application shutdown")


app = FastAPI(log_config=None, lifespan=lifespan)


@app.post("/classify", response_model=ResponseModel)
async def classify(request: RequestModel):
    start_time = time.time()
    result = 'error'

    if _classify_in_flight.locked():
        classify_rejected_total.labels(reason="max_in_flight").inc()
        raise HTTPException(
            status_code=503,
            detail=(
                f"Too many in-flight classify requests "
                f"(limit={config.CLASSIFY_MAX_IN_FLIGHT})"
            ),
            headers={"Retry-After": "1"},
        )

    await _classify_in_flight.acquire()
    classify_in_flight.inc()
    try:
        if len(request.text) > config.REQUEST_MAX_LENGTH:
            raise HTTPException(
                status_code=400,
                detail=f"Text too long: {len(request.text)} chars, max {config.REQUEST_MAX_LENGTH}",
            )

        classify_result = await asyncio.to_thread(
            classify_intent, request.text
        )

        result = 'success'
        total_duration = time.time() - start_time

        return ResponseModel(
            intent_name=classify_result.intent_name,
            total_duration_seconds=total_duration,
            low_confidence=classify_result.low_confidence,
            core_query=classify_result.core_query,
            selection_score=classify_result.selection_score,
            classification_source=classify_result.classification_source,
            no_match_reason=classify_result.no_match_reason,
            response_selection_source=classify_result.response_selection_source,
            taxonomy=classify_result.taxonomy,
            articles=classify_result.articles,
            ranked_responses=classify_result.ranked_responses,
            chosen_response_id=classify_result.chosen_response_id,
        )

    except HTTPException:
        result = 'error'
        raise

    except (OpenAIAPIError, OpenAIResponseError, OpenAITimeoutError) as e:
        result = 'error'
        raise HTTPException(status_code=e.status_code, detail=e.detail)

    except Exception as e:
        result = 'error'
        raise HTTPException(
            status_code=InternalServerError.status_code,
            detail=InternalServerError(str(e)).detail
        )
    finally:
        _classify_in_flight.release()
        classify_in_flight.dec()
        request_duration.labels(query_type='classify', result=result).observe(time.time() - start_time)


@app.get("/")
async def root():
    if _app_ready and bert_client.is_configured:
        return JSONResponse(content={"status": "ok"}, status_code=200)
    return JSONResponse(
        content={"status": "not ready"},
        status_code=503,
    )


@app.get("/ready")
@app.get("/health")
async def ready():
    if _app_ready and bert_client.is_configured:
        return JSONResponse(content={"status": "ready"}, status_code=200)
    return JSONResponse(
        content={"status": "not ready"},
        status_code=503,
    )


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")
