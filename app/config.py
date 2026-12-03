from dotenv import load_dotenv
import os
import logging

load_dotenv()

logger = logging.getLogger(__name__)


class Config:
    OPENAI_API_KEY: str
    OPENAI_MODEL: str
    TEMPERATURE: float

    REASONING_EFFORT: str | None
    TOP_K_INTENTS: int
    TOP_K_RESPONSES: int
    SELECTION_LOW_THRESHOLD: float

    BERT_SERVICE_URL: str
    BERT_TIMEOUT: float
    BERT_RETRY_ATTEMPTS: int

    CLASSIFY_MAX_IN_FLIGHT: int

    OPENAI_TIMEOUT: float
    REQUEST_MAX_LENGTH: int
    UVICORN_WORKERS: int
    UVICORN_PORT: int
    LOG_LEVEL: str
    GRACEFUL_SHUTDOWN_TIMEOUT: int

    RESPONSES_JSON_PATH: str

    def __init__(self):
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        self.OPENAI_MODEL = os.getenv("OPENAI_MODEL")
        self.TEMPERATURE = float(os.getenv("TEMPERATURE", 1))

        raw_reasoning = os.getenv("REASONING_EFFORT", "").strip().strip(
            "'"
        ).strip('"')
        self.REASONING_EFFORT = raw_reasoning or None
        self.TOP_K_INTENTS = int(os.getenv("TOP_K_INTENTS", 7))
        self.TOP_K_RESPONSES = int(os.getenv("TOP_K_RESPONSES", 5))
        self.SELECTION_LOW_THRESHOLD = float(
            os.getenv("SELECTION_LOW_THRESHOLD")
            or os.getenv("CONFIDENCE_LOW_THRESHOLD", 6)
        )

        raw_bert_url = os.getenv("BERT_SERVICE_URL", "")
        self.BERT_SERVICE_URL = raw_bert_url.strip().strip("'").strip('"')
        self.BERT_TIMEOUT = float(os.getenv("BERT_TIMEOUT", 5))
        self.BERT_RETRY_ATTEMPTS = int(os.getenv("BERT_RETRY_ATTEMPTS", 3))

        self.CLASSIFY_MAX_IN_FLIGHT = int(os.getenv("CLASSIFY_MAX_IN_FLIGHT", 20))
        if self.CLASSIFY_MAX_IN_FLIGHT < 1:
            raise ValueError(
                f"CLASSIFY_MAX_IN_FLIGHT must be >= 1, got {self.CLASSIFY_MAX_IN_FLIGHT}"
            )
        if self.BERT_RETRY_ATTEMPTS < 1:
            raise ValueError(
                f"BERT_RETRY_ATTEMPTS must be >= 1, got {self.BERT_RETRY_ATTEMPTS}"
            )

        self.OPENAI_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", 30))
        self.REQUEST_MAX_LENGTH = int(os.getenv("REQUEST_MAX_LENGTH", 1000))
        self.UVICORN_WORKERS = int(os.getenv("UVICORN_WORKERS", 4))
        self.UVICORN_PORT = int(os.getenv("UVICORN_PORT", 8501))
        self.LOG_LEVEL = os.getenv("LOG_LEVEL", "info")
        self.GRACEFUL_SHUTDOWN_TIMEOUT = int(
            os.getenv("GRACEFUL_SHUTDOWN_TIMEOUT", 30)
        )

        if self.OPENAI_API_KEY is None:
            raise ValueError("OPENAI_API_KEY is not set")

        if not self.OPENAI_MODEL:
            raise ValueError("OPENAI_MODEL must be set")

        if not self.BERT_SERVICE_URL:
            raise ValueError("BERT_SERVICE_URL must be set")

        self.RESPONSES_JSON_PATH = os.getenv(
            "RESPONSES_JSON_PATH",
            "app/data/responses.json",
        )


config = Config()
