#!/bin/bash
# Production launch script
# Configuration via environment variables (see config.py for defaults)

PORT="${UVICORN_PORT:-8501}"
LOG_LEVEL="${LOG_LEVEL:-info}"
SHUTDOWN_TIMEOUT="${GRACEFUL_SHUTDOWN_TIMEOUT:-30}"

exec uvicorn app.main:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --log-level "$LOG_LEVEL" \
    --timeout-graceful-shutdown "$SHUTDOWN_TIMEOUT" \
    --timeout-keep-alive 5
