FROM python:3.12-slim

ENV APP_ROOT=/usr/src/app
WORKDIR $APP_ROOT

# Build context: корень репозитория chatbot-llm (IT Platform: Dockerfile path
# services/bert-classifier/Dockerfile). Локально: docker build -f services/bert-classifier/Dockerfile .
RUN pip install poetry==2.1.3
COPY services/bert-classifier/pyproject.toml $APP_ROOT/
RUN poetry config virtualenvs.create false \
    && poetry install --only main --no-root --no-interaction --no-ansi

COPY services/bert-classifier/app $APP_ROOT/app
COPY services/bert-classifier/launch.sh $APP_ROOT/launch.sh
COPY services/bert-classifier/model $APP_ROOT/model

ENV BERT_MODEL_PATH=/usr/src/app/model
RUN chmod +x $APP_ROOT/launch.sh

USER 1000
CMD ["./launch.sh"]
