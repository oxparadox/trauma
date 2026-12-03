FROM python:3.12-slim

ENV APP_ROOT=/usr/src/app

WORKDIR $APP_ROOT

RUN pip install poetry==2.1.3
COPY pyproject.toml poetry.lock $APP_ROOT
RUN poetry config virtualenvs.create false && poetry install --only main --no-root --no-interaction --no-ansi

COPY . $APP_ROOT

USER 1000
CMD ["./launch.sh"]
