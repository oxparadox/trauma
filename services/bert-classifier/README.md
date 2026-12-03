# chatbot-bert

English DistilBERT intent classifier for the counseling/trauma playground (`strategy_topic` labels).

## Сборка образа

Build context is the **repository root**:

```bash
cd ../..   # корень chatbot-llm
docker build -f services/bert-classifier/Dockerfile -t chatbot-bert:local .
docker run --rm -p 8080:8080 chatbot-bert:local
```

Inference на **CPU**; `torch` — только CPU wheels (`pytorch-cpu` source в `pyproject.toml`), без отдельного `pip install torch` в Dockerfile.

**`poetry.lock` не в git:** pre-receive hook Bitbucket (secret scan) блокирует push — ложное срабатывание на зависимость `tokenizers` в lock (`Type: Token`). Локально держите lock для себя (`poetry lock`); в образ на CI попадает только `pyproject.toml`, Poetry резолвит при сборке. Чтобы коммитить lock, нужен allowlist для `services/bert-classifier/poetry.lock` в CHATBOT-LLM у команды secret scan / ИБ.

## IT Platform (кратко)

| Параметр | Значение |
|----------|----------|
| Git Repo | тот же, что у `chatbot-llm` |
| Dockerfile path | `services/bert-classifier/Dockerfile` |
| Port | 8080 |
| Public / Route | нет |
| Env | `BERT_MODEL_PATH=/usr/src/app/model`, `UVICORN_PORT=8080` |

Подробнее: корневой **`Readme.md`**, раздел «Деплой (IT Platform)».
