# App image: ingestion, retrieval, CLI and evaluation. Models are served outside this image
# (see host/model_server.py) and reached through LiteLLM at LLM_API_BASE.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    FSRAG_ROOT=/app \
    HF_HOME=/app/data/hf-home

WORKDIR /app
COPY requirements.lock ./
RUN pip install -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
RUN pip install --no-deps .

ENTRYPOINT ["fsrag"]
CMD ["chat"]
