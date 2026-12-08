FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SWITCHBOARD_MOCK_FALLBACK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY switchboard ./switchboard
COPY api ./api
COPY models ./models
COPY release ./release
COPY scripts ./scripts

RUN pip install --upgrade pip \
    && pip install -e ".[api]" \
    && pip install "cryptography>=42"

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
