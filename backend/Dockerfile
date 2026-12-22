# Build from the repository root: docker build -f backend/Dockerfile .
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The CPU build of PyTorch; the default one brings several GB of GPU libraries.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml readme.md alembic.ini ./
COPY backend/src backend/src
COPY backend/migrations backend/migrations
RUN pip install --no-cache-dir ".[ingestion,retrieval,generation,api]"

RUN useradd --create-home app \
    && mkdir -p data models library \
    && chown app:app data models library
USER app

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models \
    DATA_DIR=/app/data \
    DATABASE_URL=sqlite:////app/data/app.db \
    PDF_DIR=/app/library \
    TESSERACT_CMD=tesseract \
    API_HOST=0.0.0.0

EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec python -m medical_rag.api"]
