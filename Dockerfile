FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

WORKDIR /app

# Install locked runtime dependencies first for better layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

# Ensure data directories exist; when deployed from a clean Git clone (no /data/ in repo),
# set SERVING_BUNDLE_URL at runtime (e.g. a GitHub Release tarball containing
# data/models/lgbm_l1_fold_4.txt and data/serving/*) so zero model binaries enter Git.
RUN mkdir -p data/models data/serving

EXPOSE 8000

CMD ["sh", "-c", "if [ ! -f data/serving/metadata.json ] && [ -n \"$SERVING_BUNDLE_URL\" ]; then curl -fSL \"$SERVING_BUNDLE_URL\" | tar -xz -C /app; fi && exec uv run --no-sync uvicorn fleetsense.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
