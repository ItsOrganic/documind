# syntax=docker/dockerfile:1
# Build: docker build -f docker/worker.Dockerfile -t documind-worker .
# Same build stage as the API (Docker reuses its cached layers); the worker needs
# tiktoken for chunking but not the re-ranker model.

FROM python:3.14-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY documind ./documind
COPY main.py alembic.ini ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
ENV TIKTOKEN_CACHE_DIR=/opt/cache/tiktoken
RUN /app/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

FROM python:3.14-slim
RUN useradd --create-home --uid 10001 documind
WORKDIR /app
COPY --from=build /app /app
COPY --from=build /opt/cache /opt/cache
RUN mkdir -p /data/uploads && chown documind /data/uploads
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/opt/cache/tiktoken UPLOAD_DIR=/data/uploads
USER documind
EXPOSE 9101
# Healthy while the metrics server answers.
HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:9101/metrics', timeout=2)"
CMD ["python", "-m", "documind.ingestion.worker"]
