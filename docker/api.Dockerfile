# syntax=docker/dockerfile:1
# Build: docker build -f docker/api.Dockerfile -t documind-api .

# ---- build stage: resolve and install dependencies with uv -------------------------
FROM python:3.14-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first: this layer is cached until pyproject.toml / uv.lock change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY documind ./documind
COPY main.py alembic.ini ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

# Bake model files into the image so containers start offline:
# tiktoken downloads its encoding on first use, the re-ranker its ONNX model.
ENV TIKTOKEN_CACHE_DIR=/opt/cache/tiktoken RERANKER_CACHE_DIR=/opt/cache/fastembed HF_HUB_DISABLE_XET=1
RUN /app/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
RUN /app/.venv/bin/python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/opt/cache/fastembed')"

# ---- runtime stage: no uv, no build cache, non-root ---------------------------------
FROM python:3.14-slim
RUN useradd --create-home --uid 10001 documind
WORKDIR /app
COPY --from=build /app /app
COPY --from=build /opt/cache /opt/cache
RUN mkdir -p /data/uploads && chown documind /data/uploads
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/cache/tiktoken RERANKER_CACHE_DIR=/opt/cache/fastembed \
    HF_HUB_OFFLINE=1 UPLOAD_DIR=/data/uploads
USER documind
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz', timeout=2)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
