# syntax=docker/dockerfile:1.7
# Multi-stage build: dependencies are resolved with uv in a builder stage, the runtime
# image only carries the virtualenv. No PyTorch: all models are ONNX (~1 GB smaller).

FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY atlas ./atlas
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

FROM python:3.12-slim
# libgl/glib: required by OpenCV (used by RapidOCR)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 atlas
WORKDIR /app
COPY --from=builder /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 MODELS_CACHE_DIR=/models
RUN mkdir -p /models /data && chown -R atlas /models /data
USER atlas
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "atlas.main:app", "--host", "0.0.0.0", "--port", "8000"]
