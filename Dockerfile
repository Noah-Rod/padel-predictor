# Single image, three entrypoints: the pipelines, the API and the UI all run the
# same code. Dependencies come from uv.lock, so the image is reproducible.
# The deploy workflow passes the commit as GIT_SHA, so the running service can
# say which build it is (the API's /health, the front end's caption).

# --- build stage: compilers are needed here only -------------------------------
# hopsworks -> pyjks -> twofish ships as source only and needs a C compiler.
FROM python:3.11-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first: this layer is cached until uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra hopsworks --no-install-project

# Then the project itself.
COPY README.md ./
COPY src/ src/
COPY config/ config/
COPY ui/ ui/
COPY .streamlit/ .streamlit/
RUN uv sync --frozen --no-dev --extra hopsworks

# --- runtime stage: the built environment, without the compiler ----------------
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
# Same base image and same path, so the virtualenv's interpreter links resolve.
COPY --from=builder /app /app

# Run as a non-root user.
RUN useradd --create-home --uid 10001 padel \
    && mkdir -p /app/data \
    && chown -R padel:padel /app
USER padel

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import httpx,os,sys; \
port = os.getenv('PADEL_API_PORT') or os.getenv('PORT') or '8000'; \
sys.exit(0 if httpx.get(f'http://localhost:{port}/health', timeout=4).status_code==200 else 1)"

# Last, so a new commit rebuilds only this layer.
ARG GIT_SHA=unknown
ENV PADEL_GIT_SHA=${GIT_SHA}

# Default: the prediction API. Override the command to run a pipeline or the UI:
#   docker run --rm padel-predictor padel feature-pipeline
#   docker run --rm -p 8501:8501 padel-predictor padel ui
# Both servers listen on PORT when it is set, as Cloud Run sets it.
CMD ["padel", "serve"]
