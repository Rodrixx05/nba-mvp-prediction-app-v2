# syntax=docker/dockerfile:1.7
# Hardened multi-stage image for Cloud Run Jobs (daily-pipeline, annual-retrain)
# Ready for Phase 4; parameterized via JOB_DIR and JOB_MODULE build args.

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Copy lockfile and project metadata first for layer caching
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra gcp --extra ml --extra scraping --no-install-project

# Copy shared domain package and install with GCP, ML, and scraping extras non-editably
COPY packages/nba_core ./packages/nba_core
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra gcp --extra ml --extra scraping --no-editable

# ------------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ARG JOB_DIR=jobs/daily_pipeline
ARG JOB_MODULE=daily_pipeline.main

# Runtime shared library required by LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged runtime user (UID/GID 10001)
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/appuser --shell /usr/sbin/nologin appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/jobs" \
    HOME=/home/appuser \
    JOB_MODULE="${JOB_MODULE}"

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv
COPY --chown=10001:10001 ${JOB_DIR} /app/${JOB_DIR}

USER appuser

CMD ["sh", "-c", "exec python -m \"${JOB_MODULE}\""]
