# syntax=docker/dockerfile:1.7
# Hardened multi-stage image for FastAPI Cloud Run service (nba-api)
# Ready for Phase 5; binds to ${PORT:-8080} as non-root appuser.

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Copy lockfile and project metadata first for layer caching
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra gcp --no-install-project

# Copy shared domain package and install with GCP extras non-editably
COPY packages/nba_core ./packages/nba_core
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra gcp --no-editable

# ------------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# Runtime shared library required by LightGBM (if imported transitively)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged runtime user (UID/GID 10001)
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/appuser --shell /usr/sbin/nologin appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/apps" \
    HOME=/home/appuser \
    PORT=8080

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv
COPY --chown=10001:10001 apps/api /app/apps/api

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port \"${PORT:-8080}\""]
