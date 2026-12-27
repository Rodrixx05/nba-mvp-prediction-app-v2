# syntax=docker/dockerfile:1.7
# Hardened multi-stage base image for nba_core (Phase 2 verification & shared baseline)

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Copy lockfile and project metadata first for layer caching
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra ml --extra scraping --no-install-project

# Copy shared domain package and install non-editably into /app/.venv
COPY packages/nba_core ./packages/nba_core
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra ml --extra scraping --no-editable

# ------------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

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
    HOME=/home/appuser

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv

USER appuser

CMD ["python", "-c", "import nba_core; print(nba_core.__version__)"]
