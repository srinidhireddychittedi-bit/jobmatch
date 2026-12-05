# Multi-stage build, following the uv Docker guide:
# https://docs.astral.sh/uv/guides/integration/docker/
#
# Stage 1 ("builder") installs dependencies into /app/.venv with uv.
# Stage 2 copies only that venv into a clean image, so uv, build caches and
# source-only files never reach production. The app runs as a non-root user.

FROM python:3.12-slim-trixie AS builder
# Pinned uv version, matching the one used to create uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_NO_DEV=1
WORKDIR /app

# 1) Dependencies only. This layer is cached until uv.lock or pyproject.toml change,
#    so editing source code doesn't reinstall every dependency.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-editable

# 2) Our own package.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable


FROM python:3.12-slim-trixie AS runtime
RUN useradd --create-home --uid 1000 app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
# Alembic config, so the image can run `alembic upgrade head` (the migration
# scripts themselves ship inside the installed package).
WORKDIR /app
COPY --chown=app:app alembic.ini ./
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
CMD ["uvicorn", "jobmatch.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
