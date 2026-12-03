FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

FROM base AS runtime
RUN uv sync --frozen --no-dev
COPY params.yaml ./
COPY app ./app
RUN mkdir -p /app/data /app/models
EXPOSE 8501 8000
CMD ["uv", "run", "streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

FROM runtime AS dev
RUN uv sync --frozen
COPY dvc.yaml dvc.lock ./
COPY tests ./tests

