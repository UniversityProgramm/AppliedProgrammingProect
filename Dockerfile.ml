FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY machine_sound ./machine_sound
ENV PATH="/app/.venv/bin:$PATH"
CMD ["uvicorn", "machine_sound.service:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
