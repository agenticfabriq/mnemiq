# The mnemiq image: the engine and its HTTP API, with the workbench built in. examples/open-webui runs it.
# Build from the repository root: docker build -t mnemiq:local .   (.dockerignore admits only the build's inputs)

FROM node:24.15.0-bookworm-slim@sha256:4e6b70dd6cbfc88c8157ba19aa3d9f9cce6ba4703576d55459e45efcbc9c5f5d AS workbench
WORKDIR /build/workbench
RUN corepack enable && corepack prepare pnpm@11.15.1 --activate
# pnpm-workspace.yaml allows esbuild's install script, which vite needs; pnpm 11 refuses it otherwise.
COPY workbench/package.json workbench/pnpm-lock.yaml workbench/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY workbench/ ./
# vite writes the build to ../src/mnemiq/server/static, the folder the engine serves.
RUN pnpm build

FROM python:3.13.9-slim-bookworm@sha256:b685a4fa58bb19d1814d78a1ec0f0208f351452724f78b20212c984d6e124a34
COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock LICENSE ./
# `oracle` too, so the image can read an Oracle source: without it a deployment pointed at Oracle has no driver.
# It is python-oracledb in thin mode, a wheel that needs no Oracle client libraries.
RUN uv sync --frozen --no-dev --extra server --extra oracle --no-install-project
COPY src/ src/
COPY scripts/seed_demo.py scripts/seed_demo.py
COPY --from=workbench /build/src/mnemiq/server/static src/mnemiq/server/static
# The user needs a home: DuckDB installs its extensions under ~/.duckdb.
RUN uv sync --frozen --no-dev --extra server --extra oracle \
 && useradd --uid 10001 --create-home --shell /usr/sbin/nologin mnemiq \
 && mkdir -p /app/demo && chown mnemiq /app/demo
USER mnemiq
ENV PATH=/app/.venv/bin:$PATH
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --retries=6 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"]
CMD ["mnemiq", "serve", "--http", "--host", "0.0.0.0", "--port", "8080"]
