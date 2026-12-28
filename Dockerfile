# syntax=docker/dockerfile:1

FROM node:26-bookworm-slim AS frontend-builder

WORKDIR /frontend

COPY package.json package-lock.json .npmrc tsconfig.json vite.config.ts ./
RUN --mount=type=cache,target=/root/.npm npm ci

COPY app/assets ./app/assets
COPY app/templates ./app/templates
RUN npm run build

FROM python:3.14-slim-bookworm AS runtime

WORKDIR /service_root

ENV PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --uploaded-prior-to=P1D -r requirements.txt

# Install curl for health checks
RUN apt-get update && apt-get install --no-install-recommends -y curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd --system appgroup && \
    useradd --system --gid appgroup --no-create-home appuser

COPY --chown=appuser:appgroup app ./app
COPY --chown=appuser:appgroup public ./public
COPY --from=frontend-builder --chown=appuser:appgroup /frontend/app/static/ ./app/static/

USER appuser

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--forwarded-allow-ips", "*"]
