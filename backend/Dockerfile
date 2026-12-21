FROM node:22-alpine AS frontend
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/index.html web/tsconfig.json web/vite.config.ts ./
COPY web/src src
RUN npm run build

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY vision/requirements-core.txt /tmp/vision-requirements-core.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /tmp/vision-requirements-core.txt \
    && python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0 torchvision==0.23.0

COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY src /app/src
COPY backend/alembic.ini backend/alembic.ini
COPY backend/migrations backend/migrations
COPY vision/demo_release.json vision/demo_release.json
COPY configs/agentic_model_reference.json configs/agentic_model_reference.json
COPY prompts/agentic prompts/agentic
COPY --from=frontend /build/dist web/dist

CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && exec uvicorn src.backend.api:app --host 0.0.0.0 --port 8020"]
