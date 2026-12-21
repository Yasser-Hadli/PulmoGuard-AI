FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY rag/requirements.txt /app/rag/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/rag/requirements.txt

COPY src /app/src
COPY prompts/agentic /app/prompts/agentic
COPY data/rag/metadata /data/rag/metadata
COPY data/rag/eval /data/rag/eval

EXPOSE 8000 8501
