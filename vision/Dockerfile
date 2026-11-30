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

COPY src /app/src
COPY configs /app/configs

CMD ["python", "-m", "src.vision.pipelines.train_classification", "--config", "configs/classification.yaml"]
