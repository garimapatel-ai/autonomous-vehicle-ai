FROM nvidia/cuda:12.2.0-cudnn8-runtime-ubuntu22.04

LABEL maintainer="Garima Patel <garima@garimapatel.dev>"
LABEL description="Autonomous Vehicle AI — perception, prediction, and decision pipeline"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install torch==2.1.0+cu121 torchvision==0.16.0+cu121 \
        --extra-index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r requirements.txt

COPY . .

RUN mkdir -p data/raw data/processed data/models data/plots config

ENV PYTHONPATH=/app

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; import numpy; print('OK')" || exit 1

EXPOSE 8080

CMD ["python", "src/deployment/inference_engine.py"]
