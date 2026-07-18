# Z-Image Turbo RunPod serverless worker.
#
# DESIGN: weights are NOT baked. The ~33 GB fp32 Z-Image-Turbo weights live on a RunPod
# network volume (mounted at /runpod-volume), so this image stays small (~deps only) and
# code changes rebuild/push fast — essential for the iterate loop. See README "Weights".
#
# To bake instead (self-contained but ~40 GB image, slow to build/push, may exceed GH
# Actions runner disk), uncomment the download step at the bottom + set ZIMAGE_MODEL_DIR.

# cu124 base — matches the validated torch 2.6.0+cu124 / torchvision 0.21.0 stack.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    ZIMAGE_MODEL_DIR=/runpod-volume/Z-Image-Turbo

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3-pip git \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY engine.py handler.py ./

# --- Optional: bake weights into the image instead of using a network volume ---
# COPY download_weights.py .
# RUN ZIMAGE_MODEL_DIR=/weights/Z-Image-Turbo python download_weights.py
# ENV ZIMAGE_MODEL_DIR=/weights/Z-Image-Turbo

CMD ["python", "-u", "handler.py"]
