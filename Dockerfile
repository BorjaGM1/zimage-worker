# Z-Image Turbo RunPod serverless worker.
#
# DESIGN: weights are NOT baked. The ~33 GB fp32 Z-Image-Turbo weights live on a RunPod
# network volume (mounted at /runpod-volume), so this image stays small (~deps only) and
# code changes rebuild/push fast — essential for the iterate loop. See README "Weights".
#
# To bake instead (self-contained but ~40 GB image, slow to build/push, may exceed GH
# Actions runner disk), uncomment the download step at the bottom + set ZIMAGE_MODEL_DIR.

# cu128 base — matches the LoRA-capable torch 2.7.0+cu128 / torchvision 0.22.0 / torchao 0.17 stack.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    ZIMAGE_MODEL_DIR=/runpod-volume/Z-Image-Turbo \
    ZIMAGE_LORA_DIR=/runpod-volume/loras

# build-essential + python3.10-dev: torch.compile (inductor) needs a host C++ toolchain at
# RUNTIME — without it the warm-compile fails instantly on a slim runtime base. (klein's image
# skips this because klein never compiles; zimage's fp8+compile recipe requires it.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3-pip python3.10-dev git build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

# Inference code + the LoRA catalog + the RoPE patch (needed by the block-compile recipe).
COPY engine.py handler.py server.py rope_patch.py loras.json download_weights.py ./

# --- Optional: bake weights into the image instead of using a network volume ---
# COPY download_weights.py .
# RUN ZIMAGE_MODEL_DIR=/weights/Z-Image-Turbo python download_weights.py
# ENV ZIMAGE_MODEL_DIR=/weights/Z-Image-Turbo

# Dedicated-pod transport (prod): FastAPI on :8000, reachable via the RunPod HTTP proxy.
# (For RunPod serverless instead, override CMD to: python -u handler.py)
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
