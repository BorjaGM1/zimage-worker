#!/bin/bash
# Phase C setup: Qwen-Edit quality ladder (no zimage stack needed — Qwen only).
set -e
export HF_HUB_ENABLE_HF_TRANSFER=1
export PIP_ROOT_USER_ACTION=ignore

echo "=== [1/2] pip stack ==="
pip install -q --upgrade pip
pip install -q "torch==2.7.0" "torchvision==0.22.0" --index-url https://download.pytorch.org/whl/cu128
pip install -q "diffusers==0.39.0" "transformers>=4.49,<5" "huggingface_hub>=0.34,<1.0" \
    "accelerate>=1.0" "safetensors" "hf_transfer" "sentencepiece" "protobuf" "gguf"

echo "=== [2/2] downloads ==="
python3 - <<'PY'
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import hf_hub_download, snapshot_download

for f in ["Qwen-Image-Edit-2509-Q4_K_M.gguf", "Qwen-Image-Edit-2509-Q6_K.gguf"]:
    p = hf_hub_download("QuantStack/Qwen-Image-Edit-2509-GGUF", f, local_dir="/weights/qwen-gguf")
    print("gguf ->", p, flush=True)

p = hf_hub_download("lightx2v/Qwen-Image-Lightning",
                    "Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors",
                    local_dir="/weights/lightning")
print("lightning ->", p, flush=True)

d = snapshot_download("Qwen/Qwen-Image-Edit-2509", local_dir="/weights/Qwen-Image-Edit-2509",
                      ignore_patterns=["transformer/*.safetensors"])
print("pipeline ->", d, flush=True)
p = hf_hub_download("Qwen/Qwen-Image-Edit-2509", "transformer/config.json",
                    local_dir="/weights/Qwen-Image-Edit-2509")
print("tf config ->", p, flush=True)
PY

df -h / | tail -1
echo "### PHASE C SETUP DONE ###"
