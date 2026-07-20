#!/bin/bash
# Edit-model bake-off setup: Qwen-2511 (GGUF+Lightning) + FLUX.2 klein 4B + LongCat-Edit (+Turbo).
set -e
export HF_HUB_ENABLE_HF_TRANSFER=1
export PIP_ROOT_USER_ACTION=ignore

echo "=== [1/2] pip stack ==="
pip install -q --upgrade pip
pip install -q "torch==2.7.0" "torchvision==0.22.0" --index-url https://download.pytorch.org/whl/cu128
pip install -q "diffusers==0.39.0" "transformers>=4.49,<5" "huggingface_hub>=0.34,<1.0" \
    "accelerate>=1.0" "safetensors" "hf_transfer" "sentencepiece" "protobuf" "gguf" "peft==0.19.1"

echo "=== [2/2] downloads (per-model, tolerate individual failures) ==="
python3 - <<'PY'
import os, traceback
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import hf_hub_download, snapshot_download


def step(name, fn):
    try:
        fn()
        print(f"OK   {name}", flush=True)
    except Exception:
        print(f"FAIL {name}: {traceback.format_exc().splitlines()[-1][:160]}", flush=True)


step("qwen2511-gguf", lambda: hf_hub_download(
    "unsloth/Qwen-Image-Edit-2511-GGUF", "Qwen-Image-Edit-2511-Q4_K_M.gguf", local_dir="/weights/q2511-gguf"))
step("qwen2511-lightning", lambda: hf_hub_download(
    "lightx2v/Qwen-Image-Edit-2511-Lightning",
    "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", local_dir="/weights/q2511-lightning"))
step("qwen2511-pipeline", lambda: snapshot_download(
    "Qwen/Qwen-Image-Edit-2511", local_dir="/weights/Qwen-Image-Edit-2511",
    ignore_patterns=["transformer/*.safetensors"]))
step("qwen2511-tfconfig", lambda: hf_hub_download(
    "Qwen/Qwen-Image-Edit-2511", "transformer/config.json", local_dir="/weights/Qwen-Image-Edit-2511"))
step("klein4b", lambda: snapshot_download(
    "black-forest-labs/FLUX.2-klein-4B", local_dir="/weights/klein4b"))
step("longcat-edit", lambda: snapshot_download(
    "meituan-longcat/LongCat-Image-Edit", local_dir="/weights/longcat-edit"))
step("longcat-edit-turbo", lambda: snapshot_download(
    "meituan-longcat/LongCat-Image-Edit-Turbo", local_dir="/weights/longcat-edit-turbo"))
PY

df -h / | tail -1
echo "### BAKE SETUP DONE ###"
