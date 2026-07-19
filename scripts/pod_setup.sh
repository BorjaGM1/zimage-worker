#!/bin/bash
# One-shot pod setup for the RTX 4000 Ada fp8+LoRA measurement.
# LoRA-capable stack: torch 2.7 cu128 / torchao 0.17 / peft / diffusers 0.38 / transformers<5.
set -e
export HF_HUB_ENABLE_HF_TRANSFER=1
export PIP_ROOT_USER_ACTION=ignore

echo "=== [1/3] pip install stack ==="
pip install -q --upgrade pip
pip install -q "torch==2.7.0" "torchvision==0.22.0" --index-url https://download.pytorch.org/whl/cu128
pip install -q "torchao==0.17.0" "diffusers==0.38.0" "transformers>=4.49,<5" \
    "peft==0.19.1" "accelerate>=1.0" "safetensors" "hf_transfer" "huggingface_hub" "sentencepiece" "protobuf"

echo "=== [2/3] download weights ==="
python3 - <<'PY'
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files

d = snapshot_download("Tongyi-MAI/Z-Image-Turbo", local_dir="/weights/Z-Image-Turbo")
print("base ->", d, flush=True)

os.makedirs("/root/loras", exist_ok=True)
loras = {"ghibli": "Ttio2/Z-Image-Turbo-Ghibli-Style",
         "cinematic": "renderartist/Technically-Color-Z-Image-Turbo"}
for local, repo in loras.items():
    files = [f for f in list_repo_files(repo) if f.endswith(".safetensors")]
    # prefer a top-level lora file
    files.sort(key=lambda f: (f.count("/"), len(f)))
    src = hf_hub_download(repo, files[0])
    import shutil
    shutil.copy(src, f"/root/loras/{local}.safetensors")
    print(f"lora {local} <- {repo}::{files[0]}", flush=True)
PY

echo "=== [3/3] versions ==="
python3 -c "import torch,torchao,diffusers,peft,transformers; print('torch',torch.__version__,'torchao',torchao.__version__,'diffusers',diffusers.__version__,'peft',peft.__version__,'transformers',transformers.__version__)"
echo "### SETUP DONE ###"
