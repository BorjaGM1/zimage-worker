"""Download the Z-Image-Turbo weights + the LoRA style catalog to the network volume.

Used two ways:
  1. Populate a RunPod network volume ONCE (run this on any pod with the volume mounted at
     /runpod-volume, then every worker loads from it — no re-download per cold start).
  2. Bake into the image (uncomment the step in the Dockerfile).

Weights + all catalog LoRAs are Apache-2.0 — no HF auth/token needed. Base ~33 GB fp32; the 9
LoRAs are a few hundred MB total. LoRAs land at ZIMAGE_LORA_DIR as <key>.safetensors so engine.py
finds them by catalog key.
"""
import json
import os
import shutil

from huggingface_hub import hf_hub_download, snapshot_download

MODEL_ID = os.getenv("ZIMAGE_MODEL_ID", "Tongyi-MAI/Z-Image-Turbo")
DEST = os.getenv("ZIMAGE_MODEL_DIR", "/runpod-volume/Z-Image-Turbo")
LORA_DIR = os.getenv("ZIMAGE_LORA_DIR", "/runpod-volume/loras")
_HERE = os.path.dirname(os.path.abspath(__file__))


def _download_loras():
    """Fetch each catalog LoRA's exact file → LORA_DIR/<key>.safetensors (per loras.json)."""
    catalog = json.load(open(os.path.join(_HERE, "loras.json")))
    os.makedirs(LORA_DIR, exist_ok=True)
    for key, meta in catalog.get("styles", {}).items():
        repo, fname = meta.get("repo"), meta.get("file")
        if not repo or not fname:
            continue  # "default" has no file
        dst = os.path.join(LORA_DIR, f"{key}.safetensors")
        if os.path.isfile(dst):
            print(f"  lora {key}: present", flush=True)
            continue
        src = hf_hub_download(repo_id=repo, filename=fname)
        shutil.copy(src, dst)
        print(f"  lora {key} <- {repo}::{fname}", flush=True)


def main():
    os.makedirs(DEST, exist_ok=True)
    print(f"Downloading {MODEL_ID} -> {DEST} (~33 GB, one-time) ...", flush=True)
    path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=DEST,
        ignore_patterns=["*.onnx", "*.pth", "original/*", "*.md"],
    )
    print(f"Base done: {path}", flush=True)
    print(f"Downloading LoRA catalog -> {LORA_DIR} ...", flush=True)
    _download_loras()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
