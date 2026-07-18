"""Download the Z-Image-Turbo weights to ZIMAGE_MODEL_DIR.

Used two ways:
  1. Populate a RunPod network volume ONCE (run this on any pod with the volume mounted at
     /runpod-volume, then every serverless worker loads from it — no re-download per cold start).
  2. Bake into the image (uncomment the step in the Dockerfile).

Weights are public (Apache-2.0) — no HF auth/token needed. ~33 GB fp32 on disk.
"""
import os

from huggingface_hub import snapshot_download

MODEL_ID = os.getenv("ZIMAGE_MODEL_ID", "Tongyi-MAI/Z-Image-Turbo")
DEST = os.getenv("ZIMAGE_MODEL_DIR", "/runpod-volume/Z-Image-Turbo")


def main():
    os.makedirs(DEST, exist_ok=True)
    print(f"Downloading {MODEL_ID} -> {DEST} (~33 GB, one-time) ...", flush=True)
    path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=DEST,
        # keep only what inference needs; skip the fp16/onnx/original mirrors if present
        ignore_patterns=["*.onnx", "*.pth", "original/*", "*.md"],
    )
    print(f"Done: {path}", flush=True)


if __name__ == "__main__":
    main()
