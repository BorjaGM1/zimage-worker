"""Z-Image Turbo inference engine — transport-agnostic.

Loads the model ONCE and exposes generate(). Kept independent of RunPod so the same
core can back a serverless handler (handler.py) OR a FastAPI pod server later, with no
change to the inference path.

Model facts (verified against the HF card `Tongyi-MAI/Z-Image-Turbo`, 2026-07):
  - diffusers>=0.38.0 ships `ZImagePipeline` natively (no ComfyUI, no custom repo).
  - Turbo is distilled WITHOUT classifier-free guidance -> guidance_scale MUST be 0.0
    (a non-zero value degrades quality, and negative_prompt is only applied when CFG>1,
    so it's effectively a no-op at guidance 0 — we still accept + forward it harmlessly).
  - ~8 inference steps is the whole point (the card shows 8-9). Default 50 in the generic
    signature would throw away the speed win.
  - height/width must be divisible by 16 (VAE x8 * patch 2) — we snap server-side.
  - bf16 weights ~= 12 GB VRAM; comfortable on a 24 GB A5000/4090.
"""
import os
import threading

import torch

# Where the weights live. On RunPod we point this at a network volume (see README) so the
# ~33 GB fp32 weights are NOT baked into the image. Falls back to the HF hub id, which makes
# diffusers download on first use — handy for a quick scratch-pod test, painful for prod.
MODEL_DIR = os.getenv("ZIMAGE_MODEL_DIR", "/runpod-volume/Z-Image-Turbo")
MODEL_ID = os.getenv("ZIMAGE_MODEL_ID", "Tongyi-MAI/Z-Image-Turbo")

# Tunable defaults (overridable per request). Turbo-correct out of the box.
DEFAULT_STEPS = int(os.getenv("ZIMAGE_STEPS", "8"))
DEFAULT_GUIDANCE = float(os.getenv("ZIMAGE_GUIDANCE", "0.0"))
DEFAULT_SIZE = int(os.getenv("ZIMAGE_SIZE", "1024"))
MAX_SIZE = int(os.getenv("ZIMAGE_MAX_SIZE", "1536"))
MAX_STEPS = int(os.getenv("ZIMAGE_MAX_STEPS", "20"))
MAX_IMAGES = int(os.getenv("ZIMAGE_MAX_IMAGES", "4"))

# Supported aspect ratios → (w, h). All divisible by 16 (VAE x8 * patch 2) and held at ~1 MP so
# quality/latency stay even across them (Z-Image Turbo is trained ~1024²). These are the ONLY
# resolutions the prod pod warm-compiles at startup, so every real request is recompile-free.
ASPECT_RATIOS = {
    "16:9": (1344, 768),   # thumbnails
    "1:1": (1024, 1024),   # profile pics / square
    "9:16": (768, 1344),   # shorts / vertical
}
DEFAULT_ASPECT = os.getenv("ZIMAGE_ASPECT", "1:1")

_pipe = None
_lock = threading.Lock()


def _resolve_source() -> str:
    """Prefer a locally-present weights dir; else fall back to the hub id."""
    if os.path.isdir(MODEL_DIR):
        return MODEL_DIR
    return MODEL_ID


def load_pipeline():
    """Idempotent, thread-safe one-time load. Returns the ZImagePipeline on CUDA."""
    global _pipe
    if _pipe is not None:
        return _pipe
    with _lock:
        if _pipe is not None:
            return _pipe
        from diffusers import ZImagePipeline

        source = _resolve_source()
        pipe = ZImagePipeline.from_pretrained(
            source,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,  # per the official card; tied to how the sharded fp32 DiT loads
        )
        # Measured (A40, 1024²/8 steps): resident bf16 peaks ~23 GB alloc / ~26 GB reserved —
        # too high for a 24 GB card (the Qwen3 text encoder is ~8 GB resident; VAE tiling isn't
        # exposed on ZImagePipeline). Full-resident is the default (target a 48 GB Ampere card at
        # ~6.4 s/img). ZIMAGE_OFFLOAD=1 fits a 24 GB card via CPU offload (~12.9 GB peak) but ~3×
        # slower (~20 s/img) — only worth it if a 24 GB card is all that's available.
        if os.getenv("ZIMAGE_OFFLOAD", "0") == "1":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        _pipe = pipe
        return _pipe


def _snap16(value: int, lo: int = 16, hi: int = MAX_SIZE) -> int:
    """Clamp to [lo, hi] and round DOWN to a multiple of 16 (required by the VAE/patch)."""
    v = max(lo, min(int(value), hi))
    return max(lo, (v // 16) * 16)


def generate(
    prompt: str,
    negative_prompt: str | None = None,
    width: int = DEFAULT_SIZE,
    height: int = DEFAULT_SIZE,
    steps: int = DEFAULT_STEPS,
    seed: int | None = None,
    num_images: int = 1,
    guidance_scale: float = DEFAULT_GUIDANCE,
    aspect_ratio: str | None = None,
):
    """Generate images. Returns (list[PIL.Image], meta dict). Raises on bad input.

    aspect_ratio (one of ASPECT_RATIOS, e.g. "16:9"/"1:1"/"9:16") takes precedence over raw
    width/height — it maps to a warm-compiled ÷16 ~1MP resolution so the request stays
    recompile-free. Raw width/height remain for ad-hoc/scratch use.
    """
    if not prompt or not str(prompt).strip():
        raise ValueError("prompt is required")

    pipe = load_pipeline()
    if aspect_ratio is not None:
        if aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"unsupported aspect_ratio (expected one of {list(ASPECT_RATIOS)})")
        w, h = ASPECT_RATIOS[aspect_ratio]
    else:
        w, h = _snap16(width), _snap16(height)
    n = max(1, min(int(num_images), MAX_IMAGES))
    s = max(1, min(int(steps), MAX_STEPS))

    generator = None
    if seed is not None:
        generator = torch.Generator("cuda").manual_seed(int(seed))

    out = pipe(
        prompt=str(prompt),
        negative_prompt=negative_prompt,  # no-op at guidance 0.0; forwarded harmlessly
        width=w,
        height=h,
        num_inference_steps=s,
        guidance_scale=float(guidance_scale),
        num_images_per_prompt=n,
        generator=generator,
    )
    meta = {
        "width": w,
        "height": h,
        "aspect_ratio": aspect_ratio,
        "steps": s,
        "guidance_scale": float(guidance_scale),
        "seed": seed,
        "count": len(out.images),
        "source": _resolve_source(),
    }
    return out.images, meta
