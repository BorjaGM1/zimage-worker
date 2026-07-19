"""Z-Image Turbo inference engine — transport-agnostic.

Loads the model ONCE and exposes generate(). Kept independent of RunPod so the same
core can back a serverless handler (handler.py) OR a FastAPI pod server later, with no
change to the inference path.

Two modes:
  - LoRA mode (prod default, ZIMAGE_LORA=1): fp8 base + a single hot-swap LoRA "slot" seeded
    with a zero-LoRA ("Default" = no effect), block-level fullgraph/dynamic compile, all 3
    aspect ratios warm-compiled at startup. Per request: hot-swap the requested style into the
    slot (recompile-free — all catalog LoRAs share the same 240 modules) and inject its trigger
    word. This is the recipe validated on an RTX 4000 Ada (see DEPLOY.md / LORAS.md).
  - Base mode (ZIMAGE_LORA=0): plain bf16 pipeline, no LoRA. Handy for a quick scratch test.

Model facts (verified against the HF card `Tongyi-MAI/Z-Image-Turbo`, 2026-07):
  - diffusers>=0.38.0 ships `ZImagePipeline` natively.
  - Turbo is distilled WITHOUT CFG -> guidance_scale MUST be 0.0 (negative_prompt is a no-op).
  - ~8 steps is the point; height/width divisible by 16.
"""
import json
import os
import threading

import torch

MODEL_DIR = os.getenv("ZIMAGE_MODEL_DIR", "/runpod-volume/Z-Image-Turbo")
MODEL_ID = os.getenv("ZIMAGE_MODEL_ID", "Tongyi-MAI/Z-Image-Turbo")

DEFAULT_STEPS = int(os.getenv("ZIMAGE_STEPS", "8"))
DEFAULT_GUIDANCE = float(os.getenv("ZIMAGE_GUIDANCE", "0.0"))
DEFAULT_SIZE = int(os.getenv("ZIMAGE_SIZE", "1024"))
MAX_SIZE = int(os.getenv("ZIMAGE_MAX_SIZE", "1536"))
MAX_STEPS = int(os.getenv("ZIMAGE_MAX_STEPS", "20"))
MAX_IMAGES = int(os.getenv("ZIMAGE_MAX_IMAGES", "4"))

# Supported aspect ratios → (w, h). All divisible by 16 and held at ~1 MP so quality/latency stay
# even. In LoRA mode these are the ONLY resolutions warm-compiled at startup → recompile-free.
ASPECT_RATIOS = {
    "16:9": (1344, 768),   # thumbnails
    "1:1": (1024, 1024),   # profile pics / square
    "9:16": (768, 1344),   # shorts / vertical
}
DEFAULT_ASPECT = os.getenv("ZIMAGE_ASPECT", "1:1")

# --- LoRA config ---
_HERE = os.path.dirname(os.path.abspath(__file__))
LORA_DIR = os.getenv("ZIMAGE_LORA_DIR", "/runpod-volume/loras")
LORA_ENABLED = os.getenv("ZIMAGE_LORA", "1") == "1"
USE_FP8 = os.getenv("ZIMAGE_FP8", "1") == "1"
USE_COMPILE = os.getenv("ZIMAGE_COMPILE", "1") == "1"
DEFAULT_STYLE = "default"

_pipe = None
_lock = threading.Lock()           # guards one-time load/setup
_gen_lock = threading.Lock()       # serializes hot-swap + generate (batching gives no gain anyway)
_current_style = None


def _load_catalog() -> dict:
    """Read loras.json (next to this file). Returns {} if absent (→ base mode)."""
    path = os.path.join(_HERE, "loras.json")
    if not os.path.isfile(path):
        return {}
    return json.load(open(path))


CATALOG = _load_catalog()
STYLES = CATALOG.get("styles", {})
TARGET_RANK = int(CATALOG.get("target_rank", 128))
# LoRA mode only makes sense with a catalog present.
LORA_ENABLED = LORA_ENABLED and bool(STYLES)


def list_styles() -> list[dict]:
    """Public style list for the UI/API: [{key, label, has_trigger}]. Default always first."""
    if not STYLES:
        return [{"key": DEFAULT_STYLE, "label": "Default", "has_trigger": False}]
    order = [DEFAULT_STYLE] + [k for k in STYLES if k != DEFAULT_STYLE]
    return [{"key": k, "label": STYLES[k].get("label", k),
             "has_trigger": bool(STYLES[k].get("trigger"))} for k in order if k in STYLES]


def _resolve_source() -> str:
    return MODEL_DIR if os.path.isdir(MODEL_DIR) else MODEL_ID


def _lora_path(key: str) -> str:
    return os.path.join(LORA_DIR, f"{key}.safetensors")


def _build_zero_lora() -> str:
    """A zero-LoRA (lora_B/up = 0 → identity) built from any catalog LoRA. This is 'Default' AND
    the seed adapter the slot is compiled around (all catalog LoRAs share its 240 modules)."""
    from safetensors.torch import load_file, save_file

    zero_path = os.path.join(LORA_DIR, "_zero.safetensors")
    if os.path.isfile(zero_path):
        return zero_path
    seed_key = next(k for k, v in STYLES.items() if v.get("file"))
    sd = load_file(_lora_path(seed_key))
    zero = {k: (torch.zeros_like(v) if (".lora_up." in k or ".lora_B." in k) else v.clone())
            for k, v in sd.items()}
    os.makedirs(LORA_DIR, exist_ok=True)
    save_file(zero, zero_path)
    return zero_path


def _quantize_fp8(pipe):
    """fp8-dynamic on the DiT (real fp8 matmul on Ada+), fp8-weight-only on the text encoder.
    Guards LoRA layers (`lora_`) so the bf16 LoRA delta rides on top of the fp8 base."""
    import torch.nn as nn
    try:  # torchao >=0.17 Config API
        from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig as DynFP8,
                                           Float8WeightOnlyConfig as WOFP8, quantize_)
        dyn, wo = DynFP8(), WOFP8()
    except ImportError:  # torchao 0.9 function API
        from torchao.quantization import (float8_dynamic_activation_float8_weight as DynFP8,
                                           float8_weight_only as WOFP8, quantize_)
        dyn, wo = DynFP8(), WOFP8()

    def keep(m, name):
        return isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024 and "lora_" not in name

    quantize_(pipe.transformer, dyn, filter_fn=keep)
    quantize_(pipe.text_encoder, wo)


def _compile_blocks(pipe):
    """Block-level fullgraph/dynamic compile — the closed-gate recipe. Compiles the heavy blocks
    IN-PLACE (never reassignment, so LoRA hot-swap adapter tracking survives) after applying the
    real-valued RoPE patch (removes the complex graph break so dynamic shapes propagate)."""
    import torch._dynamo

    import rope_patch
    rope_patch.apply()
    torch._dynamo.config.cache_size_limit = 512
    n = 0
    for attr in ("noise_refiner", "context_refiner", "layers"):
        ml = getattr(pipe.transformer, attr, None)
        if ml is None:
            continue
        for i in range(len(ml)):
            ml[i].compile(mode="default", fullgraph=True, dynamic=True)
            n += 1
    return n


def load_pipeline():
    """Idempotent, thread-safe one-time load + (LoRA-mode) setup. Returns the pipeline on CUDA."""
    global _pipe, _current_style
    if _pipe is not None:
        return _pipe
    with _lock:
        if _pipe is not None:
            return _pipe
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(
            _resolve_source(), torch_dtype=torch.bfloat16, low_cpu_mem_usage=False,
        )

        if not LORA_ENABLED:
            # Base mode: plain bf16 (scratch/testing). ZIMAGE_OFFLOAD=1 fits a 24 GB card ~3× slower.
            if os.getenv("ZIMAGE_OFFLOAD", "0") == "1":
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            _pipe = pipe
            _current_style = None
            return _pipe

        # --- LoRA mode: hot-swap slot + fp8 + compile + warm (order matters, see recipe) ---
        zero_path = _build_zero_lora()
        pipe.enable_lora_hotswap(target_rank=TARGET_RANK)
        pipe.load_lora_weights(zero_path, adapter_name="slot")   # seed BEFORE fp8 (load-first-then-quantize)
        if USE_FP8:
            _quantize_fp8(pipe)
        pipe.to("cuda")
        if USE_COMPILE:
            _compile_blocks(pipe)
        _pipe = pipe
        _current_style = DEFAULT_STYLE
        _warm(pipe)
        return _pipe


def _warm(pipe):
    """Warm-compile every supported resolution on the zero slot so real requests never recompile
    (resolution is a separate recompile axis from prompt length)."""
    if not USE_COMPILE:
        return
    for w, h in ASPECT_RATIOS.values():
        pipe(prompt="warmup", width=w, height=h, num_inference_steps=DEFAULT_STEPS,
             guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(0))
    torch.cuda.synchronize()


def _hotswap(style: str):
    """Swap the requested style into the single slot. Caller holds _gen_lock. After compile the
    ONLY adapter op allowed is load_lora_weights(hotswap=True) — never set_adapters/enable/disable."""
    global _current_style
    if style == _current_style:
        return
    path = _lora_path(style) if STYLES.get(style, {}).get("file") else _build_zero_lora()
    _pipe.load_lora_weights(path, adapter_name="slot", hotswap=True)
    _current_style = style


def _apply_trigger(prompt: str, style: str) -> str:
    trig = STYLES.get(style, {}).get("trigger")
    return f"{trig}, {prompt}" if trig else prompt


def _snap16(value: int, lo: int = 16, hi: int = MAX_SIZE) -> int:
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
    style: str = DEFAULT_STYLE,
):
    """Generate images. Returns (list[PIL.Image], meta dict). Raises on bad input.

    style   — one of the loras.json keys (LoRA mode); its trigger word is auto-injected. Ignored
              in base mode.
    aspect_ratio — "16:9"/"1:1"/"9:16"; wins over raw width/height and stays recompile-free.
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

    if LORA_ENABLED and style not in STYLES:
        raise ValueError(f"unknown style (expected one of {list(STYLES)})")
    full_prompt = _apply_trigger(str(prompt), style) if LORA_ENABLED else str(prompt)

    def _one(sd):
        gen = torch.Generator("cuda").manual_seed(int(sd)) if sd is not None else None
        return pipe(prompt=full_prompt, negative_prompt=negative_prompt, width=w, height=h,
                    num_inference_steps=s, guidance_scale=float(guidance_scale),
                    num_images_per_prompt=1, generator=gen).images[0]

    images = []
    with _gen_lock:
        if LORA_ENABLED:
            _hotswap(style)
        # Loop per-image so the batch dim stays 1 (a compiled graph is shape-specific; varying the
        # image count would recompile). Batching gives no throughput gain here anyway.
        for i in range(n):
            images.append(_one(None if seed is None else int(seed) + i))

    meta = {
        "width": w, "height": h, "aspect_ratio": aspect_ratio,
        "steps": s, "guidance_scale": float(guidance_scale), "seed": seed,
        "style": style if LORA_ENABLED else None,
        "count": len(images), "source": _resolve_source(),
    }
    return images, meta
