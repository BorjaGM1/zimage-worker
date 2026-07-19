"""RunPod serverless handler for Z-Image Turbo.

Contract (job-based, mirrors the RunPod serverless shape):

    { "input": {
        "prompt": "a photorealistic ...",   # required
        "negative_prompt": null,             # optional (no-op at guidance 0)
        "width": 1024, "height": 1024,        # optional, snapped to /16
        "steps": 8,                           # optional
        "guidance_scale": 0.0,                # optional; keep 0 for Turbo
        "seed": 12345,                        # optional; omit for random
        "num_images": 1                       # optional (<= MAX_IMAGES)
    } }

Returns:  { "images": ["<base64 png>", ...], "meta": {...} }
On error: { "error": "<message>" }   (sanitized — no internal paths/model ids leaked)
"""
import base64
import io
import time
import traceback

import runpod

from engine import generate, load_pipeline

# Warm the model at container start so the first real request isn't a cold model load.
try:
    load_pipeline()
    _WARM = True
except Exception:  # noqa: BLE001 — surface at request time instead of crash-looping the worker
    traceback.print_exc()
    _WARM = False


def _png_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def handler(job):
    inp = (job or {}).get("input") or {}

    # Lightweight metadata op for the UI/API to populate the style sub-select.
    if inp.get("op") == "list_styles":
        from engine import list_styles
        return {"styles": list_styles()}

    prompt = inp.get("prompt")
    if not prompt:
        return {"error": "prompt is required"}

    t0 = time.time()
    try:
        images, meta = generate(
            prompt=prompt,
            negative_prompt=inp.get("negative_prompt"),
            width=inp.get("width", 1024),
            height=inp.get("height", 1024),
            aspect_ratio=inp.get("aspect_ratio"),  # "16:9"/"1:1"/"9:16"; wins over width/height
            steps=inp.get("steps", 8),
            seed=inp.get("seed"),
            num_images=inp.get("num_images", 1),
            guidance_scale=inp.get("guidance_scale", 0.0),
            style=inp.get("style", "default"),     # loras.json key; trigger auto-injected
        )
    except ValueError as e:
        return {"error": str(e)}
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        # Do not leak internals (paths, model ids, stack) to the caller.
        return {"error": "generation failed"}

    meta["latency_s"] = round(time.time() - t0, 3)
    return {"images": [_png_b64(i) for i in images], "meta": meta}


runpod.serverless.start({"handler": handler})
