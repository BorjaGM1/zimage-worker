"""FastAPI HTTP server for the Z-Image Turbo worker — the DEDICATED-POD transport.

Mirrors the CosyVoice/Batman pattern: a long-lived pod that warm-compiles once at startup and
serves over HTTP through the RunPod proxy (https://<pod>-8000.proxy.runpod.net). The voicer's
zimage_client posts here. (handler.py is the alternate RunPod-serverless transport; this is prod.)

Endpoints:
  GET  /health          -> {"ok": bool, "warm": bool, "styles": int}
  GET  /styles          -> {"styles": [{key,label,has_trigger}, ...]}
  POST /generate        -> {"images": ["<b64 png>", ...], "meta": {...}}
      body: {prompt, style?, aspect_ratio?, negative_prompt?, seed?, num_images?, steps?}

Auth: every request must carry `Authorization: <ZIMAGE_SERVER_TOKEN>` when the token is set
(the token lives in /opt/voicer/data/... on the VPS side and is passed to the pod as an env var).
"""
import base64
import io
import os
import time
import traceback

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from engine import ASPECT_RATIOS, generate, list_styles, load_pipeline

SERVER_TOKEN = os.getenv("ZIMAGE_SERVER_TOKEN", "").strip()
app = FastAPI(title="zimage-worker")
_WARM = False
_LOAD_ERROR: str | None = None   # last startup/load traceback — surfaced on the token-gated /debug


def _ensure_loras():
    """Self-provision the LoRA catalog on a WEIGHTLESS pod (no network volume): the base
    weights already fall back to the HF repo id inside engine (_resolve_source); the style
    LoRA files are fetched here (~300 MB total) so LoRA mode survives a volume-less boot."""
    from engine import LORA_DIR, STYLES
    missing = [k for k, v in STYLES.items() if v.get("file")
               and not os.path.isfile(os.path.join(LORA_DIR, f"{k}.safetensors"))]
    if missing:
        print(f"[server] fetching {len(missing)} catalog LoRA(s) -> {LORA_DIR}", flush=True)
        import download_weights
        download_weights._download_loras()


@app.on_event("startup")
def _startup():
    global _WARM, _LOAD_ERROR
    try:
        _ensure_loras()
        load_pipeline()  # in LoRA mode this compiles + warms all 3 resolutions (~8 min, one-time)
        _WARM = True
    except Exception:
        _LOAD_ERROR = traceback.format_exc()
        print(_LOAD_ERROR, flush=True)
        _WARM = False


@app.get("/debug")
def debug(authorization: str | None = Header(None)):
    """Token-gated introspection: the exact startup/load traceback (never exposed on /health)."""
    _auth(authorization)
    return {"warm": _WARM, "load_error": _LOAD_ERROR}


def _auth(authorization: str | None):
    if SERVER_TOKEN and (authorization or "").strip() != SERVER_TOKEN:
        raise HTTPException(status_code=401, detail="unauthorized")


class GenReq(BaseModel):
    prompt: str
    style: str = "default"
    aspect_ratio: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    num_images: int = 1
    steps: int | None = None


def _png_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/health")
def health():
    return {"ok": _WARM, "warm": _WARM, "styles": len(list_styles())}


@app.get("/styles")
def styles():
    return {"styles": list_styles()}


@app.post("/generate")
def gen(req: GenReq, authorization: str | None = Header(default=None)):
    _auth(authorization)
    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is required")
    t0 = time.time()
    try:
        kwargs = {"prompt": req.prompt, "style": req.style, "aspect_ratio": req.aspect_ratio,
                  "negative_prompt": req.negative_prompt, "seed": req.seed,
                  "num_images": req.num_images}
        if req.steps is not None:
            kwargs["steps"] = req.steps
        images, meta = generate(**kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        global _LOAD_ERROR
        _LOAD_ERROR = traceback.format_exc()
        print(_LOAD_ERROR, flush=True)
        raise HTTPException(status_code=500, detail="generation failed")  # sanitized
    meta["latency_s"] = round(time.time() - t0, 3)
    return {"images": [_png_b64(i) for i in images], "meta": meta}
