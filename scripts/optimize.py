"""Optimization experiment harness — toggle one lever at a time via env, measure + save a
quality-check image. Run many configs; compare $/1k and A/B the optq_<TAG>.png outputs.

Env:
  TAG            label for this run (also the output filename)
  STEPS          inference steps (default 8)
  QUANT          none | te_fp8 (weight-only TE, VRAM) | dyn_fp8 (fp8 MATMUL on DiT, Ada+)
  COMPILE        1 -> torch.compile transformer
  COMPILE_MODE   default | max-autotune | reduce-overhead
  FULLGRAPH      1 -> fullgraph=True (fails if graph breaks, e.g. complex RoPE)
  VAE_COMPILE    1 -> torch.compile the VAE decode
  CH_LAST_VAE    1 -> channels_last on the VAE
  ROPE_FIX       1 -> apply real-valued RoPE monkeypatch (set by rope_patch.py if present)
  DOLLAR_PER_HR  rate for $/1k (default 0.69)
  ITERS          timed iters (default 4)
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")

import torch  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402

TAG = os.getenv("TAG", "run")
STEPS = int(os.getenv("STEPS", "8"))
QUANT = os.getenv("QUANT", "none")
COMPILE = os.getenv("COMPILE", "0") == "1"
MODE = os.getenv("COMPILE_MODE", "default")
FULLGRAPH = os.getenv("FULLGRAPH", "0") == "1"
VAE_COMPILE = os.getenv("VAE_COMPILE", "0") == "1"
CH_LAST_VAE = os.getenv("CH_LAST_VAE", "0") == "1"
ROPE_FIX = os.getenv("ROPE_FIX", "0") == "1"
RATE = float(os.getenv("DOLLAR_PER_HR", "0.69"))
ITERS = int(os.getenv("ITERS", "4"))

if ROPE_FIX:
    import rope_patch  # noqa: F401  # applies the monkeypatch on import

pipe = ZImagePipeline.from_pretrained(
    os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
)

if QUANT == "te_fp8":
    from torchao.quantization import float8_weight_only, quantize_

    quantize_(pipe.text_encoder, float8_weight_only())
elif QUANT == "dyn_fp8":
    import torch.nn as nn
    from torchao.quantization import (
        float8_dynamic_activation_float8_weight,
        float8_weight_only,
        quantize_,
    )

    quantize_(pipe.text_encoder, float8_weight_only())  # TE: VRAM only

    def _big_linear(m, name):  # skip small layers / embeddings / norms (quality-safe)
        return isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024

    quantize_(pipe.transformer, float8_dynamic_activation_float8_weight(), filter_fn=_big_linear)

if CH_LAST_VAE:
    pipe.vae.to(memory_format=torch.channels_last)
pipe.to("cuda")

if COMPILE:
    pipe.transformer = torch.compile(pipe.transformer, mode=MODE, fullgraph=FULLGRAPH)
if VAE_COMPILE:
    pipe.vae.decode = torch.compile(pipe.vae.decode, mode=MODE)

PROMPT = "a photorealistic portrait of a person on a beach at golden hour, 85mm, cinematic"


def gen(seed):
    return pipe(
        prompt=PROMPT, width=1024, height=1024, num_inference_steps=STEPS,
        guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(seed),
    ).images[0]


try:
    gen(1)  # warmup / compile
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for _ in range(ITERS):
        gen(0)
    torch.cuda.synchronize()
    dt = (time.time() - t) / ITERS
    gen(42).save(f"/root/optq_{TAG}.png")  # fixed-seed quality-check image
    peak = torch.cuda.max_memory_allocated() / 1e9
    iph = 3600 / dt
    cost = RATE / iph * 1000
    print(f"RESULT TAG={TAG} steps={STEPS} quant={QUANT} compile={COMPILE}/{MODE} fg={FULLGRAPH} "
          f"vae_c={VAE_COMPILE} chlast={CH_LAST_VAE} rope={ROPE_FIX} -> "
          f"{dt:.3f}s {iph:.0f}img/hr ${cost:.4f}/1k peak={peak:.1f}GB", flush=True)
except Exception as e:
    print(f"RESULT TAG={TAG} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
