"""Throughput benchmark for the dedicated-pod deploy decision.

Measures SATURATED batched throughput (images/hr) -> $/1000 images, at full quality
(bf16, 8-step, 1024²). Sweeps batch size until VRAM-bound; optional torch.compile.

    ZIMAGE_MODEL_DIR=/weights/Z-Image-Turbo DOLLAR_PER_HR=0.35 COMPILE=1 python bench.py

Env:
    DOLLAR_PER_HR  pod on-demand rate for the $/1k calc (default 0.35)
    COMPILE        1 -> torch.compile the transformer (default 0)
    STEPS          inference steps (default 8)
    BATCHES        comma list of batch sizes to try (default 1,2,4,8,16,32)
    ITERS          timed iters per batch (default 3)
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")

import torch  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402

RATE = float(os.getenv("DOLLAR_PER_HR", "0.35"))
COMPILE = os.getenv("COMPILE", "0") == "1"
STEPS = int(os.getenv("STEPS", "8"))
BATCHES = [int(x) for x in os.getenv("BATCHES", "1,2,4,8,16,32").split(",")]
ITERS = int(os.getenv("ITERS", "3"))
MODE = os.getenv("COMPILE_MODE", "default")

QUANT = os.getenv("QUANT", "none")  # none | te_fp8 (fp8 text-encoder — fits 24 GB) | all_fp8

print(f">> load (bf16); quant={QUANT} compile={COMPILE} mode={MODE} steps={STEPS} rate=${RATE}/hr", flush=True)
pipe = ZImagePipeline.from_pretrained(
    os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
)
if QUANT in ("te_fp8", "all_fp8"):
    from torchao.quantization import float8_weight_only, quantize_

    quantize_(pipe.text_encoder, float8_weight_only())
    if QUANT == "all_fp8":
        quantize_(pipe.transformer, float8_weight_only())
pipe.to("cuda")
if COMPILE:
    pipe.transformer = torch.compile(pipe.transformer, mode=MODE, fullgraph=False)

PROMPT = "a photorealistic portrait of a person on a beach at golden hour, 85mm, cinematic"


def run(bs):
    g = torch.Generator("cuda").manual_seed(0)
    return pipe(
        prompt=[PROMPT] * bs, width=1024, height=1024,
        num_inference_steps=STEPS, guidance_scale=0.0, generator=g,
    ).images


print(">> global warmup (bs=1) ...", flush=True)
run(1)
torch.cuda.synchronize()

print(f"{'bs':>4} {'s/call':>8} {'img/s':>8} {'img/hr':>10} {'$/1k':>9} {'peakGB':>7}", flush=True)
best = None
for bs in BATCHES:
    try:
        # warm this batch shape (compile recompiles per shape)
        run(bs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        for _ in range(ITERS):
            run(bs)
        torch.cuda.synchronize()
        dt = (time.time() - t) / ITERS
        ips = bs / dt
        iph = ips * 3600
        cost = RATE / iph * 1000
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"{bs:>4} {dt:>8.2f} {ips:>8.2f} {iph:>10.0f} {cost:>9.4f} {peak:>7.1f}", flush=True)
        if best is None or cost < best[1]:
            best = (bs, cost, iph)
    except RuntimeError as e:
        msg = str(e).split("\n")[0][:80]
        print(f"{bs:>4} STOP ({type(e).__name__}: {msg})", flush=True)
        torch.cuda.empty_cache()
        break

if best:
    print(f">> BEST: bs={best[0]}  ${best[1]:.4f}/1k imgs  ({best[2]:.0f} img/hr)  @ ${RATE}/hr  compile={COMPILE}", flush=True)
