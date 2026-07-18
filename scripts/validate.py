"""Scratch-pod validation: load Z-Image Turbo, time real generations, measure VRAM.

Run on the pod with the weights present:
    ZIMAGE_MODEL_DIR=/weights/Z-Image-Turbo python validate.py
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")

import torch  # noqa: E402
from engine import generate, load_pipeline  # noqa: E402

print(">> loading pipeline (fp32 shards -> bf16) ...", flush=True)
t0 = time.time()
load_pipeline()
print(f">> load_time_s={time.time() - t0:.1f}", flush=True)
torch.cuda.reset_peak_memory_stats()

CASES = [
    # (label, prompt, w, h, steps, seed)
    ("portrait-1024-s8", "a photorealistic portrait of an astronaut on a beach at golden hour, 85mm", 1024, 1024, 8, 42),
    ("portrait-1024-s9", "a photorealistic portrait of an astronaut on a beach at golden hour, 85mm", 1024, 1024, 9, 42),
    ("iso-1024-s8", "a cozy isometric cabin in the woods, cute stylized 3d render, soft light", 1024, 1024, 8, 7),
    ("thumb-1280x720-s8", "bold youtube thumbnail: shocked man pointing at a glowing green chart, high contrast", 1280, 720, 8, 3),
    ("text-1024-s8", "a neon shop sign that reads 'ELEVATE', cinematic, bokeh background", 1024, 1024, 8, 5),
]

# Warmup (first gen pays allocation/compile cost — exclude from timing).
print(">> warmup ...", flush=True)
generate(prompt="warmup", width=1024, height=1024, steps=8, seed=1)
torch.cuda.synchronize()

print(">> timed runs:", flush=True)
for label, prompt, w, h, steps, seed in CASES:
    torch.cuda.synchronize()
    t = time.time()
    imgs, meta = generate(prompt=prompt, width=w, height=h, steps=steps, seed=seed)
    torch.cuda.synchronize()
    dt = time.time() - t
    fn = f"/root/val_{label}.png"
    imgs[0].save(fn)
    print(f"   {dt:6.2f}s  {w}x{h} steps={steps}  {label}", flush=True)

peak = torch.cuda.max_memory_allocated() / 1e9
resv = torch.cuda.max_memory_reserved() / 1e9
print(f">> PEAK_VRAM_alloc_GB={peak:.2f}  reserved_GB={resv:.2f}", flush=True)
print(">> done", flush=True)
