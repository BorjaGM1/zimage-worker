"""End-to-end integration proof for the real engine.py LoRA path (not a standalone recipe).

Exercises exactly what prod runs: engine.load_pipeline() (catalog → zero slot → fp8 → block
compile → warm all 3 resolutions), then engine.generate() across EVERY style × aspect ratio with
error_on_recompile enforced after warm. Proves the wired engine is recompile-free and each style
renders at each size.

  python engine_smoke.py     (weights at /weights/Z-Image-Turbo)
Saves /root/eng_<style>_<ar>.png and prints a latency matrix + recompile verdict + VRAM.
"""
import json
import os
import shutil
import sys
import time

# engine.py reads config from env AT IMPORT — set before importing it.
os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
os.environ["ZIMAGE_LORA_DIR"] = "/root/loras"
os.environ["ZIMAGE_LORA"] = "1"
os.environ["ZIMAGE_FP8"] = "1"
os.environ["ZIMAGE_COMPILE"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
sys.path.insert(0, "/root")

from huggingface_hub import hf_hub_download  # noqa: E402

# 1) ensure the full catalog is on disk where engine expects it
CATALOG = json.load(open("/root/loras.json"))["styles"]
os.makedirs("/root/loras", exist_ok=True)
for key, meta in CATALOG.items():
    if not meta.get("file"):
        continue
    dst = f"/root/loras/{key}.safetensors"
    if not os.path.isfile(dst):
        src = hf_hub_download(repo_id=meta["repo"], filename=meta["file"])
        shutil.copy(src, dst)
        print(f"[dl] {key}", flush=True)

import torch  # noqa: E402
import torch._dynamo  # noqa: E402
import engine  # noqa: E402

t = time.time()
engine.load_pipeline()  # setup + compile + warm all 3 resolutions
print(f">> load+compile+warm: {time.time() - t:.0f}s", flush=True)

# 2) matrix: every style × every aspect ratio, recompile-free after warm
torch._dynamo.config.error_on_recompile = True
ok = True
ars = list(engine.ASPECT_RATIOS)
for style in [s["key"] for s in engine.list_styles()]:
    row = []
    for ar in ars:
        try:
            t = time.time()
            imgs, meta = engine.generate(prompt="a corgi wearing sunglasses on a skateboard",
                                         style=style, aspect_ratio=ar, seed=42)
            imgs[0].save(f"/root/eng_{style}_{ar.replace(':', 'x')}.png")
            row.append(f"{ar}:{time.time() - t:.1f}s")
        except Exception as e:
            ok = False
            row.append(f"{ar}:RECOMPILE/ERR({type(e).__name__})")
            print(f"   !! {style} {ar}: {str(e).splitlines()[0][:120]}", flush=True)
    print(f"  {style:10s} " + "  ".join(row), flush=True)
torch._dynamo.config.error_on_recompile = False

print(f">> STYLES×RES RECOMPILE-FREE: {'PASS ✅' if ok else 'FAIL ❌'}", flush=True)
print(">> VRAM=%.1fGB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
print("### DONE ###", flush=True)
