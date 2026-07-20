"""Phase A: Z-Image img2img validation on the PRODUCTION stack recipe.

Questions:
  1. Does diffusers git-main + fp8 + RoPE-patch + block-compile + LoRA-hotswap still work? (stack bump gate)
  2. Is img2img recompile-free against the t2i-warmed compiled blocks? (shared transformer, same shapes)
  3. Quality grids:
     - RESTYLE: ghibli char frame -> img2img into 3d/pixel/oil/anime at strength 0.3/0.5/0.7/0.9
     - VARIATION: ghibli->ghibli same prompt, new seed, moderate strength
     - PHOTO RESTYLE: realistic frame -> cinematic at 0.5/0.8
     - STEPS: does steps=16 (effective ~6) beat steps=8 (effective ~3) at low strength
     - CONSISTENCY (t2i, prompt-only): 1 char block x 8 scenes x [ghibli, realistic]
Outputs: /root/out/*.png + /root/out/manifest.json + timing/VRAM prints.
"""
import json
import os
import sys
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
sys.path.insert(0, "/root")
import torch  # noqa: E402
import torch._dynamo  # noqa: E402
import torch.nn as nn  # noqa: E402
import rope_patch  # noqa: E402

rope_patch.apply()
from diffusers import ZImagePipeline, ZImageImg2ImgPipeline  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

torch._dynamo.config.cache_size_limit = 512
LD = "/root/loras"
OUT = "/root/out"
os.makedirs(OUT, exist_ok=True)

TRIGGERS = {"ghibli": "Ghibli Style", "anime": "anime style", "pixel": "Pixel art style.",
            "oil": "class1cpa1nt", "cinematic": "t3chnic4lly", "3d": None, "zero": None}

CHAR = ("a young boy adventurer with messy chestnut hair, a round freckled face, bright green eyes, "
        "wearing a red scarf, a mustard-yellow jacket with brass buttons, and a brown leather satchel")
SCENE0 = "standing in a sunlit meadow, full body"
SCENES = ["standing in a sunlit meadow, full body",
          "walking through a busy night market lit by paper lanterns, full body",
          "standing on a rainy city street at night, neon reflections, full body",
          "standing on a beach at sunset, full body",
          "hiking through a snowy mountain pass, full body",
          "reading in a cozy library interior, warm lamplight, full body",
          "walking down a futuristic spaceship corridor, full body",
          "sitting by a campfire in a dark forest, full body"]

manifest = []
recompiled = []  # cells where a recompile was caught


def styled(style, body):
    t = TRIGGERS.get(style)
    return f"{t}, {body}" if t else body


print("=== load pipeline (bf16 -> zero-LoRA slot -> fp8 -> cuda -> block compile) ===", flush=True)
t0 = time.time()
gh = load_file(f"{LD}/ghibli.safetensors")
zero = {k: (torch.zeros_like(v) if (".lora_up." in k or ".lora_B." in k) else v.clone()) for k, v in gh.items()}
save_file(zero, f"{LD}/zero.safetensors")

pipe = ZImagePipeline.from_pretrained(os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False)
pipe.enable_lora_hotswap(target_rank=128)
pipe.load_lora_weights(f"{LD}/zero.safetensors", adapter_name="slot")
from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig as D,  # noqa: E402
                                  Float8WeightOnlyConfig as W, quantize_)
quantize_(pipe.transformer, D(),
          filter_fn=lambda m, n: isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024 and "lora_" not in n)
quantize_(pipe.text_encoder, W())
pipe.to("cuda")

nb = 0
for attr in ("noise_refiner", "context_refiner", "layers"):
    ml = getattr(pipe.transformer, attr)
    for i in range(len(ml)):
        ml[i].compile(mode="default", fullgraph=True, dynamic=True)
        nb += 1
print(f"load+quant done in {time.time()-t0:.0f}s, compiled {nb} blocks in-place", flush=True)

print("=== build img2img pipeline from shared components ===", flush=True)
# NEVER from_pipe here: it mutates the shared fp8-quantized TE (fp32/bf16 matmul crash on the
# ORIGINAL pipe afterward) and duplicates ~2GB VRAM. Root-caused via bisect 2026-07-20.
i2i = ZImageImg2ImgPipeline(**pipe.components)

CURRENT = ["zero"]


def swap(style):
    name = "zero" if style in (None, "default", "zero") else style
    if CURRENT[0] != name:
        pipe.load_lora_weights(f"{LD}/{name}.safetensors", adapter_name="slot", hotswap=True)
        CURRENT[0] = name


def _guard(fn, tag):
    """Run gen under error_on_recompile; on recompile record it, relax, retry once."""
    try:
        return fn()
    except Exception as e:
        if "Recompile" in type(e).__name__ or "recompile" in str(e).lower():
            recompiled.append(tag)
            print(f"  !! RECOMPILE at {tag}: {str(e).splitlines()[0][:140]}", flush=True)
            torch._dynamo.config.error_on_recompile = False
            return fn()
        raise


def t2i(name, style, prompt, seed, group, meta=None):
    swap(style)
    def run():
        t = time.time()
        img = pipe(prompt=prompt, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
                   generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        torch.cuda.synchronize()
        return img, time.time() - t
    img, dt = _guard(run, name)
    img.save(f"{OUT}/{name}.png")
    manifest.append({"file": f"{name}.png", "group": group, "kind": "t2i", "style": style,
                     "prompt": prompt, "seed": seed, "secs": round(dt, 2), **(meta or {})})
    print(f"  t2i  {name:34s} [{style:9s}] {dt:5.2f}s", flush=True)
    return img


def img2img(name, style, prompt, src_img, strength, seed, group, steps=8, meta=None):
    swap(style)
    def run():
        t = time.time()
        img = i2i(prompt=prompt, image=src_img, strength=strength, num_inference_steps=steps,
                  guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        torch.cuda.synchronize()
        return img, time.time() - t
    img, dt = _guard(run, name)
    img.save(f"{OUT}/{name}.png")
    manifest.append({"file": f"{name}.png", "group": group, "kind": "img2img", "style": style,
                     "strength": strength, "steps": steps, "prompt": prompt, "seed": seed,
                     "secs": round(dt, 2), **(meta or {})})
    print(f"  i2i  {name:34s} [{style:9s}] s={strength} steps={steps} {dt:5.2f}s", flush=True)
    return img


print("=== warmup (t2i short+long, compiles blocks) ===", flush=True)
tw = time.time()
_ = t2i("warm_short", "zero", "a red apple on a wooden table", 1, "warmup")
_ = t2i("warm_long", "ghibli", styled("ghibli", CHAR + ", " + SCENES[1]), 1, "warmup")
print(f"warmup total {time.time()-tw:.0f}s", flush=True)

torch._dynamo.config.error_on_recompile = True
print("=== base frames ===", flush=True)
base_ghibli = t2i("base_ghibli", "ghibli", styled("ghibli", CHAR + ", " + SCENE0), 42, "base")
base_real = t2i("base_real", "zero", "photorealistic photo of " + CHAR + ", " + SCENE0, 42, "base")

print("=== RESTYLE grid: ghibli frame -> 4 styles x 4 strengths ===", flush=True)
for st in ["3d", "pixel", "oil", "anime"]:
    for s in [0.3, 0.5, 0.7, 0.9]:
        img2img(f"restyle_{st}_s{int(s*100)}", st, styled(st, CHAR + ", " + SCENE0),
                base_ghibli, s, 42, "restyle")

print("=== VARIATION: ghibli->ghibli new seed ===", flush=True)
for seed in [7, 99]:
    img2img(f"variation_seed{seed}", "ghibli", styled("ghibli", CHAR + ", " + SCENE0),
            base_ghibli, 0.4, seed, "variation")

print("=== PHOTO RESTYLE: real -> cinematic ===", flush=True)
for s in [0.5, 0.8]:
    img2img(f"photo_cine_s{int(s*100)}", "cinematic", styled("cinematic", CHAR + ", " + SCENE0),
            base_real, s, 42, "photo_restyle")

print("=== STEPS test: 3d @ s=0.35, steps 8 vs 16 ===", flush=True)
for steps in [8, 16]:
    img2img(f"steps_3d_s35_n{steps}", "3d", styled("3d", CHAR + ", " + SCENE0),
            base_ghibli, 0.35, 42, "steps", steps=steps)

print("=== CONSISTENCY grid (t2i prompt-only): 8 scenes x [ghibli, realistic] ===", flush=True)
for i, scene in enumerate(SCENES):
    t2i(f"consist_ghibli_{i}", "ghibli", styled("ghibli", CHAR + ", " + scene), 42, "consistency",
        meta={"scene": i})
    t2i(f"consist_real_{i}", "zero", "photorealistic photo of " + CHAR + ", " + scene, 42, "consistency",
        meta={"scene": i})

torch._dynamo.config.error_on_recompile = False
with open(f"{OUT}/manifest.json", "w") as f:
    json.dump({"cells": manifest, "recompiled": recompiled,
               "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}, f, indent=1)

print(f">> RECOMPILES CAUGHT: {len(recompiled)} {recompiled}", flush=True)
print(">> IMG2IMG RECOMPILE-FREE: %s" % ("PASS" if not any(r.startswith(('restyle', 'variation', 'photo', 'steps')) for r in recompiled) else "FAIL"), flush=True)
print(">> VRAM=%.1fGB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
print("### DONE ###", flush=True)
