"""Discovery + sample run for the v1 Batman image LoRA catalog (loras.json).

Goals (EAGER, fast — no fp8/compile; that's the separate recompile-free proof run):
  1. Download each catalog LoRA, auto-pick its .safetensors, record filename + rank + module set.
  2. Report whether all LoRAs target the SAME module set (decides how simple the hot-swap slot is).
  3. Render ONE sample image per style on a common subject (+ trigger injected) for quality approval.

  python lora_catalog_validate.py    (expects /root/loras.json, weights at /weights/Z-Image-Turbo)

Writes /root/val_<key>.png per style and prints a summary table + module-set verdict.
"""
import json
import os
import shutil

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
import torch  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402
from huggingface_hub import hf_hub_download, list_repo_files  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

LD = "/root/loras"
os.makedirs(LD, exist_ok=True)
SUBJECT = "a corgi wearing sunglasses riding a skateboard down a city street"
CATALOG = json.load(open("/root/loras.json"))["styles"]


def pick_safetensors(repo):
    files = [f for f in list_repo_files(repo) if f.endswith(".safetensors")]
    files.sort(key=lambda f: (f.count("/"), len(f)))  # prefer top-level, shortest
    return files[0]


def modset_and_rank(sd):
    mods, rank = set(), None
    for k, v in sd.items():
        for suf in (".lora_down.weight", ".lora_A.weight"):
            if k.endswith(suf):
                mods.add(k[: -len(suf)])
                if rank is None:
                    rank = v.shape[0]
                break
        for suf in (".lora_up.weight", ".lora_B.weight"):
            if k.endswith(suf):
                mods.add(k[: -len(suf)])
                break
    return mods, rank


# --- Phase 1: download + inspect ---
info = {}
for key, meta in CATALOG.items():
    repo = meta.get("repo")
    if not repo:
        continue
    try:
        fname = pick_safetensors(repo)
        src = hf_hub_download(repo, fname)
        dst = f"{LD}/{key}.safetensors"
        shutil.copy(src, dst)
        mods, rank = modset_and_rank(load_file(dst))
        info[key] = {"file": fname, "rank": rank, "modules": mods}
        print(f"[dl] {key:10s} rank={rank} |mods|={len(mods)} file={fname}", flush=True)
    except Exception as e:
        print(f"[dl] {key:10s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)

# module-set verdict
sets = [v["modules"] for v in info.values()]
all_same = all(s == sets[0] for s in sets) if sets else False
union = set().union(*sets) if sets else set()
print(f"\n>> MODULE SETS ALL IDENTICAL: {all_same}  (union={len(union)}, ranks={{k: v['rank'] for k, v in info.items()}})", flush=True)
print(">> per-style vs union (missing modules):", flush=True)
for k, v in info.items():
    miss = len(union - v["modules"])
    print(f"     {k:10s} has {len(v['modules']):3d}, missing {miss} of union", flush=True)

# --- Phase 2: fp8 + hot-swap per-style samples (fits the 20 GB card; fp8 is visually lossless) ---
# All styles share the same 240 modules, so the production recipe works directly: seed a zero-LoRA
# (union of those 240, lora_B=0 → no-op "default"), fp8-quantize the base UNDER it (load-first-then-
# quantize), then hot-swap each style into the one slot. target_rank = max catalog rank.
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig as D,  # noqa: E402
                                  Float8WeightOnlyConfig as W, quantize_)

seed_key = next(iter(info))
seed_sd = load_file(f"{LD}/{seed_key}.safetensors")
zero = {k: (torch.zeros_like(v) if (".lora_up." in k or ".lora_B." in k) else v.clone()) for k, v in seed_sd.items()}
save_file(zero, f"{LD}/zero.safetensors")
maxrank = max(v["rank"] for v in info.values())
print(f"\n>> fp8 + hot-swap sampling (target_rank={maxrank})", flush=True)

pipe = ZImagePipeline.from_pretrained(os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False)
pipe.enable_lora_hotswap(target_rank=maxrank)
pipe.load_lora_weights(f"{LD}/zero.safetensors", adapter_name="slot")
quantize_(pipe.transformer, D(),
          filter_fn=lambda m, n: isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024 and "lora_" not in n)
quantize_(pipe.text_encoder, W())
pipe.to("cuda")


def gen(prompt, out, seed=42):
    img = pipe(prompt=prompt, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    img.save(f"/root/{out}.png")


print(">> rendering samples...", flush=True)
for key, meta in CATALOG.items():
    trig = meta.get("trigger")
    prompt = f"{trig}, {SUBJECT}" if trig else SUBJECT
    try:
        # default = keep the zero-LoRA (no effect); styles = hot-swap in
        if meta.get("repo") and key in info:
            pipe.load_lora_weights(f"{LD}/{key}.safetensors", adapter_name="slot", hotswap=True)
        gen(prompt, f"val_{key}")
        print(f"   {key:10s} ✅  prompt=\"{prompt[:60]}\"", flush=True)
    except Exception as e:
        print(f"   {key:10s} ❌ {type(e).__name__}: {str(e).splitlines()[0][:110]}", flush=True)

print(">> VRAM=%.1fGB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
print("### DONE ###", flush=True)
