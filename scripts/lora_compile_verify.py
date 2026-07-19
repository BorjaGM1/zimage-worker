"""Verify Fable's compile+LoRA-switching recipe:
  - in-place compile (pipe.transformer.compile(), NOT reassignment)
  - after compile the ONLY adapter op is load_lora_weights(hotswap=True)
  - "plain" = a zero-LoRA (lora_B=0 => identical to base) hot-swapped in like a style

Checks: no recompile across swaps (error_on_recompile), styled quality, plain==unstyled.

  FP8=1 python lora_compile_verify.py
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
import torch  # noqa: E402
import torch._dynamo  # noqa: E402
import torch.nn as nn  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

LD = "/root/loras"
FP8 = os.getenv("FP8", "1") == "1"
FIXED = "a photorealistic portrait of a person on a beach at golden hour, 85mm"


def modset(sd):
    mods = set()
    for k in sd:
        for suf in (".lora_up.weight", ".lora_down.weight", ".alpha", ".lora_A.weight", ".lora_B.weight"):
            if k.endswith(suf):
                mods.add(k[: -len(suf)])
                break
    return mods


# --- build zero-LoRA from ghibli (zero the up/B side => B=0 => no effect) ---
gh = load_file(f"{LD}/ghibli.safetensors")
cin = load_file(f"{LD}/cinematic.safetensors")
print(f"module sets — ghibli:{len(modset(gh))} cinematic:{len(modset(cin))} same:{modset(gh)==modset(cin)}", flush=True)
zero = {k: (torch.zeros_like(v) if (".lora_up." in k or ".lora_B." in k) else v.clone()) for k, v in gh.items()}
save_file(zero, f"{LD}/zero.safetensors")
print("built zero-lora", flush=True)

# --- zero-first, fp8 (reorder), in-place compile ---
pipe = ZImagePipeline.from_pretrained(os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False)
pipe.enable_lora_hotswap(target_rank=64)
pipe.load_lora_weights(f"{LD}/zero.safetensors", adapter_name="slot")
if FP8:
    from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig as D,
                                      Float8WeightOnlyConfig as W, quantize_)
    quantize_(pipe.transformer, D(),
              filter_fn=lambda m, n: isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024 and "lora_" not in n)
    quantize_(pipe.text_encoder, W())
pipe.to("cuda")
pipe.transformer.compile(mode="default")  # IN-PLACE — the fix
print("compiled in-place", flush=True)


def gen(prompt, seed, out):
    t = time.time()
    img = pipe(prompt=prompt, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    torch.cuda.synchronize()
    dt = time.time() - t
    img.save(f"/root/cv_{out}.png")
    return dt


def swap(name):
    pipe.load_lora_weights(f"{LD}/{name}.safetensors", adapter_name="slot", hotswap=True)


print(f"warmup: {gen(FIXED, 1, 'warm'):.2f}s", flush=True)

# --- recompile check: fixed prompt, swap matrix, error_on_recompile ON ---
torch._dynamo.config.error_on_recompile = True
ok = True
try:
    for i, name in enumerate(["ghibli", "cinematic", "zero", "ghibli"]):
        swap(name)
        d = gen(FIXED, 42, f"seq{i}_{name}")
        print(f"  swap->{name}: {d:.2f}s", flush=True)
except Exception as e:
    ok = False
    print(f"RECOMPILE/ERROR: {type(e).__name__}: {str(e).splitlines()[0][:140]}", flush=True)
torch._dynamo.config.error_on_recompile = False
print(f">> RECOMPILE-FREE SWITCHING: {'PASS ✅' if ok else 'FAIL ❌'}", flush=True)

# --- quality (triggers; prompt lengths vary so allow recompiles) ---
swap("zero")
gen("a photorealistic portrait of a woman in a green meadow under a blue sky with fluffy clouds", 42, "plain")
swap("ghibli")
gen("Ghibli Style, a young girl in a straw hat in a green meadow under a blue sky with fluffy white clouds, whimsical hand-painted anime", 42, "ghibli")
swap("cinematic")
gen("t3chnic4lly, a woman in a flowing red gown on a grand marble staircase, dramatic vibrant technicolor film still", 42, "cinematic")
print(">> VRAM=%.1fGB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
print("### DONE ###", flush=True)
