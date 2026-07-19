"""Verify Fable's fix: LoRA-first-then-quantize → fp8 base + LoRA on ONE model.

Order (the whole point): load the LoRA on the bf16 model FIRST (peft uses plain lora.Linear,
no torchao wrapper), THEN fp8-quantize the base under it (guarding lora_ layers). Base keeps the
fp8 speedup; LoRA delta rides on top in bf16; hot-swap works. NEVER merge/fuse while quantized.

  COMPILE=0/1 python lora_fp8_verify.py

Checks: plain-gen speed (LoRA off = fp8 fast), styled-gen (fp8+LoRA), hot-swap to a 2nd style,
VRAM, and saves vf_*.png (same prompts/seeds as demo_lora so we can A/B fp8 vs bf16 style quality).
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402
from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig as DynFP8,  # noqa: E402
                                  Float8WeightOnlyConfig as WOFP8, quantize_)

COMPILE = os.getenv("COMPILE", "0") == "1"
LD = "/root/loras"
# same prompts+seeds as demo_lora.py's *_0 images → direct fp8-vs-bf16 style A/B
GHIBLI_P = "Ghibli Style, a young girl in a straw hat standing in a vast green field of grass under a big blue sky with fluffy white clouds, whimsical hand-painted anime background"
CINE_P = "t3chnic4lly, a glamorous woman in a flowing red gown descending a grand marble staircase, dramatic technicolor lighting, vintage 1950s Hollywood film still, vibrant saturated colors"
PLAIN_P = "a photorealistic portrait of a person on a beach at golden hour, 85mm, cinematic"

pipe = ZImagePipeline.from_pretrained(
    os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
)

# 1) LoRA FIRST, on bf16 (establishes plain lora.Linear wrappers; enables hot-swap)
pipe.enable_lora_hotswap(target_rank=64)
pipe.load_lora_weights(f"{LD}/ghibli.safetensors", adapter_name="style")
print("1) loaded seed LoRA on bf16", flush=True)

# 2) THEN fp8-quantize the base, guarding lora_ layers
def _keep(m, name):
    return isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024 and "lora_" not in name

quantize_(pipe.transformer, DynFP8(), filter_fn=_keep)
quantize_(pipe.text_encoder, WOFP8())
pipe.to("cuda")
print("2) fp8-quantized base under the LoRA ✅ (no TorchaoLoraLinear error)", flush=True)

if COMPILE:
    pipe.transformer = torch.compile(pipe.transformer, mode="default")


def gen(prompt, seed, out):
    torch.cuda.synchronize()
    t = time.time()
    img = pipe(prompt=prompt, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    torch.cuda.synchronize()
    img.save(f"/root/vf_{out}.png")
    return time.time() - t


gen(PLAIN_P, 1, "warm")  # warmup / compile
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

# A) PLAIN — LoRA disabled → should be fp8-fast
try:
    pipe.disable_lora()
except Exception:
    pipe.set_adapters(["style"], [0.0])
dA = gen(PLAIN_P, 42, "plain")
print(f"A) PLAIN (LoRA off, fp8): {dA:.2f}s", flush=True)

# B) GHIBLI — LoRA on, fp8 base
try:
    pipe.enable_lora()
except Exception:
    pass
pipe.set_adapters(["style"], [1.0])
dB = gen(GHIBLI_P, 42, "ghibli")
print(f"B) GHIBLI (fp8 + LoRA): {dB:.2f}s", flush=True)

# C) hot-swap to cinematic on the quantized model
try:
    pipe.load_lora_weights(f"{LD}/cinematic.safetensors", adapter_name="style", hotswap=True)
    pipe.set_adapters(["style"], [1.0])
    dC = gen(CINE_P, 42, "cinematic")
    verdict = "NO-RECOMPILE" if dC < dB * 1.6 else "slow(recompile?)"
    print(f"C) CINEMATIC (hot-swap on fp8): {dC:.2f}s  {verdict}", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"C) HOTSWAP FAILED: {type(e).__name__}: {str(e).splitlines()[0][:150]}", flush=True)

print(f">> PEAK_VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
print("### DONE ###", flush=True)
