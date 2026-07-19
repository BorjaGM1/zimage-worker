"""Compatibility test: does LoRA compose with our fp8-dynamic + torch.compile deploy stack?

  FP8=0 COMPILE=0 python lora_test.py   # sanity: LoRA loads + changes style at all (bf16)
  FP8=1 COMPILE=0 python lora_test.py   # risk 1: LoRA applies on an fp8-quantized base
  FP8=1 COMPILE=1 python lora_test.py   # risk 2: full stack + hot-swap without recompile

Saves lora_<tag>.png for visual style verification. Prints PASS/FAIL + timings; a hot-swap
that avoids recompile shows the 2nd-LoRA gen ~= the 1st (not a multi-second recompile).
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402

FP8 = os.getenv("FP8", "1") == "1"
DO_COMPILE = os.getenv("COMPILE", "1") == "1"
TARGET_RANK = int(os.getenv("TARGET_RANK", "64"))
LD = "/root/loras"
P = "a photorealistic portrait of a person on a beach at golden hour, 85mm, cinematic"
tag = f"fp8{int(FP8)}_c{int(DO_COMPILE)}"
print(f">> FP8={FP8} COMPILE={DO_COMPILE} target_rank={TARGET_RANK}", flush=True)

pipe = ZImagePipeline.from_pretrained(
    os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
)

if FP8:
    from torchao.quantization import quantize_
    try:  # torchao >= 0.16 Config API
        from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig as _Dyn,
                                          Float8WeightOnlyConfig as _WO)
        dyn, wo = _Dyn(), _WO()
    except ImportError:  # torchao 0.9 function API
        from torchao.quantization import (float8_dynamic_activation_float8_weight as _d,
                                          float8_weight_only as _w)
        dyn, wo = _d(), _w()
    quantize_(pipe.text_encoder, wo)
    quantize_(pipe.transformer, dyn,
              filter_fn=lambda m, n: isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024)
    print("FP8 quantized base", flush=True)

pipe.to("cuda")


def gen(seed, out):
    torch.cuda.synchronize()
    t = time.time()
    img = pipe(prompt=P, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    torch.cuda.synchronize()
    img.save(f"/root/lora_{tag}_{out}.png")
    return time.time() - t


print(f"BASE (no lora): {gen(42, 'base'):.2f}s", flush=True)

# enable hot-swap BEFORE loading the first adapter (pads ranks to target_rank)
try:
    pipe.enable_lora_hotswap(target_rank=TARGET_RANK)
    print("enable_lora_hotswap OK", flush=True)
except Exception as e:
    print(f"enable_lora_hotswap MISSING/FAILED: {type(e).__name__}: {str(e)[:100]}", flush=True)

# risk 1: load LoRA A onto the (quantized) base
try:
    pipe.load_lora_weights(f"{LD}/ghibli.safetensors", adapter_name="style")
    pipe.set_adapters(["style"], [1.0])
    print("LOAD ghibli OK", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"LOAD ghibli FAILED: {type(e).__name__}: {str(e).splitlines()[0][:140]}", flush=True)
    raise SystemExit

if DO_COMPILE:
    pipe.transformer = torch.compile(pipe.transformer, mode="default")

try:
    dw = gen(42, "ghibli_warm")   # includes compile
    dg = gen(7, "ghibli")          # warm
    print(f"GHIBLI applied: warm gen={dg:.2f}s (compile+warmup was {dw:.2f}s)", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"GHIBLI gen FAILED: {type(e).__name__}: {str(e).splitlines()[0][:140]}", flush=True)
    raise SystemExit

# risk 2: hot-swap to a different LoRA — should NOT recompile (fast 2nd gen)
try:
    pipe.load_lora_weights(f"{LD}/cinematic.safetensors", adapter_name="style", hotswap=True)
    pipe.set_adapters(["style"], [1.0])
    dh = gen(7, "cinematic_afterswap")
    verdict = "NO-RECOMPILE ✅" if dh < dg * 1.6 else "RECOMPILED ⚠️"
    print(f"HOTSWAP ghibli->cinematic: gen={dh:.2f}s vs warm {dg:.2f}s  {verdict}", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"HOTSWAP FAILED: {type(e).__name__}: {str(e).splitlines()[0][:140]}", flush=True)
