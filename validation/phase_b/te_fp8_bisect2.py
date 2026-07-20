"""Bisect round 2: the two excluded ingredients — from_pipe and block-compile registration.
Variants:
  frompipe_pipe : full ctx + ZImageImg2ImgPipeline.from_pipe(pipe), then call pipe (t2i)
  frompipe_i2i  : same, but call the i2i pipeline
  components_i2i: full ctx + ZImageImg2ImgPipeline(**pipe.components), call i2i  <- the from_pipe-free path
  compile_pipe  : full ctx + in-place block compile registration, then call pipe
"""
import os
import subprocess
import sys

BODY = r'''
import os, sys, traceback
import torch, torch.nn as nn
sys.path.insert(0, "/root")
VARIANT = os.environ["VARIANT"]

import rope_patch; rope_patch.apply()
from diffusers import ZImagePipeline, ZImageImg2ImgPipeline
from torchao.quantization import (Float8DynamicActivationFloat8WeightConfig as D,
                                  Float8WeightOnlyConfig as W, quantize_)

torch._dynamo.config.cache_size_limit = 512
pipe = ZImagePipeline.from_pretrained("/weights/Z-Image-Turbo", torch_dtype=torch.bfloat16, low_cpu_mem_usage=False)
pipe.enable_lora_hotswap(target_rank=128)
pipe.load_lora_weights("/root/loras/zero.safetensors", adapter_name="slot")
quantize_(pipe.transformer, D(),
          filter_fn=lambda m, n: isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 1024 and "lora_" not in n)
quantize_(pipe.text_encoder, W())
pipe.to("cuda")
print(f"  vram after to(cuda): {torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

target = pipe
if VARIANT.startswith("frompipe"):
    i2i = ZImageImg2ImgPipeline.from_pipe(pipe)
    print(f"  vram after from_pipe: {torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
    print(f"  te shared: {i2i.text_encoder is pipe.text_encoder} | dit shared: {i2i.transformer is pipe.transformer}", flush=True)
    if VARIANT == "frompipe_i2i":
        target = i2i
elif VARIANT == "components_i2i":
    i2i = ZImageImg2ImgPipeline(**pipe.components)
    print(f"  vram after components: {torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
    print(f"  te shared: {i2i.text_encoder is pipe.text_encoder}", flush=True)
    target = i2i
elif VARIANT == "compile_pipe":
    for attr in ("noise_refiner", "context_refiner", "layers"):
        ml = getattr(pipe.transformer, attr)
        for i in range(len(ml)):
            ml[i].compile(mode="default", fullgraph=True, dynamic=True)

try:
    if target is pipe:
        img = pipe(prompt="a red apple", width=512, height=512, num_inference_steps=1, guidance_scale=0.0,
                   generator=torch.Generator("cuda").manual_seed(1)).images[0]
    else:
        from PIL import Image
        src = Image.new("RGB", (512, 512), (128, 140, 90))
        img = target(prompt="a red apple", image=src, strength=0.5, num_inference_steps=4, guidance_scale=0.0,
                     generator=torch.Generator("cuda").manual_seed(1)).images[0]
    print(f"RESULT {VARIANT}: PASS", flush=True)
except Exception as e:
    tb = traceback.format_exc().splitlines()
    site = [l.strip() for l in tb if "File " in l][-3:]
    print(f"RESULT {VARIANT}: CRASH {type(e).__name__}: {str(e).splitlines()[0][:110]}", flush=True)
    for s in site:
        print(f"  site: {s[:150]}", flush=True)
'''

for variant in ["frompipe_pipe", "frompipe_i2i", "components_i2i", "compile_pipe"]:
    r = subprocess.run([sys.executable, "-c", BODY], env={**os.environ, "VARIANT": variant},
                       capture_output=True, text=True, timeout=900)
    for line in r.stdout.splitlines():
        if line.startswith(("RESULT", "  ")):
            print(line, flush=True)
    if "RESULT" not in r.stdout:
        print(f"RESULT {variant}: SUBPROCESS DIED rc={r.returncode}: {(r.stderr.splitlines() or ['?'])[-1][:140]}", flush=True)
print("### BISECT2 DONE ###", flush=True)
