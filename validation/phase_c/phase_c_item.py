"""One Qwen-Edit generation in a fresh process (offload wedge workaround), parametrized by env:
  GGUF_FILE (basename in /weights/qwen-gguf), LIGHTNING (0/1), STEPS, CFG
Usage: python3 phase_c_item.py <name> <group> <ref1>[,<ref2>] <seed> <<prompt on stdin>
"""
import json
import os
import sys
import time

import torch
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel, GGUFQuantizationConfig
from PIL import Image

name, group, refs, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
prompt = sys.stdin.read().strip()
gguf_file = os.environ["GGUF_FILE"]
lightning = os.environ.get("LIGHTNING", "0") == "1"
steps = int(os.environ.get("STEPS", "40"))
cfg = float(os.environ.get("CFG", "4.0"))

BASE = "/weights/Qwen-Image-Edit-2509"
LIGHTNING_F = "/weights/lightning/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors"

t0 = time.time()
transformer = QwenImageTransformer2DModel.from_single_file(
    f"/weights/qwen-gguf/{gguf_file}",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    config=BASE, subfolder="transformer", torch_dtype=torch.bfloat16)
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, transformer=transformer, torch_dtype=torch.bfloat16)
if lightning:
    pipe.load_lora_weights(LIGHTNING_F)
pipe.enable_model_cpu_offload()
load_s = time.time() - t0

images = [Image.open(p) for p in refs.split(",")]
t1 = time.time()
img = pipe(image=images, prompt=prompt, negative_prompt=" ",
           num_inference_steps=steps, true_cfg_scale=cfg,
           generator=torch.Generator("cuda").manual_seed(seed)).images[0]
edit_s = time.time() - t1
os.makedirs("/root/outc", exist_ok=True)
img.save(f"/root/outc/{name}.png")
vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
with open("/root/outc/manifest.jsonl", "a") as f:
    f.write(json.dumps({"file": f"{name}.png", "group": group, "prompt": prompt, "seed": seed,
                        "gguf": gguf_file, "lightning": lightning, "steps": steps, "cfg": cfg,
                        "secs": round(edit_s, 1), "load_secs": round(load_s, 1), "vram_gb": vram}) + "\n")
print(f"ITEM_OK {name} load={load_s:.0f}s edit={edit_s:.0f}s vram={vram}GB", flush=True)
