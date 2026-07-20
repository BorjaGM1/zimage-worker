"""Run ONE Qwen-Edit item in a fresh process (workaround: repeated pipe() calls wedge under
cpu-offload). Usage: python3 phase_b_item.py <name> <group> <ref1>[,<ref2>] <seed> <<prompt on stdin>
Appends a JSON line to /root/outb/manifest.jsonl and writes /root/outb/<name>.png.
"""
import json
import sys
import time

import torch
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel, GGUFQuantizationConfig
from PIL import Image

name, group, refs, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
prompt = sys.stdin.read().strip()

GGUF = "/weights/qwen-gguf/Qwen-Image-Edit-2509-Q4_K_M.gguf"
BASE = "/weights/Qwen-Image-Edit-2509"
LIGHTNING = "/weights/lightning/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors"

t0 = time.time()
transformer = QwenImageTransformer2DModel.from_single_file(
    GGUF, quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    config=BASE, subfolder="transformer", torch_dtype=torch.bfloat16)
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, transformer=transformer, torch_dtype=torch.bfloat16)
pipe.load_lora_weights(LIGHTNING)
pipe.enable_model_cpu_offload()
load_s = time.time() - t0

images = [Image.open(p) for p in refs.split(",")]
t1 = time.time()
img = pipe(image=images, prompt=prompt, num_inference_steps=8, true_cfg_scale=1.0,
           generator=torch.Generator("cuda").manual_seed(seed)).images[0]
edit_s = time.time() - t1
img.save(f"/root/outb/{name}.png")
vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
with open("/root/outb/manifest.jsonl", "a") as f:
    f.write(json.dumps({"file": f"{name}.png", "group": group, "prompt": prompt, "seed": seed,
                        "secs": round(edit_s, 1), "load_secs": round(load_s, 1), "vram_gb": vram}) + "\n")
print(f"ITEM_OK {name} load={load_s:.0f}s edit={edit_s:.0f}s vram={vram}GB", flush=True)
