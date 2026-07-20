"""One bake-off edit in a fresh process. MODEL env selects the stack.
Usage: MODEL=qwen2511|klein|longcat|longcat_turbo python3 bake_item.py <name> <group> <ref1>[,<ref2>] <seed> <<prompt
On CUDA OOM with a resident model, retries once with cpu-offload.
"""
import json
import os
import sys
import time

import torch
from PIL import Image

name, group, refs, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
prompt = sys.stdin.read().strip()
MODEL = os.environ["MODEL"]
images = [Image.open(p) for p in refs.split(",")]

t0 = time.time()
call_kwargs = {}

if MODEL == "qwen2511":
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel, GGUFQuantizationConfig
    BASE = "/weights/Qwen-Image-Edit-2511"
    transformer = QwenImageTransformer2DModel.from_single_file(
        "/weights/q2511-alt/Qwen-Image-Edit-2511-Q4_K_M.gguf",
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        config=BASE, subfolder="transformer", torch_dtype=torch.bfloat16)
    pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, transformer=transformer, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(
        "/weights/q2511-lightning/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors")
    pipe.enable_model_cpu_offload()
    call_kwargs = {"num_inference_steps": 8, "true_cfg_scale": 1.0, "negative_prompt": " "}
elif MODEL == "klein":
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained("/weights/klein4b", torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    call_kwargs = {"num_inference_steps": 4}
elif MODEL in ("longcat", "longcat_turbo"):
    from diffusers import LongCatImageEditPipeline
    path = "/weights/longcat-edit" if MODEL == "longcat" else "/weights/longcat-edit-turbo"
    pipe = LongCatImageEditPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    images = [im.resize((768, 768)) for im in images]
else:
    raise SystemExit(f"unknown MODEL {MODEL}")
load_s = time.time() - t0


def run():
    t1 = time.time()
    img = pipe(image=images if len(images) > 1 else images[0], prompt=prompt,
               generator=torch.Generator("cuda").manual_seed(seed), **call_kwargs).images[0]
    return img, time.time() - t1


try:
    img, edit_s = run()
except torch.OutOfMemoryError:
    print(f"OOM resident -> retry with cpu-offload", flush=True)
    torch.cuda.empty_cache()
    pipe.enable_model_cpu_offload()
    img, edit_s = run()
except TypeError as e:
    # some pipelines want image as list, or reject a kwarg — one adaptive retry
    print(f"TypeError ({str(e)[:120]}) -> adaptive retry", flush=True)
    call_kwargs.pop("negative_prompt", None)
    t1 = time.time()
    img = pipe(image=images, prompt=prompt,
               generator=torch.Generator("cuda").manual_seed(seed), **call_kwargs).images[0]
    edit_s = time.time() - t1

os.makedirs("/root/outbake", exist_ok=True)
img.save(f"/root/outbake/{name}.png")
vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
with open("/root/outbake/manifest.jsonl", "a") as f:
    f.write(json.dumps({"file": f"{name}.png", "group": group, "model": MODEL, "prompt": prompt,
                        "seed": seed, "secs": round(edit_s, 1), "load_secs": round(load_s, 1),
                        "vram_gb": vram}) + "\n")
print(f"ITEM_OK {name} model={MODEL} load={load_s:.0f}s edit={edit_s:.0f}s vram={vram}GB", flush=True)
