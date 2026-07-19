"""Proper LoRA demo — each style WITH its trigger word + a style-appropriate prompt.
bf16 base (LoRA path). Loads all adapters, switches per gen, saves demo_<name>_<n>.png.
"""
import os

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
import torch  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402

pipe = ZImagePipeline.from_pretrained(
    os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
).to("cuda")

# (name, file, trigger, [ (prompt, seed) x2 ])
STYLES = [
    ("ghibli", "/root/loras/ghibli.safetensors", "Ghibli Style", [
        ("Ghibli Style, a young girl in a straw hat standing in a vast green field of grass under a big blue sky with fluffy white clouds, whimsical hand-painted anime background", 42),
        ("Ghibli Style, a cozy cottage on a green hillside surrounded by wildflowers, a cat sitting by the wooden door, warm afternoon light, hand-drawn anime", 7),
    ]),
    ("cinematic", "/root/loras/cinematic.safetensors", "t3chnic4lly", [
        ("t3chnic4lly, a glamorous woman in a flowing red gown descending a grand marble staircase, dramatic technicolor lighting, vintage 1950s Hollywood film still, vibrant saturated colors", 42),
        ("t3chnic4lly, a detective in a fedora and trench coat under a glowing neon sign in the rain at night, dramatic technicolor, vintage film noir", 7),
    ]),
    ("realism", "/root/loras/realism.safetensors", "Realism", [
        ("Realism, a candid documentary photograph of a weathered elderly fisherman mending nets at a foggy harbor at dawn, deep wrinkles, natural soft light, ultra detailed, 50mm", 42),
        ("Realism, a candid street photo of a young woman laughing in a bustling outdoor market, natural light, shallow depth of field, photojournalism", 7),
    ]),
]

# also a no-LoRA base reference for one prompt (to show the difference)
BASE_REF = ("a young girl in a straw hat standing in a vast green field under a big blue sky with fluffy clouds", 42)


def gen(prompt, seed, out):
    img = pipe(prompt=prompt, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    img.save(f"/root/demo_{out}.png")
    print(f"  saved demo_{out}", flush=True)


print(">> base reference (no lora)", flush=True)
gen(BASE_REF[0], BASE_REF[1], "base")

for name, path, trigger, _ in STYLES:
    pipe.load_lora_weights(path, adapter_name=name)
print(">> loaded all adapters", flush=True)

for name, path, trigger, prompts in STYLES:
    pipe.set_adapters([name], [1.0])
    print(f">> {name} (trigger '{trigger}')", flush=True)
    for i, (prompt, seed) in enumerate(prompts):
        gen(prompt, seed, f"{name}_{i}")
print(">> ALL DONE", flush=True)
