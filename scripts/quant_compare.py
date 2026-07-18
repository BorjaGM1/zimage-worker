"""Quality/VRAM A/B: bf16 vs fp8 quantization, identical prompts + seeds.

Run once per mode so the A/B is controlled (same prompt/seed -> compare pixels):
    QUANT=none    python quant_compare.py     # bf16 baseline
    QUANT=te_fp8  python quant_compare.py     # fp8 on ONLY the Qwen3 text encoder (the 24GB-unlock lever)
    QUANT=all_fp8 python quant_compare.py     # fp8 on text encoder + DiT (more savings, higher risk)

Writes /root/q_<mode>_<label>.png, and prints peak VRAM + one warm latency so we can see
whether fp8 (a) keeps quality, (b) drops VRAM under 24 GB, (c) changes speed.
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")

import torch  # noqa: E402
from diffusers import ZImagePipeline  # noqa: E402

MODE = os.getenv("QUANT", "none")  # none | te_fp8 | all_fp8

# PROMPTSET=easy (default) — the original quick set.
# PROMPTSET=hard — stress cases where diffusion + quantization damage shows first:
#   hands/fingers, close-up faces/skin, multiple faces, dense detailed backgrounds, fine text.
EASY_CASES = [
    ("portrait", "a photorealistic portrait of an astronaut on a beach at golden hour, 85mm", 42),
    ("text", "a neon shop sign that reads 'ELEVATE', cinematic, bokeh background", 5),
    ("iso", "a cozy isometric cabin in the woods, cute stylized 3d render, soft light", 7),
    ("thumb", "bold youtube thumbnail: shocked man pointing at a glowing green chart, high contrast", 3),
]
HARD_CASES = [
    ("hands", "photorealistic close-up of two people shaking hands, detailed fingers and knuckles, natural skin texture, studio light", 11),
    ("face", "extreme close-up photorealistic portrait of an elderly fisherman, weathered skin, deep wrinkles, grey stubble, sharp detailed eyes with catchlights, 85mm", 22),
    ("crowd", "candid photo of four friends laughing together at a cafe table, all faces clearly visible, hands holding coffee cups, natural expressions", 33),
    ("citynight", "a bustling cyberpunk night market street, dense neon signage, crowds of people, rain puddles reflecting light, steam, highly detailed, cinematic", 44),
    ("chef", "a chef's hands precisely chopping herbs with a knife on a wooden board, detailed fingers, close-up, shallow depth of field", 55),
    ("bookshop", "a cluttered vintage bookshop interior, rows of books with readable spine titles, warm lamp light, wooden ladder, intricate detail", 66),
]
# PROMPTSET=dof — is the face->blurred-background a hard bias or just prompt-controllable DoF?
# Pairs: a shallow-DoF "portrait" cue vs the same subject with explicit deep-focus cues.
DOF_CASES = [
    ("A_portrait_85mm", "photorealistic portrait of a woman at an outdoor market, 85mm, shallow depth of field", 101),
    ("B_market_sharp", "photorealistic photo of a woman standing at a bustling outdoor market, deep depth of field, everything in sharp focus, f/11, detailed background stalls, produce and crowds", 101),
    ("C_env_blacksmith", "environmental portrait of a blacksmith in his workshop, sharp focus throughout, detailed forge, tools and sparks in the background, f/8", 202),
    ("D_group_hike_sharp", "four friends on a mountain trail, all faces visible, the detailed valley and peaks behind them in sharp focus, deep depth of field, f/13", 303),
]
_SET = os.getenv("PROMPTSET", "easy")
CASES = {"hard": HARD_CASES, "dof": DOF_CASES}.get(_SET, EASY_CASES)

print(f">> mode={MODE} loading bf16 ...", flush=True)
pipe = ZImagePipeline.from_pretrained(
    os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
)

if MODE in ("te_fp8", "all_fp8"):
    from torchao.quantization import float8_weight_only, quantize_

    print(">> quantizing text_encoder -> fp8", flush=True)
    quantize_(pipe.text_encoder, float8_weight_only())
    if MODE == "all_fp8":
        print(">> quantizing transformer -> fp8", flush=True)
        quantize_(pipe.transformer, float8_weight_only())

pipe.to("cuda")


def gen(prompt, seed):
    return pipe(
        prompt=prompt, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
        generator=torch.Generator("cuda").manual_seed(seed),
    ).images[0]


# warmup + one timed
gen(CASES[0][1], 1)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
t = time.time()
img0 = gen(CASES[0][1], CASES[0][2])
torch.cuda.synchronize()
lat = time.time() - t
img0.save(f"/root/q_{MODE}_{CASES[0][0]}.png")

for label, prompt, seed in CASES[1:]:
    gen(prompt, seed).save(f"/root/q_{MODE}_{label}.png")

peak = torch.cuda.max_memory_allocated() / 1e9
print(f">> mode={MODE}  latency_s={lat:.2f}  peak_VRAM_GB={peak:.2f}", flush=True)
