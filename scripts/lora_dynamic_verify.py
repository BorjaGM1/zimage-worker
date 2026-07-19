"""Close the last gate: dynamic=True + VARYING prompt lengths + LoRA hot-swap → recompile-free together.

Without dynamic=True, each new prompt LENGTH recompiles (~8min on RTX 4000 Ada). Production prompts vary
in length, so we compile with dynamic=True and prove that a battery of different-length prompts interleaved
with LoRA swaps triggers ZERO recompiles (error_on_recompile enforced).

  FP8=1 python lora_dynamic_verify.py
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

# prompts of deliberately different token lengths
SHORT = "a red apple on a wooden table"
MED = "a photorealistic portrait of a woman on a sunny beach at golden hour, 85mm lens, cinematic lighting"
LONG = ("a highly detailed photorealistic wide-angle photograph of a bustling futuristic city street at "
        "night in the rain, neon signs reflecting on wet pavement, crowds of people with umbrellas, towering "
        "skyscrapers, flying vehicles overhead, dramatic cinematic lighting, ultra sharp, 8k, intricate "
        "background detail, volumetric fog, lens flare, reflections everywhere, masterpiece quality")

# --- zero-LoRA (lora_B=0 => no-op "plain") ---
gh = load_file(f"{LD}/ghibli.safetensors")
zero = {k: (torch.zeros_like(v) if (".lora_up." in k or ".lora_B." in k) else v.clone()) for k, v in gh.items()}
save_file(zero, f"{LD}/zero.safetensors")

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
pipe.transformer.compile(mode="default", dynamic=True)  # THE GATE: dynamic=True
print("compiled in-place (dynamic=True)", flush=True)


def gen(prompt, seed):
    t = time.time()
    img = pipe(prompt=prompt, width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    torch.cuda.synchronize()
    return time.time() - t


def swap(name):
    pipe.load_lora_weights(f"{LD}/{name}.safetensors", adapter_name="slot", hotswap=True)


# warmup: feed 2 different lengths so dynamo generalizes the symbolic shape (no guard yet)
print(f"warmup short: {gen(SHORT, 1):.2f}s", flush=True)
print(f"warmup long:  {gen(LONG, 1):.2f}s", flush=True)

# --- the gate: varied lengths x LoRA swaps, error_on_recompile ON ---
torch._dynamo.config.error_on_recompile = True
ok = True
seq = [("zero", SHORT), ("ghibli", MED), ("cinematic", LONG), ("zero", MED), ("ghibli", SHORT), ("cinematic", LONG)]
try:
    for name, p in seq:
        swap(name)
        d = gen(p, 42)
        print(f"  swap->{name:9s} words={len(p.split()):3d}: {d:.2f}s", flush=True)
except Exception as e:
    ok = False
    print(f"RECOMPILE/ERROR: {type(e).__name__}: {str(e).splitlines()[0][:180]}", flush=True)
torch._dynamo.config.error_on_recompile = False
print(f">> DYNAMIC + VARYING-PROMPT + HOTSWAP RECOMPILE-FREE: {'PASS ✅' if ok else 'FAIL ❌'}", flush=True)
print(">> VRAM=%.1fGB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
print("### DONE ###", flush=True)
