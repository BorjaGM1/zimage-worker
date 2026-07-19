"""HARD validation of the real-valued RoPE patch.

  RP=base    python validate_rope.py    # unpatched baseline image -> rp_base.npy
  RP=patched python validate_rope.py     # unit test + patched image -> rp_patched.npy + diff vs base
  RP=patched COMPILE=1 python validate_rope.py   # + compile blocks fullgraph + measure speed

Checks:
  1. NUMERICAL unit test: real rotary == original complex rotary (max abs diff).
  2. PIXEL diff: patched image vs baseline image at the same seed (max/mean abs pixel diff).
  3. fullgraph compile of the transformer blocks actually succeeds (no graph break).
  4. speed.
"""
import os
import time

os.environ.setdefault("ZIMAGE_MODEL_DIR", "/weights/Z-Image-Turbo")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch._dynamo  # noqa: E402

# Variable seq-length (image tokens + variable prompt tokens) causes recompiles — raise the
# limit and let the blocks compile dynamically (once) instead of once-per-shape.
torch._dynamo.config.cache_size_limit = 512

RP = os.getenv("RP", "base")
COMPILE = os.getenv("COMPILE", "0") == "1"
DYNAMIC = os.getenv("DYNAMIC", "1") == "1"
MODE = os.getenv("COMPILE_MODE", "max-autotune")
STEPS = int(os.getenv("STEPS", "8"))
PROMPT = "a photorealistic portrait of a person on a beach at golden hour, 85mm, cinematic"


def unit_test():
    """Compare the patched real rotary against the stock complex rotary on random input."""
    import rope_patch
    torch.manual_seed(0)
    B, S, H, D2 = 2, 12, 8, 64
    x = torch.randn(B, S, H, 2 * D2)
    angles = torch.randn(B, S, D2)

    def orig_complex(x_in, fc):  # verbatim stock math
        xc = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
        fc = fc.unsqueeze(2)
        return torch.view_as_real(xc * fc).flatten(3).type_as(x_in)

    fc_complex = torch.polar(torch.ones_like(angles), angles)          # stock format
    fc_real = torch.stack([torch.cos(angles), torch.sin(angles)], -1)  # patched format
    out_c = orig_complex(x, fc_complex)
    out_r = rope_patch.apply_rotary_real(x, fc_real)
    diff = (out_c - out_r).abs().max().item()
    print(f"UNIT max_abs_diff={diff:.3e}  ({'PASS' if diff < 1e-4 else 'FAIL'})", flush=True)
    return diff


if RP == "patched":
    unit_test()
    import rope_patch
    rope_patch.apply()

from diffusers import ZImagePipeline  # noqa: E402

pipe = ZImagePipeline.from_pretrained(
    os.environ["ZIMAGE_MODEL_DIR"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
).to("cuda")

if COMPILE:
    # Compile only the heavy blocks (fullgraph) — not the whole forward (its _prepare_sequence
    # has pad_sequence/list ops that can't fullgraph). This is where the RoPE fix pays off.
    n = 0
    for attr in ("noise_refiner", "context_refiner", "layers"):
        ml = getattr(pipe.transformer, attr)
        for i in range(len(ml)):
            ml[i] = torch.compile(ml[i], mode=MODE, fullgraph=True, dynamic=DYNAMIC)
            n += 1
    print(f"COMPILE blocks={n} mode={MODE} fullgraph=True dynamic={DYNAMIC}", flush=True)


def gen(seed):
    return pipe(prompt=PROMPT, width=1024, height=1024, num_inference_steps=STEPS,
                guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(seed)).images[0]


try:
    img = gen(1)  # warmup / compile
    torch.cuda.synchronize()
    np.save(f"/root/rp_{RP}.npy", np.asarray(gen(42)).astype(np.int16))
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for _ in range(4):
        gen(0)
    torch.cuda.synchronize()
    dt = (time.time() - t) / 4
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"GEN RP={RP} compile={COMPILE}/{MODE if COMPILE else '-'} -> {dt:.3f}s {3600/dt:.0f}img/hr peak={peak:.1f}GB", flush=True)

    if RP == "patched" and os.path.exists("/root/rp_base.npy"):
        base = np.load("/root/rp_base.npy").astype(np.int16)
        pat = np.load("/root/rp_patched.npy").astype(np.int16)
        d = np.abs(base - pat)
        print(f"PIXELDIFF vs base: max={d.max()} mean={d.mean():.4f} (/255)  "
              f"{'IDENTICAL' if d.max()==0 else 'near-identical' if d.mean()<1 else 'DIFFERENT'}", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"GEN RP={RP} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:140]}", flush=True)
