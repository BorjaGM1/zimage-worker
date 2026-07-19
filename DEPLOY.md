# Deploy plan + cost analysis (Z-Image worker)

Consolidated deploy decisions as of 2026-07-19. See also: `README.md` (worker + optimization),
`LORAS.md` (LoRA serving), `PROMPTING.md`. **Not deployed yet** — this is the plan.

## The deploy config (all measured/verified on-pod)

- **Model:** Z-Image Turbo, diffusers 0.38 `ZImagePipeline`. **8 steps** (Borja's call — quality;
  6 steps is ~25% cheaper but only quality-verified on plain portraits, NOT across styles/hard cases),
  `guidance_scale=0.0`, dims ÷16, bf16.
- **fp8-dynamic quant** (torchao): `Float8DynamicActivationFloat8WeightConfig` on the DiT (skip Linear
  `min(in,out)<1024` and `"lora_" not in name`), `Float8WeightOnlyConfig` on the text encoder. → ~12.6 GB,
  real fp8-matmul speedup **on Ada+ only** (Ampere gets VRAM savings but no speed).
- **LoRA stack (required for LoRAs):** torch **2.7**+cu128 / torchao **0.17** / peft 0.19.1 / diffusers 0.38.
  (diffusers gates LoRA behind torchao>0.16 → forces torch 2.7. This stack runs fp8 slightly slower than
  the torch-2.6 LoRA-less stack: ~2.6s vs 2.21s at 8-step.)
- **LoRA serving (verified recipe):** load LoRA on bf16 FIRST → `quantize_` (guard `lora_`) → **in-place
  compile** `pipe.transformer.compile(mode="default")` (NEVER reassign) → after compile the ONLY adapter
  op is `load_lora_weights(..., hotswap=True)`. "Plain" = a **zero-LoRA** (`lora_B=0`). Recompile-free
  switching verified (`error_on_recompile` PASS). Use **`dynamic=True`** on compile for varying prompt
  lengths (pending combined verify). Full detail in `LORAS.md`.

**Measured speed (4090, fp8+LoRA compiled, 8-step): ~2.6s/img** (≈2s at 6-step). Quality == bf16.
**One compiled card does plain + all styles + hot-swap** — no split, no separate bf16 pool needed.

## Pricing constraints (Borja, 2026-07-19)

- **Secure on-demand only.** No committed/reserved (can't commit to a term). No Community/spot (won't
  accept the reliability risk). So we pay the full secure on-demand rate, and **the goal is lowest $/hr**
  for the always-on pod (not lowest $/image), assuming the pod is idle-heavy (paying for availability).

## Real secure on-demand prices (RunPod API, 2026-07-19) — cards that fit

| Card | Secure $/hr | VRAM | fp8 (Ada+)? | Notes |
|---|---|---|---|---|
| RTX 2000 Ada | **$0.24** | 16 GB | ✅ | cheapest Ada; 16 GB just fits 13.9 GB. Low-bandwidth → slow. |
| **RTX 4000 Ada** | **$0.26** | 20 GB | ✅ | **THE PICK — MEASURED** (2026-07-19): full fp8+LoRA+hotswap runs, **5.84s compiled** / ~13s eager, 16.2 GB VRAM, recompile-free swap PASS. |
| RTX A5000 | $0.27 | 24 GB | ❌ Ampere | Batman's card, reliable; but bf16 (23 GB) risks OOM on 24 GB; fp8 fits but no speed. |
| L4 | $0.39 | 24 GB | ✅ | Ada, low-power, slow. |
| A40 | $0.44 | 48 GB | ❌ Ampere | roomy/reliable/High-stock, bf16 ~4.9s, no fp8 speed. |
| RTX 3090 | $0.46 | 24 GB | ❌ Ampere | bf16 ~4.3s. |
| A6000 | $0.49 | 48 GB | ❌ Ampere | |
| **RTX 4090** | $0.69 | 24 GB | ✅ | **fastest (2.6s), best $/image ($0.50/1k)**, but priciest $/hr + Low stock. |
| RTX 5090 | $0.99 | 32 GB | ✅ Blackwell | more bandwidth/$; ~$0.40/1k *possible* but needs cu128 + fp8-on-sm120 unverified. |

## Card decision — driven by traffic shape

Z-Image is **bandwidth-bound**, so a card's memory bandwidth ≈ its speed. The cheap Ada cards keep fp8
but are low-bandwidth → **slow per image**. Whether that matters is 100% about utilization:

- **Idle-heavy pod (few requests most of the day):** min $/hr wins → **RTX 4000 Ada $0.26/hr** (fp8, 20 GB).
  ~**$187/mo** at 24/7 vs the 4090's ~**$500/mo**. **MEASURED: 5.84s/img compiled** (better than the
  ~7–9s estimate), so a user waits ~6s — fine. ← matches Borja's "lower $/hr" goal. **And it's cheaper
  per image too** ($0.42/1k vs the 4090's $0.50/1k) — it only loses on peak throughput.
- **Pod that saturates at peak:** the slower card tops out at **~616 img/hr** (5.84s) → queue backs up →
  the **4090** (2.6s, ~1385 img/hr) clears bursts faster, or scale to a 2nd RTX 4000 Ada.
- Ampere cards (A5000/A40/3090): no fp8 speed, and bf16 is 23 GB (OOM-risky on 24 GB); not ideal.

**DECISION: RTX 4000 Ada 20 GB ($0.26/hr) for launch** — measured, min $/hr AND min $/1k at low/moderate
volume. Revisit to 4090 (or a 2nd pod) only if a single card saturates at peak.

### Measured on RTX 4000 Ada (2026-07-19, pod `lwxfmn8ftwdr9q`, secure on-demand)

Stack: torch 2.7.0+cu128 / torchao 0.17 / diffusers 0.38 / peft 0.19.1 / transformers 4.57, 8-step, fp8-dynamic.

| Config | Latency (8-step) | Notes |
|---|---|---|
| **Compiled fp8+LoRA (steady state)** | **5.84s** | rock-steady across plain→ghibli→cinematic→zero→ghibli |
| Recompile-free hot-swap | **PASS ✅** | `error_on_recompile=True` enforced across the swap matrix |
| Eager fp8, plain (LoRA off) | 11.15s | |
| Eager fp8 + ghibli LoRA | 12.99s | |
| Eager fp8 + hot-swap cinematic | 12.92s | NO-RECOMPILE |
| Compile warmup (one-time cold start) | ~516s (~8.6 min) | amortized on an always-on pod |
| Peak VRAM (compiled) | 16.2 GB / 20 GB | ~4 GB headroom; eager was 13.9 GB |

Throughput ≈ **616 img/hr** compiled → **$0.42/1k**. (Estimate had 450 img/hr / ~7–9s — real card is faster.)
⚠️ Cold-start compile is ~8.6 min: keep the pod warm (always-on), don't restart per request.

### Varying-prompt recompile — the fix (2026-07-19, GATE CLOSED, `scripts/lora_rope_dynamic_verify.py`)

**The problem:** production prompts vary in token length. With the plain in-place `pipe.transformer.compile()`,
each new length **recompiles** (~6–8 min each on this card) — a showstopper. `dynamic=True` on that whole-forward
compile does **not** fix it: reproduced a `RecompileError` at `transformer_z_image.py:957`, a
`torch_dynamo_resume_in_forward` point. Root cause = the transformer's OUTER forward has `pad_sequence`/list
ops that graph-break, and the resumed subgraph re-specializes on seq length. (The main graph handled length
fine — warmup short→long didn't recompile; only the post-break region did.)

**The fix (verified PASS):** don't compile the whole forward — compile the heavy **blocks**
(`noise_refiner` + `context_refiner` + `layers`, 34 total), which the **RoPE patch** (`rope_patch.py`:
real cos/sin instead of `view_as_complex`, numerically identical, validated 3.6e-07) makes fullgraph-clean so
dynamic shapes propagate. Compile the blocks **IN-PLACE** (`block.compile(fullgraph=True, dynamic=True)`,
NOT `ml[i]=torch.compile(...)`) so LoRA hot-swap adapter tracking survives. Set `torch._dynamo.config.cache_size_limit=512`.

Measured on RTX 4000 Ada: **6 gens across SHORT(7w)/MED(17w)/LONG(50w) × zero/ghibli/cinematic swaps, all
5.71–5.83s, `error_on_recompile=True` → RECOMPILE-FREE PASS ✅**, VRAM 13.9 GB. Warmup compile ~352s (faster
than the whole-forward 516s — smaller graphs). Same steady-state speed as the whole-forward compile (~5.8s),
so **no speed cost** for the fix. **This is the production compile recipe** — bake into `engine.py`.

## Worker integration — DONE + PROVEN (2026-07-19, `scripts/engine_smoke.py`)

The production `engine.py` LoRA path (catalog → zero-LoRA hot-swap slot @ `target_rank=128` → fp8 →
block-level fullgraph/dynamic compile → warm all 3 resolutions → per-request hot-swap + trigger inject)
was run end-to-end on an RTX 4000 Ada:

- **load + compile + warm (all 3 resolutions): 484s** — `dynamic=True` generalized across resolutions,
  so warm ≈ a single compile, not 3×.
- **10 styles × 3 aspect ratios (30 cells): ~6.0–6.8s each, ALL recompile-free** (`error_on_recompile` PASS).
- **VRAM 14.2 GB** (fits the 20 GB card). 16:9 / 1:1 / 9:16 all render correctly; triggers auto-inject.

So the multi-resolution axis is closed too (no separate proof needed). Worker ships as-is: `engine.py` +
`handler.py` (+ `list_styles` op) + `rope_patch.py` + `loras.json`, LoRA-capable cu128 stack, catalog on
the network volume via `download_weights.py`.

## OPEN / pending (pre-ship)

1. ~~**Measure RTX 4000 Ada**~~ ✅ **DONE 2026-07-19** — full fp8+LoRA+hotswap runs, **5.84s compiled**,
   16.2 GB VRAM, recompile-free PASS. $0.26/hr VERIFIED. See "Measured on RTX 4000 Ada" above.
2. ~~**Verify `dynamic=True` + varying prompts + hot-swap**~~ ✅ **DONE 2026-07-19 — GATE CLOSED.** See
   "Varying-prompt recompile — the fix" below. `dynamic=True` ALONE is **not** enough (RoPE graph break
   re-specializes); the RoPE patch + block-level fullgraph fixes it. **PASS**, recompile-free, 5.7–5.8s.
3. A direct **compiled + trigger-word** styled image (quality is verified eager + compile-is-equivalent,
   but no single direct compiled-styled image captured yet).
4. **The actual deploy:** GitHub repo (`BorjaGM1/zimage-worker`) → GH Actions → GHCR image; RunPod
   **network volume** for the ~33 GB weights (`download_weights.py`); create the pod; wire into voicer as a
   new provider (mirror Batman/CosyVoice); pick the surface (dashboard vs paid API). Nothing deployed yet.

## Cost summary (secure on-demand, always-on 24/7)

| Card | $/hr | ~$/mo | speed | $/1k (8-step) |
|---|---|---|---|---|
| **RTX 4000 Ada** | **$0.26** | **~$187** | **5.84s (measured)** | **~$0.42** |
| RTX 4090 | $0.69 | ~$500 | 2.6s | $0.50 |

(For reference: fal.ai hosted = ~$5/1k. Self-host is ~8–25× cheaper either way.)
