# Z-Image LoRAs — compatibility findings + serving plan (2026-07-19)

On-pod compatibility test (4090, `scripts/lora_test.py`) of LoRAs against our optimized stack.
Test LoRAs (all Apache-2.0, confirmed Z-Image-Turbo): `Ttio2/Z-Image-Turbo-Ghibli-Style` (rank 32,
trigger `Ghibli Style`), `renderartist/Technically-Color-Z-Image-Turbo` (rank 48, trigger
`t3chnic4lly`), `suayptalha/Z-Image-Turbo-Realism-LoRA` (rank 16, trigger `Realism`).

## What works / what doesn't

| Config | Result |
|---|---|
| **LoRA load + apply (bf16)** | ✅ Loads, demonstrably restyles output. **Full style needs the LoRA's trigger word in the prompt** — without it the effect is subtle. |
| **Hot-swap between LoRAs (bf16, no compile)** | ✅ **Works, NO recompile** — swap ghibli→cinematic, 2nd gen == 1st. This is the clean path. |
| **LoRA + torch.compile (fixed adapter)** | ✅ Works (gen 4.26s bf16; ~77s one-time compile). |
| **Hot-swap + torch.compile** | ⚠️ **Fragile** — hit `Adapter name(s) {'style'} not in present adapters: set()` after compile. Adapter tracking breaks under compile; not reliable. |
| **LoRA on the fp8-quantized base** | ❌ **Does not compose** — peft↔torchao version mismatch (`TorchaoLoraLinear ... missing get_apply_tensor_subclass`). The integration exists but the library versions aren't aligned. |

## Two hard stack facts LoRAs forced

1. **LoRAs require a stack bump.** diffusers hard-gates LoRA loading behind **`torchao > 0.16`**,
   which needs **torch 2.7 + cu128** — our validated deploy stack is torch 2.6 + torchao 0.9. On
   torchao 0.17 the fp8 API is also different (**Config API**: `Float8DynamicActivationFloat8WeightConfig`
   / `Float8WeightOnlyConfig`, not the old `float8_dynamic_activation_float8_weight` functions).
2. **fp8-base + LoRA don't compose** in the current library versions (see table). So you can't have
   *both* the fp8 speed win *and* LoRAs on the same request without resolving the peft/torchao/diffusers
   version alignment (fragile, backlog).

## Recommended serving architecture

**Two modes on the pod:**
- **Plain generation → fp8-dynamic** (the optimized path, ~$0.34/1k, torch 2.6 stack).
- **LoRA generation → bf16 base, no compile, hot-swap** (the proven-reliable path). Slower per image
  (~4.9s/8-step, ~3.7s/6-step vs fp8's ~2.2s) so LoRA images cost more, but they *work* with clean
  hot-swap and no fragility.

Since `torch.compile`'s benefit is modest here (default ~10–15%; max-autotune was a measured dud) and
hot-swap breaks under compile, a **non-compiled bf16 LoRA pool is the pragmatic choice** — full
hot-swap, no version hell.

**Serving the library (unbounded):** LoRA files on the volume/R2 + a `manifest.json`
(`{name, file, rank, trigger, default_weight, license}`). Load base once; keep loaded adapter
state-dicts in an **LRU CPU cache** and hot-swap the requested one into the active slot per request —
mirrors the CosyVoice voice-bundle LRU. Only the active adapter(s) sit in VRAM. **Inject the LoRA's
trigger word** into the prompt when a style is selected (that's what makes the style land).

## Backlog (pending library maturity)
- fp8-base + LoRA compose — needs aligned peft/torchao/diffusers versions. Re-test periodically.
- Hot-swap under compile — fragile; revisit when diffusers hotswap + this model stabilizes.
- Decide whether LoRAs are common enough to run the whole pool bf16, or keep the fp8/bf16 split.
