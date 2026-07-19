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
| **LoRA on the fp8-quantized base** | ✅ **SOLVED (Fable)** via **load-LoRA-first-then-quantize** — see below. (The naive quantize-first order hits the known peft bug [#3223](https://github.com/huggingface/peft/issues/3223): `TorchaoLoraLinear ... missing get_apply_tensor_subclass`; the reorder sidesteps it, no dep change.) |

## Two hard stack facts LoRAs forced

1. **LoRAs require a stack bump.** diffusers hard-gates LoRA loading behind **`torchao > 0.16`**,
   which needs **torch 2.7 + cu128** — our validated deploy stack is torch 2.6 + torchao 0.9. On
   torchao 0.17 the fp8 API is also different (**Config API**: `Float8DynamicActivationFloat8WeightConfig`
   / `Float8WeightOnlyConfig`, not the old `float8_dynamic_activation_float8_weight` functions).
2. **fp8-base + LoRA don't compose** in the current library versions (see table). So you can't have
   *both* the fp8 speed win *and* LoRAs on the same request without resolving the peft/torchao/diffusers
   version alignment (fragile, backlog).

## fp8 + LoRA — SOLVED via reorder (verified 2026-07-19, `scripts/lora_fp8_verify.py`)

Fable's fix (peft [#3223](https://github.com/huggingface/peft/issues/3223) / PR #3234, merged-but-unreleased):
**load the LoRA on the bf16 model FIRST, THEN `quantize_()` the base** (guard `"lora_" not in name`
in the filter_fn). peft uses a plain `lora.Linear` (no `TorchaoLoraLinear`), the base weights swap to
fp8 *under* the wrapper → full fp8 speedup + bf16 LoRA delta on top. **Never `merge()`/`fuse_lora()`
while quantized** (officially unsupported for fp8 → wrong results; hot-swap doesn't merge, so fine).

Verified on a 4090:
- ✅ Loads (no error), ✅ plain-gen (LoRA off), ✅ styled-gen (fp8+LoRA), ✅ **hot-swap to a 2nd style
  (no recompile)**, ✅ **quality identical to bf16**, ✅ VRAM **13.9 GB**.

**Two catches (measured):**
1. **The LoRA stack is slower at fp8.** LoRAs force torch 2.7 + torchao 0.17; there fp8 = **3.01s
   compiled** vs **2.21s** on our torch-2.6 / torchao-0.9 deploy stack (torchao 0.17's fast fp8 kernels
   want torch ≥2.11, fall back on 2.7). ~35% of the fp8 speed lost.
2. **compile + LoRA *switching* is fragile.** Plain compiled works (3.01s), but re-enable / hot-swap
   under compile breaks (`adapter ... not in present adapters: set()`). So the **reliable path is eager**:
   plain ~4.4s / styled ~5.1s (8 steps), ~3.3 / 3.8s (6 steps).

**Net:** one card CAN do plain + LoRA + hot-swap reliably (eager, torch 2.7, quality perfect) — it's a
speed-vs-simplicity choice, not a hard limit anymore.

### Recovering COMPILED speed with LoRA switching — SOLVED + VERIFIED (2026-07-19, `scripts/lora_compile_verify.py`)

**Verified on a 4090:** in-place compile + hot-swap-only + zero-LoRA → swap plain→ghibli→cinematic→plain→ghibli
all at **~2.6s (8-step)** with **`RECOMPILE-FREE SWITCHING: PASS`** (`error_on_recompile=True` enforced). Our 3
test LoRAs target the same 240 modules (`same:True`), so no union needed. Warmup compile ~6.5 min (one-time).
So **one compiled fp8 card does plain + all styles + hot-swap at ~2–2.6s, recompile-free** — no split, no eager
penalty, ~$0.38–0.50/1k. Quality already proven in the eager fp8+LoRA run (styles == bf16; compile doesn't change output).

⚠️ **Production caveat — SOLVED + VERIFIED (2026-07-19, `scripts/lora_rope_dynamic_verify.py`):** varying prompt
*lengths* trigger recompiles (orthogonal to LoRA swaps). **`dynamic=True` on the whole-forward compile is NOT
enough** — reproduced a `RecompileError` at `transformer_z_image.py:957`, a `torch_dynamo_resume_in_forward`
break: the transformer's outer forward has `pad_sequence`/list ops that graph-break, and the resumed subgraph
re-specializes on seq length. **THE FIX:** compile the heavy **blocks** (`noise_refiner`+`context_refiner`+`layers`,
34) — which the **RoPE patch** (`rope_patch.py`, real cos/sin, validated 3.6e-07) makes fullgraph-clean — **IN-PLACE**
(`block.compile(fullgraph=True, dynamic=True)`, not reassignment, so hot-swap adapter tracking survives), with
`cache_size_limit=512`. Verified on RTX 4000 Ada: SHORT/MED/LONG × zero/ghibli/cinematic swaps all **5.7–5.8s,
RECOMPILE-FREE PASS ✅**, same steady-state speed as whole-forward compile (no cost), warmup ~352s. **This is the
production compile recipe.**

#### Recipe (root cause + flow below)

Root cause of the `... not in the list of present adapters: set()` under compile (confirmed from
diffusers source): the **reassignment** `pipe.transformer = torch.compile(pipe.transformer)` makes the
transformer an `OptimizedModule` (not a `ModelMixin`), so diffusers' adapter methods silently skip it →
empty registry. (Corollary: our `disable_lora()` also silently no-op'd → the "plain 3.01s compiled" run
was likely still LoRA-active — verify.)

**Fix (HF-CI-tested "lora-fast" flow — and it uses fp8+hotswap on Flux, so precedented):**
1. Compile **in place**: `pipe.transformer.compile(mode="default")` — NEVER reassign.
2. After compile, the **ONLY** adapter op is `pipe.load_lora_weights(path, adapter_name="slot", hotswap=True)`.
   Never `set_adapters` / `enable_lora` / `disable_lora` / `unload` / `delete` (they clobber the tensor
   scaling `enable_lora_hotswap` installs → recompiles). `set_adapters(...,[0.0])` for "plain" is ALSO a trap.
3. "Plain" mode = a **zero-LoRA** (real adapter, `lora_B=0` → identical to base) hot-swapped in like any
   style. Make it target the **union** of all catalog LoRAs' modules (satisfies diffusers' "first adapter
   must be a superset" rule too).

Recipe:
```
startup:  enable_lora_hotswap(target_rank=64) → load zero-union "slot" → (fp8 quantize) → transformer.compile() → warmup
per req:  load_lora_weights(style_or_zero, adapter_name="slot", hotswap=True)   # the ONLY op; swap = ms copy_
```
Validate with `torch._dynamo.config.patch(error_on_recompile=True)` across plain→A→B→plain + your
resolution set; verify zero-LoRA==base parity + fp8+hotswap. If it holds: **one compiled card does fast
plain + fast styled + hot-swap (~3s), no split, no eager penalty.** Refs: HF hotswapping guide, lora-fast
blog, diffusers #9279 / PR #11322 / #12750.

## Recommended serving architecture

**Now that fp8+LoRA composes (above), two viable shapes:**
- **Simplest — one card does everything (eager fp8+LoRA, torch 2.7):** plain + styled + hot-swap on a
  single 24 GB card, ~3.3–4.5s (6–8 step), quality perfect. ~$0.6–0.8/1k. No second pool, no 48 GB card.
- **Fastest — split:** compiled fp8 plain-gen pool (torch 2.6, **$0.34/1k, ~1.76s**) + eager LoRA pool
  (torch 2.7, ~3.8s). Two configs.

### Which shape? It's decided by the plain:LoRA traffic mix

**Key insight: the split *only* speeds up PLAIN gens.** LoRA gens run at the **same eager speed (~3.8s)
in BOTH setups** — because compile + LoRA-switching is fragile, so LoRAs run eager either way. The split's
sole advantage is the compiled plain path (1.76s vs ~3.3s).

| Traffic | One card (eager all) | Split (compiled plain + eager LoRA) | Winner |
|---|---|---|---|
| **Mostly LoRAs** | LoRA ~3.8s, plain ~3.3s | LoRA ~3.8s *(same!)*, plain 1.76s *(rare)* | **One card** — split only helps the rare plain gens, for 2× complexity |
| **Mostly plain** | everything ~3.3–3.8s | plain 1.76s *(majority!)*, LoRA ~3.8s | **Split** — fast path covers most traffic |

So **if LoRAs dominate, don't split** — one card wins (split adds complexity for ~no gain on the LoRA
majority). Split only pays off when *plain* generation dominates. The real LoRA-speed lever for a
LoRA-heavy workload is **fixing compile+LoRA-switching** (backlog: peft-git post-#3234, or weight-toggle
instead of disable/enable) → compiled LoRA ~3.01s vs eager 4.4s, a ~30% win on the majority.

(Superseded: the earlier "bf16-only LoRA pool" is no longer necessary — fp8+LoRA works via the reorder.)

**Serving the library (unbounded):** LoRA files on the volume/R2 + a `manifest.json`
(`{name, file, rank, trigger, default_weight, license}`). Load base once; keep loaded adapter
state-dicts in an **LRU CPU cache** and hot-swap the requested one into the active slot per request —
mirrors the CosyVoice voice-bundle LRU. Only the active adapter(s) sit in VRAM. **Inject the LoRA's
trigger word** into the prompt when a style is selected (that's what makes the style land).

## Backlog (pending library maturity)
- fp8-base + LoRA compose — needs aligned peft/torchao/diffusers versions. Re-test periodically.
- Hot-swap under compile — fragile; revisit when diffusers hotswap + this model stabilizes.
- Decide whether LoRAs are common enough to run the whole pool bf16, or keep the fp8/bf16 split.
