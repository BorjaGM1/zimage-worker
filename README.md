# zimage-worker

RunPod **serverless** worker for **Z-Image Turbo** (Alibaba Tongyi-MAI, **Apache-2.0** on
code + weights) — a 6B single-stream DiT (`ZImagePipeline`) that does high-quality
text→image in **~8 steps**, ~sub-second on datacenter GPUs, comfortable in **~12 GB VRAM
(bf16)** on a 24 GB A5000/4090.

First self-hosted **image** model for Elevate/TubeChef. Sibling of `cosyvoice-worker`
(same per-model-repo pattern; see the elevate monorepo `.claude/skills/self-hosted-workers.md`).
Background + the model shortlist that led here: `cosyvoice-worker/RESEARCH-image-video-selfhosting.md`.

> Status: **validated on a scratch A40 pod (2026-07-18) — works, quality confirmed.** Not yet
> wired to a serverless endpoint. See "Validation" below for measured numbers + the deploy target.

## Inference facts (verified vs the HF card + measured on-pod, 2026-07)

- Stock `diffusers==0.38.0` (`ZImagePipeline`) — **no ComfyUI, no custom repo**.
- **`guidance_scale=0.0`** (Turbo is distilled without CFG; non-zero degrades quality, and
  `negative_prompt` is a no-op at guidance 0). **`num_inference_steps≈8`**. **height/width must be
  ÷16** (snapped server-side).
- **Validated dep stack (naive pins DON'T work):** `torch==2.6.0+cu124`, `torchvision==0.21.0`,
  `diffusers==0.38.0`, `transformers>=4.51,<5`, **no flash-attn**. (torch 2.4 can't parse the
  z_image op signatures; transformers 5.x needs newer torch; mismatched torchvision → `nms`
  errors; flash-attn breaks torch custom-op registration.)
- Weights **~33 GB fp32** on disk.

## Validation (A40 scratch pod, 2026-07-18)

Full end-to-end: downloaded weights → loaded bf16 → generated. **Quality is production-grade**
(photorealistic portraits; accurate text-in-image, e.g. a clean "ELEVATE" neon sign — at 8 steps).

| Config (1024², A40 ≈ A5000-class Ampere) | Latency (warm) | Peak VRAM |
|---|---|---|
| bf16, resident (`.to("cuda")`), 8 steps | **~6.4 s/img** | ~23 GB alloc / **~26 GB reserved** |
| bf16, resident, 9 steps | ~7.1 s | (same) |
| 1280×720, 8 steps | ~5.6 s | (same) |
| **`enable_model_cpu_offload()`**, 8 steps | ~20 s (3× slower) | **~12.9 GB** |

Load time ~13 s. Attention-slicing had no effect; `vae_tiling`/`vae_slicing` aren't exposed on
`ZImagePipeline`, so the footprint is structural (Qwen3 text encoder ~8 GB + 12 GB DiT + activations).

**Deploy-target consequence:** the model card's "16 GB" only holds *with* offload. For our product:
- **Full speed → 48 GB Ampere card (A6000 ~$0.33/hr, A40 ~$0.35/hr).** ~6.4 s/img, and the **best
  $/image (~$0.0006–0.0008)** because it's 3× faster than a 24 GB card forced into offload.
- **24 GB card (A5000/3090/4090) only viable with `ZIMAGE_OFFLOAD=1`** → fits, but ~20 s/img.
- Optimize backlog: partial offload (only the text encoder on CPU) may fit 24 GB at ~near-full speed — untested.

## Optimization pass (4090, 2026-07-18)

Goal: lowest $/1k at equal quality. All configs quality-A/B'd against the bf16 baseline.

| Config (4090, 1024²) | s/img | img/hr | $/1k secure | quality |
|---|---|---|---|---|
| bf16, 8-step, compiled (start) | 3.40 | 1058 | $0.66 | baseline |
| **fp8-dynamic** (fp8 *matmul*, Ada+) | 2.21 | 1632 | $0.42 | lossless ✅ |
| 6 steps (bf16) | 2.62 | 1374 | — | equivalent ✅ |
| 4 steps (bf16) | 1.84 | 1957 | — | good, trajectory drifts |
| **fp8-dynamic + 6 steps** ← deploy config | **1.76** | **2048** | **$0.34** (~$0.17 community) | **equivalent ✅** |

**Winners (all quality-verified):**
- **fp8-dynamic quant** (`torchao float8_dynamic_activation_float8_weight` on the DiT, skipping layers
  <1024) — real fp8 tensor-core matmul, **+35%**, VRAM → **12.6 GB**. Ada+ only (Ampere can't) — this is
  what flips the deploy card to a 4090-class Ada. `QUANT=dyn_fp8` in `optimize.py`.
- **6 steps** — visually equivalent to 8, **+30%**. (4 steps still good but the denoise path drifts.)
- VAE compile — small, folded in.

**Dead end (fully explored): `torch.compile(mode="max-autotune")`.** It first thrashed on the
**complex-RoPE compile bug** ([diffusers #12668](https://github.com/huggingface/diffusers/issues/12668):
`view_as_complex`/`polar` RoPE, TorchInductor can't codegen → graph breaks). We wrote the
**real-valued RoPE patch** (`scripts/rope_patch.py`, validated identical: unit diff 3.6e-07, images
identical) which **unlocks `fullgraph=True`** (34/34 blocks compile clean). But the payoff didn't
materialize: max-autotune-no-cudagraphs measured **4.699s vs default 4.767s = ~1.4%** (A40), far below
the hoped +10–25% — because Z-Image is **memory-bandwidth-bound** (max-autotune tunes *compute* kernels)
and `dynamic=True` (needed for variable prompt lengths) constrains it. **Verdict: not worth deploying.**
`mode="default"` captures the compile wins. The RoPE patch is kept (fullgraph-ready) but off by default.
(max-autotune also needs `-no-cudagraphs` — plain max-autotune errors on the diffusion loop's buffer reuse.)

**Net: original A40 bf16 $0.60/1k → 4090 fp8-dynamic + 6 steps ~$0.34/1k secure (~$0.17 community)** —
roughly halved, equal quality, and 12.6 GB fits cheap 16 GB Ada cards.

## Prompting

Model-specific prompt-craft (depth-of-field control, text-in-image, negative-prompt caveat,
photographic cues) lives in **[PROMPTING.md](PROMPTING.md)** — useful for whatever surface builds
prompt templates. Key one: background blur is a **prompt** choice (`85mm`/`bokeh` → blurred;
`f/11`/`deep depth of field`/`sharp throughout` → sharp background), not a model limitation.

## Throughput benchmark — dedicated-pod deploy decision (2026-07-18)

Goal: best **$/1,000 images** at bf16, 8-step, 1024², saturated. Measured on scratch pods
(`scripts/bench.py`). Secure on-demand rates (what a dedicated prod pod would use, like Batman).

| Card | compile | s/img | img/hr | $/hr (secure) | **$/1k** |
|---|---|---|---|---|---|
| A40 48 GB (Ampere) | off | 6.38 | 565 | $0.44 | $0.78 |
| **A40 48 GB (Ampere)** | **on** | **4.90** | **735** | **$0.44** | **$0.60** |
| RTX PRO 4500 32 GB (Blackwell) | off | 4.63 | 778 | $0.74 | $0.95 |
| RTX PRO 4500 32 GB (Blackwell) | on | 3.65 | 985 | $0.74 | $0.75 |

**Findings (some counterintuitive):**
1. **Batching gives ZERO throughput gain** — the 6B DiT at 1024² is compute-bound; a single image
   already saturates the GPU (img/s flat across batch 1→8; s/call scales linearly). So on this model,
   **throughput = 1/latency** and the pod effectively runs one image at a time. Batching only raises
   VRAM, not throughput.
2. **torch.compile is a free ~20–25% win** — always enable it (flash-attn stays OFF, it breaks the build).
3. **Silicon spread is small** (~34%: A40 4.9 s → Blackwell 3.65 s compiled) — it's bandwidth/compute
   bound, so newer cards don't dramatically pull ahead.
4. **At secure rates, cheap Ampere wins.** Blackwell is 34% faster but 68% pricier ($0.74 vs $0.44),
   so the A40/A6000 is cheaper per image. Speed premium < price premium.

**bf16 floor (now): ~$0.60/1k on an A40/A6000 48 GB (Ampere) + torch.compile.** ~8× under fal's $0.005.

**The real floor is a phase-2 lever (fp8 — A/B-tested + measured on a 4090, see below):**
fp8-quantize *only the Qwen3 text encoder* (~−4 GB, embeddings so quality-safe) → fits a **24 GB
RTX 4090** and is quality-lossless.

### Confirmed on a 4090 (fp8-TE, compiled)

| Card | mode | s/img | img/hr | peak VRAM | $/1k (secure) | $/1k (community*) |
|---|---|---|---|---|---|---|
| A40 48 GB | bf16 | 4.90 | 735 | 23.3 GB | $0.60 ($0.44/hr) | ~$0.41 |
| **RTX 4090 24 GB** | **fp8-TE** | **3.43** | **1050** | **19.6 GB (fits ✅)** | **$0.66 ($0.69/hr)** | **~$0.32** |

\* community/spot ≈ the `gpus` list price (roughly ½ of secure).

**The decisive insight: the *cloud tier* dominates, not the card.** fp8-TE on the 4090 is ~30%
faster than bf16 on the A40 — but at **secure** rates the 4090 is 57% pricier, so it's actually
*worse* per image ($0.66 vs $0.60). The 4090's win only appears at **community rates (~$0.32/1k)**.
So the earlier "$0.26–0.35" was really a *community-rate* number, now confirmed.

**Deploy conclusion:**
- **Reliable/secure pod (like Batman):** cheapest is **A40/A6000 bf16 + compile ≈ $0.60/1k**. The
  4090 doesn't help here.
- **Community/spot pod (cheaper, needs a watchdog):** **4090 + fp8-TE ≈ $0.32/1k** is the floor.
- **Biggest untested lever:** RunPod **committed/reserved** pricing (~−40% on an always-on pod) —
  would drop either path further and is the real dedicated-pod economics.
- Either way, fp8-TE is proven (fits 24 GB, lossless) — worth adopting when the deploy card is a 24 GB one.

### fp8 quality A/B (2026-07-18, `scripts/quant_compare.py`, identical prompts+seeds)

| Mode | Latency (A40) | Peak VRAM | Quality vs bf16 |
|---|---|---|---|
| bf16 (baseline) | 6.37 s | 23.3 GB | — |
| **fp8 text-encoder** | 6.41 s (=) | **19.6 GB** → fits 24 GB | **visually lossless** — portrait near pixel-identical, "ELEVATE" text perfect |
| full fp8 (TE + DiT) | 7.08 s (slower on Ampere*) | 13.4 GB → fits 16 GB | high quality, minor composition drift; no degradation |

\* fp8 is weight-only here → dequantizes to bf16 on Ampere (no fp8 matmul), so no speedup on the A40;
on Ada/Blackwell (native fp8) full-fp8 would also be *faster*, not just smaller.

**Verdict: fp8-text-encoder is the free lunch** — same speed, same quality, −3.7 GB → unlocks the
cheap fast 24 GB 4090. This is the deploy config to pursue. Full-fp8 is the option if we want to fit
even smaller cards or exploit native-fp8 speed on Ada/Blackwell (re-A/B the DiT drift if adopted).

**Also a bigger lever than the card: the cloud tier.** Community/spot ≈ ½ of secure, and RunPod
reserved/committed pricing (~−40%) applies to an always-on pod — either would drop every number above.

## Architecture

```
handler.py  (RunPod serverless entrypoint: {"input":{...}} -> {"images":[b64png], "meta":{}})
   └─ engine.py  (transport-agnostic: load_pipeline() once + generate(); reusable for a pod HTTP server later)
Dockerfile        small deps+code image (weights NOT baked) -> ghcr.io/borjagm1/zimage-worker
weights           on a RunPod NETWORK VOLUME at /runpod-volume/Z-Image-Turbo (see below)
```

**Why weights on a volume, not baked:** baking ~33 GB makes a ~40 GB image that may exceed the
GH Actions runner disk and forces a full re-push on every code change — fatal for iteration.
Volume → the image stays small, code rebuilds are fast, weights download once. (To bake anyway,
uncomment the download step in the `Dockerfile`.)

## Request contract

```jsonc
{ "input": {
    "prompt": "a photorealistic red panda astronaut, studio light",  // required
    "negative_prompt": null,      // optional (no-op at guidance 0)
    "width": 1024, "height": 1024, // optional, snapped to /16
    "steps": 8,                    // optional
    "guidance_scale": 0.0,         // optional; keep 0 for Turbo
    "seed": 42,                    // optional; omit for random
    "num_images": 1                // optional (<= 4)
} }
```
Response: `{ "images": ["<base64 png>", ...], "meta": {width,height,steps,seed,count,latency_s,...} }`.
Errors are sanitized (`{"error": "..."}`) — no internal paths/model ids leaked.

## Deploy (once GHCR + RunPod are wired)

1. **Build the image** — push to `main` (or run `build-worker` manually) → `ghcr.io/borjagm1/zimage-worker:latest`.
   Make the GHCR package **public** so RunPod can pull it.
2. **Create + populate the network volume** (one-time): create a RunPod network volume (~40 GB),
   mount it on any pod, and run `ZIMAGE_MODEL_DIR=/runpod-volume/Z-Image-Turbo python download_weights.py`.
3. **Create the serverless endpoint** from the image, attaching the volume. **Card: 48 GB Ampere
   (A6000/A40)** for full speed — see "Validation". (On a 24 GB card, set `ZIMAGE_OFFLOAD=1`.)
4. **Smoke test:**
   ```bash
   RUNPOD_API_KEY=... ENDPOINT_ID=<id> python3 scripts/smoke_test.py \
     --prompt "a red panda astronaut, studio photo" --steps 8 --seed 42 --out out.png
   ```

> Provisioning tokens live on vps1 (`/opt/voicer/data/…`), never on a command line — reuse the
> elevate `.claude/skills/runpod-provision/` scripts + scratch-pod ops. Never touch live prod pods.

## Optimize backlog (the "iterate" phase)

- ✅ Done: e2e validation, dep-stack pinning, throughput+VRAM (A40/4090/Blackwell), fp8 A/B (lossless),
  **fp8-dynamic + 6-step optimization pass** (~$0.34/1k secure), prompt-craft, DoF control.
- ✅ Confirmed dead: batching (compute-bound), 2 instances/GPU, SDPA/flash fiddling, TF32.
- ~~RoPE rewrite → unlock max-autotune~~ **DONE + measured: ~1.4% only (dud).** RoPE patch works
  (`rope_patch.py`, fullgraph-ready, validated) but max-autotune doesn't help this bandwidth-bound
  model. Kept off by default; don't chase further.
- **Cheaper-card sweep**: fp8-dynamic fits 12.6 GB → a 16–20 GB Ada card (RTX 4000 Ada ~$0.20, 4080 16GB)
  could undercut the 4090 $/hr. Just re-run `bench.py QUANT=dyn_fp8` on each.
- Stage overlap (text-encode/VAE of adjacent jobs on a side stream) — est. +5–12%.
- LoRA hot-swap (Z-Image LoRAs are base-specific; house styles) — see the research note §6.
- Wire the endpoint (GitHub repo → GHCR → pod + network volume) and smoke-test.
