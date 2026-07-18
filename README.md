# zimage-worker

RunPod **serverless** worker for **Z-Image Turbo** (Alibaba Tongyi-MAI, **Apache-2.0** on
code + weights) — a 6B single-stream DiT (`ZImagePipeline`) that does high-quality
text→image in **~8 steps**, ~sub-second on datacenter GPUs, comfortable in **~12 GB VRAM
(bf16)** on a 24 GB A5000/4090.

First self-hosted **image** model for Elevate/TubeChef. Sibling of `cosyvoice-worker`
(same per-model-repo pattern; see the elevate monorepo `.claude/skills/self-hosted-workers.md`).
Background + the model shortlist that led here: `cosyvoice-worker/RESEARCH-image-video-selfhosting.md`.

> Status: **first cut — not yet deployed/tested.** Built to be deployed on RunPod, then
> iterated + optimized. Numbers above are from the model card, not yet measured on our pods.

## Inference facts (verified vs the HF card, 2026-07)

- Stock `diffusers==0.38.0` (`ZImagePipeline`) — **no ComfyUI, no custom repo**. `transformers>=4.51`
  (Qwen3 text encoder), torch 2.4.1/cu121, bf16.
- **`guidance_scale=0.0`** (Turbo is distilled without CFG; non-zero degrades quality, and
  `negative_prompt` is a no-op at guidance 0). **`num_inference_steps≈8`**. **height/width must be
  ÷16** (snapped server-side).
- Weights **~33 GB fp32** on disk. VRAM ~12 GB in bf16.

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
3. **Create the serverless endpoint** from the image, attaching the volume (24 GB card: A5000/4090).
4. **Smoke test:**
   ```bash
   RUNPOD_API_KEY=... ENDPOINT_ID=<id> python3 scripts/smoke_test.py \
     --prompt "a red panda astronaut, studio photo" --steps 8 --seed 42 --out out.png
   ```

> Provisioning tokens live on vps1 (`/opt/voicer/data/…`), never on a command line — reuse the
> elevate `.claude/skills/runpod-provision/` scripts + scratch-pod ops. Never touch live prod pods.

## Optimize backlog (the "iterate" phase)

- Measure real latency / VRAM / quality on A5000 vs 4090 (steps 8 vs 9; 1024² and larger).
- `torch.compile` + Flash-Attention (both supported) for throughput.
- Concurrency / batching per worker (`num_images_per_prompt`, request batching) → cost/1M images.
- Consider bf16-converted weights on the volume (~16 GB) to speed cold loads.
- LoRA hot-swap support (Z-Image LoRAs are base-specific; house styles) — see the research note §6.
- Port the same `engine.py` behind an always-on pod HTTP server if sustained volume beats serverless.
