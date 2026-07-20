# Reference images / editing on Z-Image — research + plan (2026-07-20)

Research (Grok web sweep + primary sources) into ref/edit capability for the Batman image model.
Trigger: users want refs mostly for **character / environment consistency**.

## The ecosystem, verified

- **Z-Image-Edit: UNRELEASED** ("to be released" since Nov 2025; official model zoo still lists it +
  Omni-Base as pending, community begging). Planned spec: 50-step + CFG ≈ several× slower than Turbo,
  visual quality rated below Turbo for plain gen → **never a Turbo substitute**, and 2× fp8 models
  (~28GB) don't fit resident on the 20GB card anyway.
- **ControlNet exists and is official-ecosystem**: `alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1`
  (Apache-2.0). Union modes: canny/HED/depth/pose/MLSD/scribble/gray + **inpaint mode**; separate
  **Tile** (upscale). Use the **`-8steps` distilled variants** (keep Turbo speed) and **lite** (~2GB;
  full is 6.7GB, tight on 20GB). `control_context_scale` ~0.65–1.0. Composes with LoRAs (proven in
  community workflows). Do NOT mix Turbo CNs with base Z-Image or vice versa.
- **diffusers support**: `ZImageControlNetPipeline` + `ZImageControlNetInpaintPipeline` +
  `ZImageImg2ImgPipeline` + `ZImageInpaintPipeline` exist on diffusers **git main** (newer than our
  pinned 0.38; undocumented, test gaps; known CFG>1 bug is irrelevant — Turbo runs guidance 0).
- **No identity path exists**: no IP-Adapter/InstantID/PuLID for Z-Image at all. True instruction
  editing ("remove the hat", no mask) = Qwen-Image-Edit (~20GB-class, 2nd pod) or wait for Edit/Omni.
- The YouTube tutorial (watch?v=-Ored0FLKl0) = ComfyUI walkthrough of the Fun Union ControlNet
  (structural ref), with Florence-2 (text→mask auto-masking) + QoL nodes around it.

## What fits ONE 20GB pod without touching plain-gen quality

(Adapter paths only engage when a ref is supplied — Default/LoRA t2i stays bit-identical.)

1. **Structural ref** — CN Union 2.1 lite 8-step (~2GB): same pose/layout/edges, new content/style.
2. **img2img** — same weights, zero new VRAM: variations + "restyle this image with a style LoRA".
3. **Inpaint** — same weights (+CN inpaint mode for continuity): masked edits = **environment
   consistency** (same scene, change one region). Phase-2 sugar: Florence-2 text→auto-mask.
4. Optional: Tile lite (upscale/detail), gray→color.

## Consistency honesty (the actual user need)

- **Environment consistency** → inpaint (#3) + img2img (#2): real today.
- **Character consistency in NEW scenes** → NOT solved by 1/2/3. Only real answer on Z-Image:
  **character LoRAs** (we already run LoRA hot-swap; training via e.g.
  `ostris/zimage_turbo_training_adapter` — the ecosystem-standard Turbo training adapter).
  Phase 2 product call: house character LoRAs first; "train your character" pipeline later.
- ControlNet pose/depth + a detailed character prompt + style LoRA = weak/approximate identity only.

## Validation plan (one scratch-pod afternoon, AFTER Batman launch)

1. Bump a scratch env to diffusers main; confirm fp8 + block-compile + LoRA-hotswap recipe still
   recompile-free with img2img/inpaint pipelines (shared weights) and with CN lite attached.
2. Measure peak VRAM: 14.2GB stack + 2GB CN lite + activations (+preprocessors: canny=free/OpenCV,
   depth/pose=small extra models) on 20GB. Fallbacks: CN load-on-demand, fp8 the CN, or L4 24GB $0.39.
3. Quality A/B: CN-8step-lite structural fidelity; img2img strength sweep; inpaint blends.
4. Then wire: worker params (reference_image, mode, strength, mask) → server.py → zimage_client →
   worker → API/UI (reuse the existing ref-upload UI we currently hide for Batman).

## Verdict

Turbo stays the spine. Ship refs/edits ADDITIVELY on the same pod (img2img → inpaint → CN lite);
char consistency = LoRA story; instruction-edit/identity = future 2nd model (Qwen-Image-Edit) or
Tongyi finally shipping Edit/Omni. Nothing here blocks the current launch.
