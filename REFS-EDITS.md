# Reference images / editing on Z-Image — research + plan (2026-07-20)

Research (Grok web sweep + primary sources + follow-up product discussion) into ref/edit
capability for the Batman image model.
Trigger: users want refs mostly for **character / environment consistency** — and characters are
**per-video ephemeral** (each video uses different chars), so per-character LoRA training is
product-impractical. Zero-shot identity from one image is the real requirement.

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
  Same weights we already run — new pipeline code only.
- **No identity path exists on Z-Image**: no IP-Adapter/InstantID/PuLID at all, and prompt-only
  consistency is coarse (see below). True zero-shot identity = a second model (Qwen-Image-Edit).
- The YouTube tutorial (watch?v=-Ored0FLKl0) = ComfyUI walkthrough of the Fun Union ControlNet
  (structural ref), with Florence-2 (text→mask auto-masking) + QoL nodes around it.

## Prompt-only character consistency (measured expectations, to be validated)

- Same prompt + same seed = deterministic identical image; **seed does NOT survive pose/scene
  changes** (seed fixes initial noise; new prompt → new trajectory). Community confirms.
- Detailed "character block" prompt (hair/outfit/palette/build spelled out): **coarse attributes
  hold, exact face redraws** — "same casting call, different actor."
- Style decides the ceiling: stylized chars (anime/ghibli/3d/pixel — identity = costume/palette/
  silhouette) read as "same character" maybe ~70–80% of the time; photoreal faces ~40–60%
  (eyeball estimates — the consistency grid below is the real answer).
- Community "multi-turn chat-template prompting" trick (LLM text encoder) helps at the margin.

## The two-model division of labor (the product mental model)

**img2img and edit-models preserve OPPOSITE things:**

| | keeps | changes | tool for |
|---|---|---|---|
| **Z-Image img2img (+LoRA)** | composition/layout | content/style (redraws) | restyle-in-place into OUR exact catalog styles |
| **Qwen-Image-Edit** | identity (char/subject) | scene/pose/anything | "same char, new scene", arbitrary edits |

- **Z-Image = style authority**: our 10 LoRAs, fast t2i, catalog restyles via img2img. It can NOT
  put a char in a new scene (that's the opposite of what img2img preserves).
- **Qwen-Image-Edit (2509+) = identity authority**: "same person, new pose/scene" is its headline
  capability, incl. multi-image mode (char + scene ref). Style rides along because output inherits
  input appearance; stylized chars survive BETTER than photoreal. Known failure: aggressive scene
  changes drift toward Qwen's house aesthetic → the Ghibli-in→Ghibli-out A/B is make-or-break.
- **Star, not chain**: drift accumulates over consecutive edits (~10 chained turns → deformation/
  texture collapse per FreqEdit paper). Product rule: always edit from the ORIGINAL frame; enforce
  in UI/API by passing the stored original as ref.
- Input provenance doesn't matter: both img2img and Qwen-Edit accept any image (user uploads,
  generated elsewhere) — supports "generate the char wherever" workflows.

## Catalog-to-catalog restyle (ghibli frame → 3d style, etc.)

1. **Z-Image img2img + target LoRA** — direct route, guaranteed exact catalog aesthetic (it IS the
   LoRA). Trade-off is the strength dial: low = identity holds/timid restyle, high = full
   conversion/char drifts. Adjacent styles probably fine; big jumps (realistic→pixel) wobble.
   Strength sweep = validation-grid row.
2. **Qwen-Edit multi-image style-exemplar** (zero training): "restyle image 1 like image 2" with a
   Z-Image-generated style exemplar as image 2. Might be good enough — test before training anything.
3. **★ FUTURE — distill our catalog into Qwen** (saved idea, Borja approved keeping): train
   Qwen-Edit **style** LoRAs from our own Z-Image outputs — generate ~100 imgs per style with our
   LoRA, train a Qwen-side style LoRA on them. Unlike per-char LoRAs this is **10 fixed styles,
   trained once** — viable economics. Result: identity-preserving restyle into (near-)exact catalog
   styles = the dream behavior. Qwen-Edit fully supports LoRAs (Lightning 8-step IS one; composes).
   Our Z-Image LoRAs are NOT portable (different arch) — distillation via our own outputs is the bridge.
4. Compose trick (speculative, one grid cell): Qwen-Edit re-scene → light Z-Image img2img pass with
   target LoRA to re-anchor exact catalog style if the edit drifted.

## Hosting / cost shapes (RunPod, prices = listed on-demand 2026-07-20; secure runs a bit higher)

- Current 20GB RTX 4000 Ada ($0.26 secure): Z-Image stack 14.2GB resident. **Both models do NOT
  fit**; swap-on-demand takes t2i down during edits — no.
- **32GB sweet spot**: RTX PRO 4500 Blackwell (~$0.34) / RTX 5000 Ada (~$0.49): Z-Image fp8 +
  Qwen-Edit Q4-GGUF (~12–13GB transformer) + Lightning 8-step *should* fit. Needs validation
  (Q4 edit quality; Blackwell vs torch 2.7/torchao/compile). +30–90% cost.
- 48GB Ada (L40 $0.69 / RTX 6000 Ada $0.74): both resident at fp8, zero quant risk, ~2.7× cost.
- **Trap**: A6000/A40 48GB (~$0.33–0.35) are Ampere → no fp8 compute → Z-Image ~half speed. Ruled out.
- One GPU serializes: each Lightning edit (~10–20s) displaces ~2–3 t2i images. Fine at launch
  volume; the reason to split at scale.
- Cheapest if edit traffic stays small: keep the $0.26 pod + **serverless/scale-to-zero Qwen-Edit**
  (near-$0 idle; 1–2min cold starts acceptable for an "advanced" feature).
- Qwen-Image-Edit footprints (community): fp8 wants ~24GB (17GB+ w/ Lightning on 3090-class);
  GGUF Q4_K_S 12.1GB / Q4_K_M 13.1GB / Q6_K 16.8GB (transformer only; + Qwen2.5-VL text encoder).

## What fits ONE 20GB pod without touching plain-gen quality

(Adapter paths only engage when a ref is supplied — Default/LoRA t2i stays bit-identical.)

1. **Structural ref** — CN Union 2.1 lite 8-step (~2GB): same pose/layout/edges, new content/style.
2. **img2img** — same weights, zero new VRAM: variations + catalog restyles (see above).
3. **Inpaint** — same weights (+CN inpaint mode for continuity): masked edits = **environment
   consistency** (same scene, change one region). Phase-2 sugar: Florence-2 text→auto-mask.
4. Optional: Tile lite (upscale/detail), gray→color.

## Validation plan (scratch pods; phase A = 20GB prod-parity, phase B = 32GB)

**Phase A — Z-Image img2img (RTX 4000 Ada):**
1. Bump to diffusers main; confirm fp8 + block-compile + LoRA-hotswap recipe still recompile-free
   with `ZImageImg2ImgPipeline` (shared weights). Measure VRAM/timing.
2. Grid: ghibli char frame → img2img restyle to 3d/anime/pixel/oil at strength 0.3/0.5/0.7/0.9 +
   same-style variations. Judge composition survival, identity drift, style fidelity.
3. Prompt-only consistency grid: 1 char block × 8 scenes × stylized vs realistic (+ chat-template
   trick) — puts numbers on the ~70–80%/~40–60% estimates.

**Phase B — Qwen-Image-Edit (RTX 5000 Ada 32GB — doubles as co-residency test):**
1. Qwen-Edit 2509 + Lightning 8-step: our ghibli frame → 5 new scenes. Judge identity + whether
   output stays OUR Ghibli (the make-or-break A/B).
2. Multi-image style-exemplar restyle test.
3. Quant ladder: fp8 vs Q6 vs Q4 edit quality.
4. Co-residency: load Z-Image stack + Qwen-Edit quantized together, measure peak VRAM + contention.
5. Star-vs-chain drift demo (optional).

Then wire: worker params (reference_image, mode, strength, mask) → server.py → zimage_client →
worker → API/UI (reuse the existing ref-upload UI we currently hide for Batman).

## Stack findings from phase A (2026-07-20, 4090 scratch pod z7sp45eb3huxrl)

- **`ZImageImg2ImgPipeline` is in STABLE diffusers 0.39.0** — no git-main needed. git-main is
  actually UNINSTALLABLE with our stack (requires huggingface_hub>=1.23; transformers 4.x needs <1.0).
  0.39.0 + transformers 4.57.6 + torch 2.7/torchao 0.17/peft 0.19.1 coexist cleanly.
- **⚠️ NEVER `from_pipe` with the quantized stack.** `ZImageImg2ImgPipeline.from_pipe(pipe)` mutates
  the shared fp8-quantized text encoder: every later encode (even on the ORIGINAL t2i pipe) crashes
  with `expected mat1 and mat2 to have the same dtype: float != c10::BFloat16` inside Qwen3 forward,
  and it duplicates ~2GB VRAM despite reporting shared modules. Bisected 2026-07-20 (4-variant + 4-variant
  rounds: rope/LoRA/DiT-quant/compile all innocent; from_pipe reproduces it 2/2; components-path passes).
  **FIX: `i2i = ZImageImg2ImgPipeline(**pipe.components)`** — shares everything, adds 0 VRAM, and the
  full prod recipe (TE-fp8 + DiT-fp8 + RoPE patch + block compile + hotswap) then passes with a real
  img2img call. TE-fp8 itself is NOT a 0.39 casualty — earlier suspicion withdrawn.


## Phase A RESULTS (2026-07-20, DONE — grid artifact "phase-a-img2img")

- **img2img on the prod stack: FULL PASS.** Recompile-free against the t2i-compiled blocks (44 gens,
  error_on_recompile enforced), **VRAM 14.2GB — identical to t2i-only** (img2img costs nothing),
  ~2.6s/img on 4090. Pipeline from **stable diffusers 0.39.0**.
- **Catalog restyle works better than hoped: sweet spot ~0.5 strength** (not 0.7) — ghibli→3D at 0.5
  is a COMPLETE style conversion keeping pose/outfit/satchel/scene/eyes. 0.9 = "different actor."
  Pixel at 0.7 = same kid in pixel art. Steps 8 vs 16 at low strength: minor difference.
- **Prompt-only consistency (stylized) is STRONG** — better than the ~70-80% estimate: the 8-scene
  ghibli row reads as the same boy nearly every frame (char block + style LoRA + fixed seed).
  Ghibli-class channels get usable consistency TODAY with zero refs.
- **Photoreal confirms the gap**: same char block → different ginger kid per scene. This is the hole
  only an edit model fills.

## Phase B RESULTS (2026-07-20, DONE — grid artifact "phase-b-qwen-edit"; Q4_K_M + Lightning-8step + cfg1, the CHEAPEST config — quality ladder untested)

- **Photoreal identity: STRONG WIN.** base_real → night market / rainy street = visibly the SAME kid
  (face, outfit, satchel) in a fully re-rendered scene. Qwen-Edit solves photoreal char consistency
  even at Q4+Lightning.
- **Stylized (our ghibli LoRA) identity in NEW scenes: 1.5/5 usable — NOT shippable at this config**
  (Borja concurs, full-cell review). Per cell: market FAIL (chibi kid, house-anime), rainy-street
  **PASS** (same boy + close style — proves it CAN work), beach FAIL (sticker-chibi), snowy FAIL
  (different cartoon kid), campfire HALF (char survives, style flattens to western cartoon).
  **Failure mode is consistent, not random**: always collapses toward Qwen's chibi/"cute kid" prior +
  modernized outfit, and hits hardest on bright/cheery scenes (beach/market/snow) while moody scenes
  matching the source register (rain/campfire) hold. Per-request unpredictability is the killer.
  UNTESTED remedies: Q6/bf16, 40-step + true CFG **without Lightning** (distillation collapses toward
  the prior — prime suspect), prompt engineering, ★distillation LoRAs ([BOR-34]).
  → Launch scoping: Qwen char-consistency = PHOTOREAL-ONLY feature; stylized channels are already
  served by phase A tools (prompt-block consistency + img2img restyles).
- **Restyle-in-place (same scene) works even for stylized**: ghibli→"3D render style" kept the boy,
  outfit, pose, meadow — a credible rival to img2img for same-scene restyles (img2img still nails OUR
  exact LoRA aesthetic; Qwen gives generic-3D but keeps identity harder).
- **Exemplar style transfer ("style of image 2"): WEAK at this config** — went kawaii-chibi, not our
  ghibli. Consistent with the stylized-drift failure above.
- **Chain vs star: chain is DEAD** — by hop 3 a completely different character (salmon hair, school
  uniform). Star-only confirmed as a hard product rule.
- **Ops findings:** GGUF Q4 loads in ~16-22s; Lightning LoRA loads onto GGUF fine; **repeated pipe()
  calls under enable_model_cpu_offload WEDGE after ~3 calls** (silent hang, 2/2 repro) → workaround =
  process-per-edit (22s load + 60s edit each, rock solid). Peak VRAM 19.09GB (offload, 1024²) —
  meaning a 24GB card CAN serve Qwen-Edit alone, but **co-residency with our 14.2GB Z-Image stack
  does NOT fit 32GB** (Q4 13GB + TE + activations ≈ 19-20GB working set). Revised hosting shapes:
  two pods (t2i $0.26 + edit 24GB-class) OR 48GB Ada single pod OR serverless edit. The "32GB
  sweet spot" from the pre-measurement section is dead.

## Phase C RESULTS — no-Lightning quality ladder (2026-07-20, DONE — grid artifact "phase-c-ladder")

Rungs: Q4 no-Lightning (40st/cfg4) · Q6 no-Lightning · Q6+Lightning, same prompts/seed as phase B.
Per-scene, all four configs (incl. phase B Q4+Lightning baseline):

| scene | Q4+L | Q4 noL | Q6 noL | Q6+L |
|---|---|---|---|---|
| market | FAIL | FAIL | FAIL | FAIL |
| rainy | PASS | PASS+ | PASS+ | — |
| beach | FAIL | FAIL | FAIL | — |
| snowy | FAIL | FAIL (same wrong adult-hiker img as Q6!) | FAIL | — |
| campfire | HALF | — | **PASS** | — |
| exemplar | FAIL | — | **BIG improvement** (our ghibli style transfers; identity binds to style-ref not content-ref) | — |

- **Lightning and quant are EXONERATED**: market/beach/snowy fail identically in every config, and
  Q4-noL vs Q6-noL converge on nearly the same wrong images → the failure is deterministic
  prompt/scene conditioning in 2509 itself (bright/cheery target scenes override "keep the art
  style"), not distillation collapse, not quant noise. bf16 unlikely to differ (Q4≡Q6 behavior).
- **No-Lightning DOES lift the borderline cells**: campfire HALF→PASS, rainy PASS→PASS+, and the
  exemplar goes from kawaii-junk to a genuinely-our-ghibli restyle (caveat: it took the CHARACTER
  from the style ref too — content/style binding across 2 input images is loose). Cost: 166-247s
  per edit w/ offload (~3-4× Lightning).
- **Remaining stylized levers**: (a) CHEAP NEXT TEST — enrich the edit prompt with the full char
  block + style descriptors instead of bare "keep the same art style"; (b) ★distillation LoRAs
  ([BOR-34]) — now the principal path; (c) bf16 — low expected value.
- Photoreal-only launch scoping UNCHANGED (that path never needed rescuing).

## BAKE-OFF RESULTS (2026-07-20, DONE — grid artifact "bake-off-final") — WE HAVE A WINNER

**FLUX.2 klein 4B (Apache-2.0) SWEEPS the grid**: stylized identity ≥4/5 with the BARE prompt —
including night market + snowy pass + beach, the scenes NO Qwen config ever passed — photoreal PASS,
best exemplar of any model (kept content-identity from image 1 + style from image 2, the binding
Qwen always got backwards). **3.7s median/edit (range 3.7–5.6s), 18.6GB VRAM resident, 18s load,
4 steps, zero optimization work.** Enriched char-block prompt further improves detail fidelity
(eye color, freckles) — worth using in prod. Style caveat: renders our boy slightly cuter/rounder
than the exact LoRA look — "close ghibli-family", identity unmistakable; style-anchor img2img pass
or a klein LoRA can close the gap.

DNFs (all recorded in validation/bakeoff/): **Qwen-2511 Q4 GGUF wedges at denoise step 0 under
diffusers 0.39** (2/2 quant providers — unsloth + vantagewithai; 19.5GB on GPU, 11% util, PCIe/dequant
thrash; 2509 GGUF runs fine on the identical code path → 2511-specific arch/mapping issue; retest via
Nunchaku INT4 = backlog). **LongCat-Image-Edit: 4 rounds of failures** (23GB bf16 doesn't fit 24GB
resident → offload; 1024² input → 50GB attention alloc → resize to 768 needed; then silent post-denoise
death every run — pipeline immature on our stack; also 50-step/104s = fails the speed bar regardless).
**LongCat-Edit-Turbo: download failed 3× (hf writer errors) — never tested.**

**PRODUCT DIRECTION: klein 4B is the self-hosted edit model.** Fast bar: cleared (3.7s ≈ Batman t2i
speed). License: cleared. Identity: cleared for BOTH stylized and photoreal — the thing nothing else
open does. Next steps: (1) productization plan (own worker repo à la zimage-worker; 13GB model —
maybe co-residency with Z-Image on a bigger single card, or own cheap pod, or serverless);
(2) re-aim ★distillation [BOR-34] at klein (its style drift is small — a klein style-LoRA per catalog
style would close it); (3) 2511-via-Nunchaku retest = low-priority backlog.

## klein PHASE-2 GRID (2026-07-20, DONE — artifact "klein-phase2"; A5000 $0.27/hr, 21 cells, median 5.8s)

Borja's gap-check answered — the full edit feature-set, all PASS or better:
- **Poses (6/6)**: sitting/reading, running side-view, from-behind, laughing close-up, jump, bicycle —
  full re-synthesis with identity + style intact. The real identity test, passed.
- **Catalog restyle in place (4/4)**: ghibli→3D/pixel/oil all convert cleanly; ghibli→PHOTOREAL is
  remarkable (real boy, same outfit/scene; age reads younger — minor drift).
- **Other source styles (4/4)**: 3D char and pixel char as SOURCES hold identity+style into new
  scenes; photoreal pose change works. Identity is style-agnostic.
- **Local edits (3/3)**: satchel removal is surgical (everything else pixel-faithful), umbrella+rain
  add works, smile edit works.
- **Multi-ref (2/2)**: char + scene photo composes correctly (minor outfit drift from scene ref);
  char + style exemplar works.
- **Chain (graceful)**: hop-2 identity stays PERFECT (vs Qwen's total replacement); only instruction
  adherence drifts (added rain to market instead of moving streets). Star-pattern still recommended,
  but chain is not catastrophic on klein.
- **Ampere datapoint**: 5.8s median on an A5000 at $0.27/hr — klein needs no fp8/Ada tricks; the
  CHEAPEST 24GB cards serve it. Edit-capacity economics ≈ $0.27/hr per ~600 edits/hr.

## klein PHASE-3 — detail-dense characters (2026-07-20, DONE — artifact "klein-phase3-chars"; 3090, 18 cells, median 6.9s)

Borja's real-usage stress test: two detail-loaded characters (sources generated by klein t2i —
also validates "char born anywhere"), 8 poses/scenes each, star pattern, graded SIDED details.

- **Sky-pirate (stylized)**: eyepatch side, three beard rings, goggled tricorn, mechanical hand,
  shoulder drake, sash stripes, double brass buttons — ALL survive all 8 cells, including the
  tavern cell holding the mug IN the mechanical hand as prompted, a from-behind view, a rigging
  climb from below, and a rain close-up (style registers slightly grittier at close zoom — the one
  note). Prop/scene/pose interaction all correct.
- **Photographer (photoreal)**: eyebrow-scar side, septum ring, braid side, freckles, enamel-pin
  jacket, forearm-tattoo arm, camera strap — consistent across all 8; the FACE is recognizably the
  same person in every frame (the hardest photoreal ask). t2i source itself mirrored one prompt
  detail (tattoo arm), but edits preserve the SOURCE faithfully — which is the product-relevant
  guarantee.
- Verdict: klein handles production-grade character complexity. Ready for productization.

## Verdict

Turbo stays the spine. Ship refs/edits ADDITIVELY on the same pod (img2img → inpaint → CN lite);
zero-shot char consistency = **Qwen-Image-Edit** as second model (serverless or 32GB co-residency —
NOT per-char LoRAs, rejected: chars are per-video ephemeral); catalog styles become portable to the
edit path via the **style-distillation** idea above. Instruction-edit/identity on Z-Image itself =
wait for Tongyi shipping Edit/Omni. Nothing here blocks the current launch.
