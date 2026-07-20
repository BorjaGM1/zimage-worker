# Open edit-model landscape survey (2026-07-20, Grok deep research + direct verification)

I'll research each model family and the identity/speed stack against July 2026 sources — Hugging Face, papers, and community threads — then rank candidates against your stylized + commercial + 5–15s constraints.# Open-weight identity-preserving image editing — July 2026 research

**Bottom line first:** No open, commercially-clean model cleanly clears your full bar (stylized character identity in new scenes + 5–15s on 4090-class + paid-API-legal). Photoreal is mostly solved; **stylized identity still systematically collapses into model priors**. Your realistic shortlist is ranked at the end.

---

## 1. Z-Image-Edit & Z-Image-Omni-Base (Tongyi-MAI)

**Status as of July 2026: NOT released (weights).**

| Variant | Weights | License (when/if released) | Size |
|---|---|---|---|
| Z-Image-Turbo | ✅ Released Nov 2025 | Apache-2.0 | 6B |
| Z-Image (base gen) | ✅ Released ~Jan 2026 | Apache-2.0 | 6B |
| **Z-Image-Omni-Base** | ❌ *To be released* | Expected Apache-2.0 | 6B |
| **Z-Image-Edit** | ❌ *To be released* | Expected Apache-2.0 | 6B, ~50 steps |

**Sources & dates**
- Official HF model zoo still lists Omni-Base and Edit as **“To be released”** (page crawled **2026-07-20**).
- GitHub issue #169 (**2026-06-26**): user notes Edit was planned for **Q1 2026**, still missing; no team reply with a date.
- Marketing blog language (“we are releasing … Edit”) is aspirational / stale relative to the HF table.
- X (Apr–Jun 2026): community still asking when Omni/Edit ship; ComfyUI nodes appeared before weights.

**Quality/speed/character reports:** None for real open weights. Paper demos look strong on instruction following and consistency, but that is not a community verdict you can ship on. **Do not plan a product on Z-Image-Edit until the HF checkpoint exists.**

---

## 2. Qwen-Image-Edit-2511 (and newer)

### What shipped
- **Qwen-Image-Edit-2511** — open weights on HF, **Apache-2.0**, **~20B**, multi-image edit pipeline (`QwenImageEditPlusPipeline`). Official claims: less drift, better character consistency, multi-person fusion, baked-in popular community LoRAs, industrial/geometry improvements.[[1]](https://github.com/FireRedTeam/FireRed-Image-Edit)
- **Default sample path still uses 40 steps** in the official snippet — same class of latency pain you hit on 2509.
- **Lightning:** `lightx2v/Qwen-Image-Edit-2511-Lightning` — **4-step and 8-step**, Apache-2.0.[[2]](https://www.thundercompute.com/blog/best-open-source-image-generation-models)
- **GGUF:** `unsloth/Qwen-Image-Edit-2511-GGUF` available.[[3]](https://arxiv.org/abs/2602.13344)
- **2601 / “3.0” as a base edit model:** **does not exist** as of July 2026. Reddit still asking “what about 2601?”; “2601” you see on Civitai is mostly **LoRA versioning** (e.g. Anything2Real-2601 on 2511), not a new Qwen base.

### Concrete improvements vs 2509
Official (credible but marketing-weighted):
1. **Character consistency** (primary selling point)
2. **Image drift mitigation**
3. **Multi-person group fusion**
4. **Integrated popular LoRAs** (lighting, multi-angle, etc.) into the base
5. Industrial design + geometric reasoning

### Community verdict on *stylized* character edits
Consensus is **asymmetric**:

| Domain | Verdict |
|---|---|
| Photoreal identity / face | Solid improvement over 2509; often “good enough” for product headshots / multi-ref fusion |
| Multi-person photoreal | Clear upgrade |
| **Stylized / anime / bright-scene identity** | **Still unreliable** — same class of failure you saw: model anime/chibi prior wins, style collapses, identity drifts under large scene change |
| Speed (full precision / 40-step) | Still too slow; Reddit reports like “35s per iteration” without aggressive acceleration |

Community workarounds (not fixes): ICEdit LoRA, multi-angle LoRAs, Anything2Real / style LoRAs — they patch specific paths, they do not fix general stylized identity.

**Licensing for paid API:** Apache-2.0 on weights → **commercially clean**. This is one of the few big edit models that is actually shippable without BFL commercial paperwork.

---

## 3. FLUX.2 family

### Exact licenses (this is the trap)

| Model | Params | License | Paid commercial API OK? |
|---|---|---|---|
| **FLUX.2 [klein] 4B** (distilled) | 4B | **Apache-2.0** | **Yes** |
| **FLUX.2 [klein] 4B Base** | 4B | **Apache-2.0** | **Yes** |
| FLUX.2 [klein] 9B / 9B KV / 9B Base | 9B | FLUX Non-Commercial | No (need BFL commercial license) |
| **FLUX.2 [dev]** | **32B** | FLUX Non-Commercial | **No** without paid BFL commercial license |

Sources: official `flux2` GitHub model table + HF cards (crawled **2026-07-20**).[[4]](https://github.com/bytedance/USO)

**Yes: klein 4B is Apache-2.0.**  
**Yes: klein does image editing with multi-reference** — official matrix marks T2I + single-ref + multi-ref for all klein variants. Distilled ~4 steps, claimed sub-second class on modern GPUs; ~13GB VRAM for 4B.[[5]](https://github.com/black-forest-labs/flux)

**dev** is the quality king for multi-ref identity/style among open weights, but **non-commercial open weights** kill it for your paid API unless you buy BFL’s commercial license. Outputs under NCL are a mess for SaaS; do not invent a “outputs are free” reading — BFL sells commercial rights separately.

### Character-consistency reports (community)
- Multi-ref + character LoRA: photoreal faces can be very sticky on klein 9B / dev.
- **Anime/stylized edit: known struggle** — Reddit reports noise/failure on anime inputs with Klein 9B edit; consistency complaints on large scene changes.[[1]](https://github.com/FireRedTeam/FireRed-Image-Edit)
- Community often pairs Klein with LoRAs / multi-pass (edit → refine → face detailer), not zero-shot stylized placement.

**Speed:** klein distilled is the only open FLUX.2 path that is *clearly* inside 5–15s (often much faster). dev needs quantization + tricks on 4090; quality high, but license blocks free commercial deploy.

---

## 4. Other open edit / subject-driven models (2025–2026)

| Model | License | Notes for your use case | Commercial caveat |
|---|---|---|---|
| **HiDream-E1.1** | **MIT** (DiT); VAE from FLUX.1-schnell (Apache); Llama text encoder has Llama license | Instruction edit, dynamic ~1MP, 28 steps. Not famous for stylized identity. | MIT DiT OK; check Llama encoder terms for product packaging |
| **HiDream-E2** | — | **No clear open-weight E2 product** found as of July 2026 | — |
| **Step1X-Edit** / **v1p2 (ReasonEdit)** | **Apache-2.0** | Strong general instruction edit; v1p2 Nov 2025 adds reasoning. HF discussion questioned Flux-init inheritance. | Apache on card; if any Flux-dev DNA, treat carefully |
| **OmniGen2** | **Apache-2.0** | Unified gen+edit; subject-driven benchmark claims; community: consistency needs tuning, not magic | Clean Apache |
| **LongCat-Image-Edit** (Meituan) | **Apache-2.0** | ~6B, Dec 2025, edit SOTA claims among open; Reddit joke “Z-Image Edit already here” | Clean Apache; worth benching |
| **FireRed-Image-Edit-1.0/1.1** | **Apache-2.0** | **New 2026** (weights ~Feb 2026); identity consistency loss in training; competitive on edit benches | Clean Apache; less Comfy ecosystem maturity than Qwen/FLUX |
| **USO** (ByteDance) | Code Apache; **built on FLUX.1-dev** | Style+subject unified — exactly your task class | **Inherits FLUX.1-dev NCL** for practical commercial use |
| **UNO** | Code Apache; **models CC-BY-NC + Flux-dev base** | Multi-subject | **Not commercial-clean** |
| **DreamO** | Similar Flux-dev stack | Identity/style customization | **Flux-dev license gravity** |
| **InfiniteYou** | Code Apache; model **CC-BY-NC** + Flux-dev | Face/ID | **Non-commercial model license** |
| **InstantCharacter** | Tencent; community ports | DiT character personalization | Check base model license carefully |
| **Kolors / Kolors 2.x** | Academic open; **commercial needs Kwai registration** | Gen more than edit identity | Not free commercial |
| **Hunyuan image** | Tencent community-style terms | Big models, commercial restrictions at scale | Not as clean as Apache |

**USO/UNO/DreamO/InstantCharacter:** useful research, **poisoned for a paid API** if they rest on FLUX.1-dev (NCL) or explicit NC model licenses. Do not ship them without a lawyer + BFL commercial deal.

---

## 5. IP-Adapter / InstantID-class for modern DiTs

| Backbone | Identity adapter status (July 2026) |
|---|---|
| **SDXL** | Mature: IP-Adapter, InstantID, PuLID, etc. |
| **FLUX.1** | PuLID-Flux, InstantID ports, InfiniteYou, USO (subject+style) — mature-ish |
| **FLUX.2 (klein/dev)** | **Community PuLID-Flux2** (ComfyUI, 2026) — first working ports; early reports used Flux.1 PuLID weights on mismatched architecture → identity works but quality soft; native Klein weights in progress. **Not production-grade yet.** |
| **Qwen-Image / Edit** | **No official InstantID-class adapter.** Identity is mostly **multi-image conditioning built into the edit model** + community LoRAs (face/pose/angle). Not a clean “drop face embed and go” stack. |
| **Z-Image** | Turbo only for gen; no edit weights → no mature identity adapter ecosystem for edit. |

**Practical takeaway:** For 2025–2026 DiTs, the industry moved from “external IP-Adapter” toward **native multi-reference editing** (Qwen-Edit multi-image, FLUX.2 multi-ref). External adapters lag and are face-centric (photoreal InsightFace pipeline) — **they do not solve stylized character identity**.

---

## 6. Speed tech: Nunchaku / SVDQuant / Lightning

### Qwen-Image-Edit
- **Nunchaku SVDQuant 4-bit** for original Qwen-Edit and **2509** is official-ish and mature: community claims ~**3× less VRAM, ~2–2.5× faster**, Lightning 4/8-step fused variants.[[1]](https://github.com/FireRedTeam/FireRed-Image-Edit)
- **2511 Nunchaku:** official nunchaku-ai issue tracker had requests; **community quant** (`QuantFunc/Nunchaku-Qwen-Image-EDIT-2511`) exists. Not as battle-hardened as 2509 path.
- Forge-Neo report (**May 2026**): 2511 **~34s → ~19s** with Nunchaku (still often outside tight 5–15s for complex 1MP edits depending on steps).[[3]](https://arxiv.org/abs/2602.13344)
- RTX 3060 12GB + Nunchaku 2511 Lightning 4-step: ~**26s @ ~1.3MP** — scales better on 4090.

### Realistic fastest 4090 configs for Qwen-Edit-2511 (~1MP)

| Config | Expected order of magnitude | Quality note |
|---|---|---|
| BF16, 40 steps | 30–90s+ (often unusable for API) | Best fidelity |
| Lightning **8-step** + good kernels | ~10–25s | Good quality compromise |
| Lightning **4-step** + Nunchaku INT4 r32 | **~5–15s** (best case ~5–12s) | Quality dip; identity/style more fragile |
| Lightning 4-step + Nunchaku r128 | Mid teens–20s | Better quality than r32 |

**Honest answer:** Hitting **reliable 5–15s** on 2511 on a 4090 means **Lightning + 4-bit**, and that **trades away** some of the identity consistency you already find borderline on stylized inputs. Full 40-step 2511 is not a 5–15s product config.

### FLUX.2
- **klein 4B distilled:** already sub-second–few-second class; Nunchaku less critical.
- **dev:** needs FP8/4-bit + optional remote TE to fit 4090; speed secondary to **license**.

---

## 7. Bottom line — top 3 candidates for *your* constraints

**Requirements recap:** stylized OR photoreal identity in new scenes · ~5–15s · open weights · commercial paid API · 24–48GB.

### Ranked top 3 (realistic)

| Rank | Candidate | Why | Gaps |
|---|---|---|---|
| **1** | **Qwen-Image-Edit-2511 + Lightning (4/8) + Nunchaku INT4** | Only large edit model that is **Apache**, multi-image, active ecosystem, commercially shippable, 4090-reachable with quantization. Best *available* identity story among open edit models for photoreal; 2511 is a real step up from 2509. | **Stylized still fails** in the same mode you already measured; speed/quality trade-off at 4-step; 20B is heavy. |
| **2** | **FLUX.2 [klein] 4B (Apache) multi-ref edit**, optionally + community PuLID-Flux2 when mature | **True Apache**, multi-ref native, **speed solved**, fits mid-range VRAM, commercial-clean. | Weaker absolute identity/edit quality than Qwen-2511/dev; **anime/stylized edit failures reported**; 4B is the only clean commercial klein. |
| **3** | **LongCat-Image-Edit** or **FireRed-Image-Edit** (Apache, 2025–26) as dark horses | Apache, instruction edit, smaller/newer stacks; FireRed trained with explicit identity consistency loss. | Ecosystem/speed tooling thinner; stylized character not community-proven at product level; less LoRA surface than Qwen. |

### What does *not* make the list (and why)

| Model | Disqualified because |
|---|---|
| Z-Image-Edit / Omni-Base | **Weights not out** (July 2026) |
| FLUX.2 [dev] / klein 9B | **Non-commercial open weights** |
| USO / UNO / DreamO / InfiniteYou | **Flux-dev / NC license stack** |
| HiDream-E1.1 | MIT-ish, but not competitive for stylized identity + less of a character stack |
| “Just use PuLID” | No mature DiT-wide solution; face-biased; doesn’t fix style priors |

### Plain answer to the hard question

**No open model meets the stylized-character bar as of July 2026.**

More precisely:

- **Photoreal identity in new scenes:** several open options (Qwen-Edit-2511, FLUX.2 multi-ref, FireRed/LongCat) are *usable*, with Qwen-2511 the best commercial-license default.
- **Stylized character identity under large scene change:** still an **open research failure mode**. Models regress to anime/chibi/photoreal priors; bright scenes and OOD styles make it worse. Community consensus matches your 2509 findings; 2511 and Klein improve the edges but do not close the gap.
- **Commercial + fast + stylized + consistent:** you will not get all four from one open checkpoint today.

### Practical product recommendation (opinionated)

1. **Ship now:** dual path  
   - Photoreal / mild style: **Qwen-Edit-2511 Lightning+Nunchaku**  
   - Latency-critical / simple edits: **FLUX.2 klein 4B**  
2. **Stylized IP characters:** do **not** promise zero-shot identity. Real production patterns that work:
   - Per-character **LoRA** on klein-base-4B or Qwen-Edit  
   - Or **generate with Z-Image Turbo + style LoRA**, then only use edit models for constrained local edits (pose/props), not full scene rewrite  
3. **Watch list (do not block on):** Z-Image-Edit (if Apache and multi-ref), native PuLID for Klein, FireRed 1.1, any Qwen-Edit-26xx that actually ships  
4. **If stylized identity is non-negotiable for paid API quality:** plan for **per-character fine-tunes** or a closed API fallback — open weights alone are not there yet.

---

### Source map (high-signal)

| Topic | Primary sources |
|---|---|
| Z-Image status | HF Tongyi-MAI/Z-Image-Turbo model zoo table (2026-07-20 crawl); GitHub issue #169 (2026-06-26) |
| Qwen-2511 | HF Qwen/Qwen-Image-Edit-2511; lightx2v Lightning; unsloth GGUF |
| FLUX.2 licenses/capabilities | github.com/black-forest-labs/flux2; HF FLUX.2-klein-4B + FLUX.2-dev |
| ByteDance subject models | USO/UNO HF + GitHub license sections |
| Speed | Nunchaku docs/HF; community 4090/3060 timings; Forge-Neo May 2026 writeup |
| Stylized failures | r/StableDiffusion Klein anime edit threads; your 2509 results align with broader consensus |

If you want a follow-up, I can turn this into a concrete **bench protocol** (fixed stylized character set, scene grid, latency targets on 4090) so you can kill candidates in a week instead of vibes.