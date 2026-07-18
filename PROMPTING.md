# Z-Image Turbo — prompting notes ("gimmicks")

Prompt-craft learned while evaluating Z-Image Turbo (2026-07-18). These are model behaviours we
verified on-pod, useful for whatever product surface builds prompts (dashboard/API prompt templates,
house-style presets). Fixed generation settings: **8 steps, `guidance_scale=0.0`, dims ÷16** (Turbo).

## Depth of field — the background-blur control

Z-Image faithfully renders **photographic depth-of-field cues**, so background blur is a *prompt*
choice, not a model limitation (verified: same subject, bf16, only the cue changed).

- **Shallow / blurred background (bokeh)** — good for portraits, product hero shots:
  `85mm`, `f/1.8` (or any wide aperture), `shallow depth of field`, `bokeh background`, `candid photo`.
  → subject sharp, background softly blurred.
- **Deep / sharp background** — good for scenes, thumbnails, "subject + detailed environment":
  `deep depth of field`, `everything in sharp focus`, `sharp throughout`, `f/11`–`f/16`.
  → subject **and** background both sharp and detailed, even with faces/crowds present.

If a surface wants sharp backgrounds by default (e.g. YouTube thumbnails with a person + a busy
scene), inject the deep-DoF cues into the prompt template. For portrait presets, leave the natural
bokeh (or add `85mm`).

## Text in image

- Z-Image renders legible text well (a genuine strength). **Put the exact words in single quotes:**
  `a neon shop sign that reads 'ELEVATE'` → renders "ELEVATE" cleanly.
- Text survives fp8 quantization (tested) — the text encoder can be fp8 without breaking spelling.

## Negative prompts — a no-op here

- Turbo is distilled **without** classifier-free guidance, and `negative_prompt` only applies when
  `guidance_scale > 1`. At the required `guidance_scale=0.0`, **the negative prompt is ignored.**
  Don't rely on it — steer with the positive prompt instead.

## Photographic cues that work

- **Lens / aperture:** `85mm`, `35mm`, `f/1.8`, `f/11` — control framing + DoF (see above).
- **Lighting:** `golden hour`, `studio light`, `soft light`, `cinematic`, `high contrast`.
- **Detail push:** `highly detailed`, `intricate detail`, `sharp focus` — the dense-scene prompts
  (cyberpunk street, cluttered bookshop) came back richly detailed.
- **Framing:** `extreme close-up`, `environmental portrait`, `candid`.

## Hard cases (verified they hold)

Hands/fingers (anatomically correct), close-up faces & skin (pores/wrinkles/catchlights),
multi-face crowds (coherent, no melting), and dense backgrounds all render well at 8 steps — and
survive fp8. Reproduce with `scripts/quant_compare.py PROMPTSET=hard`.

## Seeds

`generator=torch.Generator("cuda").manual_seed(n)` is deterministic — fix a seed to iterate on a
prompt, vary it for variety. (Quantization changes the exact pixels slightly at the same seed but
not the quality.)
