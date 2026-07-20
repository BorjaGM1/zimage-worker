#!/usr/bin/env python3
"""Build a self-contained HTML grid from phase A results (manifest.json + PNGs).
Usage: python3 build_grid.py <results_dir> <out_html>
Images are downscaled to max 448px and embedded as JPEG data URIs to keep the page sane.
"""
import base64
import io
import json
import sys

from PIL import Image

RES, OUT = sys.argv[1], sys.argv[2]
m = json.load(open(f"{RES}/manifest.json"))
cells = {c["file"]: c for c in m["cells"]}


def duri(fname, maxpx=448):
    im = Image.open(f"{RES}/{fname}").convert("RGB")
    im.thumbnail((maxpx, maxpx))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def card(fname, label, sub=""):
    c = cells.get(fname, {})
    secs = f'{c.get("secs", "?")}s'
    return (f'<figure><img src="{duri(fname)}" loading="lazy">'
            f'<figcaption><b>{label}</b> <span class="t">{secs}</span>'
            f'{f"<br><small>{sub}</small>" if sub else ""}</figcaption></figure>')


H = ['''<title>Batman img2img — Phase A results</title>
<style>
:root{color-scheme:light dark;
  --bg:#faf9f6;--ink:#1c1b18;--muted:#6d6a60;--line:#e2dfd6;--card:#ffffff;--accent:#8a6d00;--pass:#2e6e3e}
@media (prefers-color-scheme: dark){:root{
  --bg:#141311;--ink:#e8e5dc;--muted:#96927f;--line:#2c2a24;--card:#1d1c18;--accent:#e0b53f;--pass:#7fc98f}}
:root[data-theme="dark"]{
  --bg:#141311;--ink:#e8e5dc;--muted:#96927f;--line:#2c2a24;--card:#1d1c18;--accent:#e0b53f;--pass:#7fc98f}
:root[data-theme="light"]{
  --bg:#faf9f6;--ink:#1c1b18;--muted:#6d6a60;--line:#e2dfd6;--card:#ffffff;--accent:#8a6d00;--pass:#2e6e3e}
body{font-family:system-ui,sans-serif;margin:0;padding:1.4rem clamp(1rem,4vw,2.5rem) 3rem;
  background:var(--bg);color:var(--ink);line-height:1.45}
h1{font-size:1.35rem;letter-spacing:-.01em;text-wrap:balance;margin:.2rem 0 .3rem}
h2{font-size:1.02rem;margin:2.2rem 0 .2rem;padding-bottom:.35rem;border-bottom:1px solid var(--line)}
h3{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.8rem;font-weight:600;
  text-transform:uppercase;letter-spacing:.08em;color:var(--accent);margin:1rem 0 0}
.row{display:flex;gap:.7rem;flex-wrap:nowrap;overflow-x:auto;padding:.5rem 0}
figure{margin:0;flex:0 0 auto;max-width:228px}
figure img{width:100%;border-radius:6px;display:block;border:1px solid var(--line)}
figcaption{font-size:.76rem;padding:.3rem .1rem;color:var(--ink)}
figcaption small{color:var(--muted)}
.t{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.7rem;color:var(--muted);
  font-variant-numeric:tabular-nums}
.meta{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.76rem;color:var(--muted);
  background:var(--card);border:1px solid var(--line);padding:.65rem .85rem;border-radius:6px;
  line-height:1.7}
.meta b{color:var(--pass);font-weight:600}
p.exp{font-size:.86rem;color:var(--muted);max-width:68ch;margin:.3rem 0 .2rem}
</style>''']

H.append('<h1>Batman img2img — Phase A validation</h1>')
H.append(f'<div class="meta">2026-07-20 · 4090 scratch pod · diffusers 0.39.0 stable · '
         f'full prod recipe (TE-fp8 + DiT-fp8 + RoPE patch + block compile + LoRA hotswap)<br>'
         f'recompiles: <b>{len(m["recompiled"])} — img2img is recompile-free</b> · '
         f'peak VRAM <b>{m["vram_gb"]} GB</b> (same as t2i-only stack) · ~2.6 s/img</div>')

H.append('<h2>Base frames (t2i)</h2><div class="row">')
H.append(card("base_ghibli.png", "ghibli char frame", "seed 42, the img2img source"))
H.append(card("base_real.png", "realistic char frame", "same char block, zero-LoRA"))
H.append('</div>')

H.append('<h2>Restyle grid — ghibli frame → catalog styles × strength</h2>'
         '<p class="exp">Left = subtle (composition + identity kept, timid style) → right = strong '
         '(full style conversion, identity drifts). Judge: where is the sweet spot per style?</p>')
for st in ["3d", "pixel", "oil", "anime"]:
    H.append(f'<h3>{st}</h3><div class="row">')
    for s in [30, 50, 70, 90]:
        H.append(card(f"restyle_{st}_s{s}.png", f"strength {s/100}"))
    H.append('</div>')

H.append('<h2>Variations — ghibli→ghibli, strength 0.4, new seeds</h2><div class="row">')
H.append(card("base_ghibli.png", "original"))
for seed in [7, 99]:
    H.append(card(f"variation_seed{seed}.png", f"seed {seed}"))
H.append('</div>')

H.append('<h2>Photo restyle — realistic → cinematic</h2><div class="row">')
H.append(card("base_real.png", "original"))
for s in [50, 80]:
    H.append(card(f"photo_cine_s{s}.png", f"strength {s/100}"))
H.append('</div>')

H.append('<h2>Steps test — 3d @ strength 0.35</h2><div class="row">')
H.append(card("steps_3d_s35_n8.png", "steps=8 (effective ~3)"))
H.append(card("steps_3d_s35_n16.png", "steps=16 (effective ~6)"))
H.append('</div>')

H.append('<h2>Prompt-only consistency — same char block, 8 scenes</h2>'
         '<p class="exp">No refs at all — just a detailed character description. How "same" does the '
         'character stay? Top row ghibli (stylized), bottom photorealistic.</p>')
scenes = ["meadow", "night market", "rainy street", "beach", "snowy pass", "library", "spaceship", "campfire"]
for kind in ["ghibli", "real"]:
    H.append(f'<h3>{kind}</h3><div class="row">')
    for i, sc in enumerate(scenes):
        H.append(card(f"consist_{kind}_{i}.png", sc))
    H.append('</div>')

open(OUT, "w").write("\n".join(H))
print(f"wrote {OUT} ({len(open(OUT).read()) // 1024}KB)")
