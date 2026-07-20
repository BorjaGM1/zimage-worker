#!/usr/bin/env python3
"""Build the phase B (Qwen-Image-Edit) results grid. Pulls a few phase A images for side-by-sides.
Usage: python3 build_grid_b.py <phase_b_dir> <phase_a_dir> <out_html>
"""
import base64
import io
import json
import sys

from PIL import Image

RESB, RESA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
m = json.load(open(f"{RESB}/manifest.json"))
cells = {c["file"]: c for c in m["cells"]}


def duri(path, maxpx=448):
    im = Image.open(path).convert("RGB")
    im.thumbnail((maxpx, maxpx))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def card(fname, label, sub="", src_dir=None):
    d = src_dir or RESB
    c = cells.get(fname, {})
    secs = f'{c.get("secs")}s' if c.get("secs") else ""
    return (f'<figure><img src="{duri(f"{d}/{fname}")}" loading="lazy">'
            f'<figcaption><b>{label}</b> <span class="t">{secs}</span>'
            f'{f"<br><small>{sub}</small>" if sub else ""}</figcaption></figure>')


STYLE = '''<title>Batman × Qwen-Edit — Phase B results</title>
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
figure.src img{border:2px solid var(--accent)}
figcaption{font-size:.76rem;padding:.3rem .1rem;color:var(--ink)}
figcaption small{color:var(--muted)}
.t{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.7rem;color:var(--muted);
  font-variant-numeric:tabular-nums}
.meta{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.76rem;color:var(--muted);
  background:var(--card);border:1px solid var(--line);padding:.65rem .85rem;border-radius:6px;line-height:1.7}
.meta b{color:var(--pass);font-weight:600}
p.exp{font-size:.86rem;color:var(--muted);max-width:68ch;margin:.3rem 0 .2rem}
</style>'''

H = [STYLE]
H.append('<h1>Batman × Qwen-Image-Edit — Phase B validation</h1>')
H.append(f'<div class="meta">2026-07-20 · same 4090 scratch pod · Qwen-Image-Edit-2509 <b>Q4_K_M GGUF</b> + '
         f'Lightning 8-step LoRA (cfg {m["cfg"]}) · cpu-offload (speed NOT representative — quality test only) · '
         f'peak VRAM <b>{m["vram_gb"]} GB</b></div>')

SCENES = ["night market", "rainy street", "beach sunset", "snowy pass", "campfire"]

H.append('<h2>Identity — our ghibli char → 5 new scenes</h2>'
         '<p class="exp">The make-or-break test: same boy AND our Ghibli-LoRA look, in scenes the '
         'source image never contained. Gold-bordered = the source frame (Z-Image + our LoRA).</p><div class="row">')
H.append(card("base_ghibli.png", "source", "Z-Image ghibli LoRA", src_dir=RESA).replace("<figure>", '<figure class="src">', 1))
for i, sc in enumerate(SCENES):
    H.append(card(f"qid_ghibli_{i}.png", sc))
H.append('</div>')

H.append('<h2>Identity — realistic char → 2 new scenes</h2><div class="row">')
H.append(card("base_real.png", "source", "Z-Image zero-LoRA photoreal", src_dir=RESA).replace("<figure>", '<figure class="src">', 1))
for i, sc in enumerate(SCENES[:2]):
    H.append(card(f"qid_real_{i}.png", sc))
H.append('</div>')
H.append('<p class="exp">Compare with phase A\'s prompt-only row: there the photoreal boy was a different '
         'kid every scene. Here he should be the SAME kid.</p>')

H.append('<h2>Style exemplar — "redraw image 1 in the style of image 2"</h2><div class="row">')
H.append(card("base_real.png", "image 1 (content)", src_dir=RESA))
H.append(card("base_ghibli.png", "image 2 (style ref)", src_dir=RESA))
H.append(card("qex_real_to_ghibli.png", "result"))
H.append('</div>')

H.append('<h2>Catalog restyle shoot-out — ghibli → 3D, two routes</h2>'
         '<p class="exp">Left: Z-Image img2img + our 3D LoRA (phase A, strength 0.5). '
         'Right: Qwen-Edit prompt-restyle. Which keeps the char + which nails the style?</p><div class="row">')
H.append(card("base_ghibli.png", "source", src_dir=RESA))
H.append(card("restyle_3d_s50.png", "img2img + 3D LoRA s0.5", "OUR catalog style", src_dir=RESA))
H.append(card("qrs_ghibli_to_3d.png", "Qwen-Edit prompt restyle", "generic 3D"))
H.append('</div>')

H.append('<h2>Chain vs star — drift over 3 hops</h2>'
         '<p class="exp">Top: each edit from the ORIGINAL (star). Bottom: edit-of-edit (chain). '
         'Chain should degrade.</p>')
H.append('<h3>star (from original)</h3><div class="row">')
for i in range(3):
    H.append(card(f"qid_ghibli_{i}.png", f"{SCENES[i]}"))
H.append('</div><h3>chain (edit of edit)</h3><div class="row">')
for i in range(3):
    H.append(card(f"qchain_{i}.png", f"hop {i+1}: {SCENES[i]}"))
H.append('</div>')

open(OUT, "w").write("\n".join(H))
print(f"wrote {OUT} ({len(open(OUT).read()) // 1024}KB)")
