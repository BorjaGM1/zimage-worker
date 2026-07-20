#!/usr/bin/env python3
"""Ladder comparison grid: rows = cells, columns = source | Q4+Lightning (phase B) | Q4 noL | Q6 noL | Q6+L.
Usage: python3 build_grid_ladder.py <phase_c_dir> <phase_b_dir> <phase_a_dir> <out_html>
"""
import base64
import io
import json
import os
import sys

from PIL import Image

RESC, RESB, RESA, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cells = {}
if os.path.exists(f"{RESC}/manifest.jsonl"):
    for line in open(f"{RESC}/manifest.jsonl"):
        c = json.loads(line)
        cells[c["file"]] = c


def duri(path, maxpx=400):
    im = Image.open(path).convert("RGB")
    im.thumbnail((maxpx, maxpx))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def card(path, label, cls=""):
    if not os.path.exists(path):
        return f'<figure class="{cls}"><div class="missing">missing</div><figcaption><b>{label}</b></figcaption></figure>'
    c = cells.get(os.path.basename(path), {})
    secs = f'<span class="t">{c["secs"]}s</span>' if c.get("secs") else ""
    return (f'<figure class="{cls}"><img src="{duri(path)}" loading="lazy">'
            f'<figcaption><b>{label}</b> {secs}</figcaption></figure>')


STYLE = '''<title>Batman × Qwen-Edit — quality ladder</title>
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
h1{font-size:1.35rem;letter-spacing:-.01em;margin:.2rem 0 .3rem}
h2{font-size:1.02rem;margin:2rem 0 .2rem;padding-bottom:.35rem;border-bottom:1px solid var(--line)}
.row{display:flex;gap:.7rem;flex-wrap:nowrap;overflow-x:auto;padding:.5rem 0}
figure{margin:0;flex:0 0 auto;max-width:210px}
figure img{width:100%;border-radius:6px;display:block;border:1px solid var(--line)}
figure.src img{border:2px solid var(--accent)}
figure.base img{opacity:.92}
.missing{width:200px;height:200px;border:1px dashed var(--line);border-radius:6px;display:flex;
  align-items:center;justify-content:center;color:var(--muted);font-size:.8rem}
figcaption{font-size:.74rem;padding:.3rem .1rem;color:var(--ink)}
.t{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.68rem;color:var(--muted)}
.meta{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.76rem;color:var(--muted);
  background:var(--card);border:1px solid var(--line);padding:.65rem .85rem;border-radius:6px;line-height:1.7}
p.exp{font-size:.86rem;color:var(--muted);max-width:68ch;margin:.3rem 0 .2rem}
</style>'''

H = [STYLE, '<h1>Batman × Qwen-Edit — no-Lightning quality ladder</h1>',
     '<div class="meta">2026-07-20 · 4090 scratch · columns: phase-B baseline (Q4+Lightning-8step/cfg1) '
     'vs Q4 no-Lightning (40st/cfg4) vs Q6 no-Lightning vs Q6+Lightning · identical prompts + seed 42</div>',
     '<p class="exp">Question: is Lightning distillation (or Q4 quant) what collapses stylized identity '
     'toward the chibi prior? Gold border = source frame.</p>']

SCENES = ["night market", "rainy street", "beach sunset", "snowy pass", "campfire"]
for i, sc in enumerate(SCENES):
    H.append(f'<h2>ghibli → {sc}</h2><div class="row">')
    H.append(card(f"{RESA}/base_ghibli.png", "source", "src"))
    H.append(card(f"{RESB}/qid_ghibli_{i}.png", "Q4 + Lightning", "base"))
    H.append(card(f"{RESC}/l1q4_ghibli_{i}.png", "Q4, no Lightning"))
    H.append(card(f"{RESC}/l2q6_ghibli_{i}.png", "Q6, no Lightning"))
    H.append(card(f"{RESC}/l3q6L_ghibli_{i}.png", "Q6 + Lightning"))
    H.append('</div>')

H.append('<h2>exemplar — redraw real boy in ghibli style (image 2)</h2><div class="row">')
H.append(card(f"{RESA}/base_real.png", "image 1 (content)", "src"))
H.append(card(f"{RESA}/base_ghibli.png", "image 2 (style)", "src"))
H.append(card(f"{RESB}/qex_real_to_ghibli.png", "Q4 + Lightning", "base"))
H.append(card(f"{RESC}/l1q4_exemplar.png", "Q4, no Lightning"))
H.append(card(f"{RESC}/l2q6_exemplar.png", "Q6, no Lightning"))
H.append(card(f"{RESC}/l3q6L_exemplar.png", "Q6 + Lightning"))
H.append('</div>')

open(OUT, "w").write("\n".join(H))
print(f"wrote {OUT} ({len(open(OUT).read()) // 1024}KB)")
