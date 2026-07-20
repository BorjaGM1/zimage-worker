#!/usr/bin/env python3
"""Bake-off grid: rows = scene×variant, columns = source + the 4 model configs.
Usage: python3 build_grid_bake.py <bake_dir> <phase_a_dir> <out_html>
"""
import base64
import io
import json
import os
import sys
from collections import defaultdict

from PIL import Image

RES, RESA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
cells = {}
if os.path.exists(f"{RES}/manifest.jsonl"):
    for line in open(f"{RES}/manifest.jsonl"):
        c = json.loads(line)
        cells[c["file"]] = c

MODELS = [("klein", "FLUX.2 klein 4B"), ("qwen2509", "Qwen-2509 Q4+L8 (phase B baseline)")]
QWEN_B = "phase_b_out"
QMAP = {**{f"qwen2509_bare_{i}.png": f"qid_ghibli_{i}.png" for i in range(5)},
        **{f"qwen2509_real_{i}.png": f"qid_real_{i}.png" for i in range(2)},
        "qwen2509_exemplar.png": "qex_real_to_ghibli.png"}


def duri(path, maxpx=380):
    im = Image.open(path).convert("RGB")
    im.thumbnail((maxpx, maxpx))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def card(path, label, cls=""):
    base = os.path.basename(path)
    if base in QMAP:
        path = os.path.join(QWEN_B, QMAP[base])
    if not os.path.exists(path):
        return (f'<figure class="{cls}"><div class="missing">failed / missing</div>'
                f'<figcaption><b>{label}</b></figcaption></figure>')
    c = cells.get(os.path.basename(path), {})
    secs = f'<span class="t">{c["secs"]}s</span>' if c.get("secs") else ""
    return (f'<figure class="{cls}"><img src="{duri(path)}" loading="lazy">'
            f'<figcaption><b>{label}</b> {secs}</figcaption></figure>')


STYLE = '''<title>Edit-model bake-off — 4 open models</title>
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
h3{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.78rem;font-weight:600;
  text-transform:uppercase;letter-spacing:.08em;color:var(--accent);margin:.9rem 0 0}
.row{display:flex;gap:.7rem;flex-wrap:nowrap;overflow-x:auto;padding:.5rem 0}
figure{margin:0;flex:0 0 auto;max-width:200px}
figure img{width:100%;border-radius:6px;display:block;border:1px solid var(--line)}
figure.src img{border:2px solid var(--accent)}
.missing{width:190px;height:190px;border:1px dashed var(--line);border-radius:6px;display:flex;
  align-items:center;justify-content:center;color:var(--muted);font-size:.78rem}
figcaption{font-size:.74rem;padding:.3rem .1rem;color:var(--ink)}
.t{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.68rem;color:var(--muted)}
.meta{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.76rem;color:var(--muted);
  background:var(--card);border:1px solid var(--line);padding:.65rem .85rem;border-radius:6px;line-height:1.7}
table{border-collapse:collapse;font-size:.82rem;margin:.6rem 0}
td,th{border:1px solid var(--line);padding:.35rem .6rem;text-align:left}
th{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.72rem;text-transform:uppercase;letter-spacing:.06em}
td.n{font-variant-numeric:tabular-nums;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
p.exp{font-size:.86rem;color:var(--muted);max-width:68ch;margin:.3rem 0 .2rem}
</style>'''

H = [STYLE, '<h1>Edit-model bake-off — stylized identity × 4 open models</h1>',
     '<div class="meta">2026-07-20 · 4090 · same seeds/prompts throughout · bare = "keep the same boy + art style" · rich = full character-block prompt · Qwen-2511 + LongCat(+Turbo): DNF on this stack (GGUF wedge / pipeline crashes) — Qwen column shows the 2509 phase-B baseline</div>']

# latency summary
lat = defaultdict(list)
for c in cells.values():
    lat[c["model"]].append(c["secs"])
if lat:
    H.append('<h2>Measured latency (per edit, this rig)</h2><table><tr><th>model</th>'
             '<th>median s</th><th>min–max</th><th>n</th></tr>')
    for key, label in MODELS:
        if key in lat:
            v = sorted(lat[key])
            H.append(f'<tr><td>{label}</td><td class="n">{v[len(v)//2]}</td>'
                     f'<td class="n">{v[0]}–{v[-1]}</td><td class="n">{len(v)}</td></tr>')
    H.append('</table><p class="exp">Qwen runs cpu-offload (real deploy is faster); klein/LongCat resident.</p>')

SCENES = ["night market", "rainy street", "beach sunset", "snowy pass", "campfire"]
for variant, vlabel in [("bare", "bare prompt"), ("rich", "enriched char-block prompt")]:
    H.append(f'<h2>Stylized — {vlabel}</h2>')
    for i, sc in enumerate(SCENES):
        H.append(f'<h3>{sc}</h3><div class="row">')
        H.append(card(f"{RESA}/base_ghibli.png", "source", "src"))
        for key, label in MODELS:
            H.append(card(f"{RES}/{key}_{variant}_{i}.png", label))
        H.append('</div>')

H.append('<h2>Photoreal identity</h2>')
for i, sc in enumerate(SCENES[:2]):
    H.append(f'<h3>{sc}</h3><div class="row">')
    H.append(card(f"{RESA}/base_real.png", "source", "src"))
    for key, label in MODELS:
        H.append(card(f"{RES}/{key}_real_{i}.png", label))
    H.append('</div>')

H.append('<h2>Exemplar — redraw real boy in ghibli style</h2><div class="row">')
H.append(card(f"{RESA}/base_real.png", "content", "src"))
H.append(card(f"{RESA}/base_ghibli.png", "style ref", "src"))
for key, label in MODELS:
    H.append(card(f"{RES}/{key}_exemplar.png", label))
H.append('</div>')

open(OUT, "w").write("\n".join(H))
print(f"wrote {OUT} ({len(open(OUT).read()) // 1024}KB)")
