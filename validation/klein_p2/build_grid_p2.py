#!/usr/bin/env python3
import base64, io, json, os
from PIL import Image

RES, RESA = "p2_out", "phase_a_out"
cells = {}
for line in open(f"{RES}/manifest.jsonl"):
    c = json.loads(line)
    cells[c["file"]] = c

STYLE = '''<title>klein 4B — phase 2: poses, styles, edits, multi-ref</title>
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

def duri(path, maxpx=380):
    im = Image.open(path).convert("RGB"); im.thumbnail((maxpx, maxpx))
    b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

def card(path, label, cls=""):
    if not os.path.exists(path):
        return f'<figure class="{cls}"><div class="missing">missing</div><figcaption><b>{label}</b></figcaption></figure>'
    c = cells.get(os.path.basename(path), {})
    secs = f'<span class="t">{c["secs"]}s</span>' if c.get("secs") else ""
    return f'<figure class="{cls}"><img src="{duri(path)}" loading="lazy"><figcaption><b>{label}</b> {secs}</figcaption></figure>'

H = [STYLE, '<h1>FLUX.2 klein 4B — phase 2 grid</h1>',
     '<div class="meta">2026-07-20 · A5000 ($0.27/hr!) · 21 cells · median <b>5.8s/edit</b> · '
     'poses / catalog restyles / other-style sources / local edits / multi-ref / chain</div>']

SECTIONS = [
  ("A — Pose changes (full re-synthesis)", [("base_ghibli", "source", RESA),
    ("p2_pose_sit","sitting reading",RES),("p2_pose_run","running side",RES),("p2_pose_back","from behind",RES),
    ("p2_pose_closeup","laughing close-up",RES),("p2_pose_jump","jumping",RES),("p2_pose_bike","bicycle",RES)]),
  ("B — Catalog restyle in place", [("base_ghibli", "source", RESA),
    ("p2_style_3d","→ 3D render",RES),("p2_style_pixel","→ pixel art",RES),
    ("p2_style_oil","→ oil painting",RES),("p2_style_photo","→ photoreal",RES)]),
  ("C — Identity from other source styles", [("src_3d_placeholder","3D source: see phase A restyle_3d_s50",None),
    ("p2_src3d_market","3D char → market",RES),("p2_src3d_campfire","3D char → campfire",RES),
    ("p2_srcpixel_beach","pixel char → beach",RES),("p2_srcreal_run","photoreal → running",RES)]),
  ("D — Local edits", [("base_ghibli", "source", RESA),
    ("p2_edit_nobag","remove satchel",RES),("p2_edit_umbrella","add umbrella + rain",RES),("p2_edit_smile","make him smile",RES)]),
  ("E — Multi-reference", [("base_ghibli", "ref 1", RESA),
    ("p2_mref_scene","+ beach photo → composed",RES),("p2_mref_style","+ pixel exemplar → restyled",RES)]),
  ("F — Chain (2 hops)", [("p2_chain_0","hop 1: market",RES),("p2_chain_1","hop 2: rainy street",RES)]),
]
for title, items in SECTIONS:
    H.append(f'<h2>{title}</h2><div class="row">')
    for name, label, d in items:
        if d is None:
            H.append(card(os.path.join(RESA, "restyle_3d_s50.png"), label, "src"))
        else:
            cls = "src" if d == RESA else ""
            H.append(card(os.path.join(d, f"{name}.png"), label, cls))
    H.append('</div>')

open("klein_p2_grid.html", "w").write("\n".join(H))
print("wrote klein_p2_grid.html")
