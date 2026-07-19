"""Verify the REAL voicer zimage_client.py against a live server.py (client↔server contract).

Runs the actual client the voicer uses (copied to /root/zimage_client.py) against the pod's own
server.py on localhost:8000 — the exact HTTP contract, token auth, and response decoding that prod
uses. Renders a few styles × sizes and saves them.

  ZIMAGE_TOKEN=<token> python verify_client.py
"""
import asyncio
import os
import sys

os.environ["ZIMAGE_POD_URLS"] = "http://localhost:8000"
sys.path.insert(0, "/root")
import zimage_client as z  # the voicer client, verbatim

TOKEN = os.environ["ZIMAGE_TOKEN"]
client = z.ZimageClient(TOKEN)


async def main():
    ok = True
    for style in ["default", "ghibli", "pixel", "cinematic"]:
        for ar in ["1:1", "16:9"]:
            try:
                imgs = await client.generate(prompt="a corgi wearing sunglasses on a skateboard",
                                             style=style, aspect_ratio=ar, seed=42)
                out = f"/root/cli_{style}_{ar.replace(':', 'x')}.png"
                with open(out, "wb") as f:
                    f.write(imgs[0])
                print(f"  {style:9s} {ar}: {len(imgs[0])} bytes -> {out}", flush=True)
            except Exception as e:
                ok = False
                print(f"  {style:9s} {ar}: FAIL {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
    print(f">> CLIENT↔SERVER: {'PASS ✅' if ok else 'FAIL ❌'}", flush=True)
    print("### DONE ###", flush=True)


asyncio.run(main())
