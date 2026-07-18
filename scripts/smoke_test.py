#!/usr/bin/env python3
"""Smoke-test a deployed Z-Image Turbo RunPod serverless endpoint.

    RUNPOD_API_KEY=... ENDPOINT_ID=<id> python3 scripts/smoke_test.py \
        --prompt "a red panda astronaut, studio photo" --steps 8 --seed 42 --out out.png

Uses /runsync (blocks until the job finishes). Saves the first returned image and prints meta.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.request

API = "https://api.runpod.ai/v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default=None)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--num", type=int, default=1)
    ap.add_argument("--out", default="out.png")
    args = ap.parse_args()

    key = os.environ.get("RUNPOD_API_KEY")
    endpoint = os.environ.get("ENDPOINT_ID")
    if not key or not endpoint:
        sys.exit("set RUNPOD_API_KEY and ENDPOINT_ID env vars")

    payload = {"input": {
        "prompt": args.prompt,
        "negative_prompt": args.negative,
        "width": args.width, "height": args.height,
        "steps": args.steps, "guidance_scale": args.guidance,
        "seed": args.seed, "num_images": args.num,
    }}
    req = urllib.request.Request(
        f"{API}/{endpoint}/runsync",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.loads(r.read())
    dt = time.time() - t0

    status = body.get("status")
    out = body.get("output") or {}
    if status != "COMPLETED" or "error" in out:
        print(json.dumps(body, indent=2)[:2000])
        sys.exit(f"job status={status} error={out.get('error')}")

    imgs = out.get("images") or []
    print(f"status={status}  wall={dt:.1f}s  meta={json.dumps(out.get('meta', {}))}")
    if imgs:
        with open(args.out, "wb") as f:
            f.write(base64.b64decode(imgs[0]))
        print(f"saved {args.out} ({len(imgs)} image(s) returned)")


if __name__ == "__main__":
    main()
