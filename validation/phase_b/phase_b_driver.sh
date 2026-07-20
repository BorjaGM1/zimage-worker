#!/bin/bash
# Drive phase B one fresh process per edit. Skips items whose PNG already exists.
set -u
cd /root
A=/root/out       # phase A frames
B=/root/outb
mkdir -p "$B"

run() { # name group refs seed prompt
  local name="$1" group="$2" refs="$3" seed="$4" prompt="$5"
  if [ -f "$B/$name.png" ]; then echo "SKIP $name (exists)"; return; fi
  echo "$prompt" | timeout 900 python3 phase_b_item.py "$name" "$group" "$refs" "$seed" 2>&1 \
    | grep -E "ITEM_OK|Error|Traceback|error" | tail -2
}

K="Keep the same boy character and the same art style, but place him"
run qid_ghibli_0 identity_ghibli "$A/base_ghibli.png" 42 "$K walking through a busy night market lit by paper lanterns. Full body."
run qid_ghibli_1 identity_ghibli "$A/base_ghibli.png" 42 "$K standing on a rainy city street at night with neon reflections. Full body."
run qid_ghibli_2 identity_ghibli "$A/base_ghibli.png" 42 "$K standing on a beach at sunset. Full body."
run qid_ghibli_3 identity_ghibli "$A/base_ghibli.png" 42 "$K hiking through a snowy mountain pass. Full body."
run qid_ghibli_4 identity_ghibli "$A/base_ghibli.png" 42 "$K sitting by a campfire in a dark forest. Full body."

KR="Keep the same boy and the photorealistic style, but place him"
run qid_real_0 identity_real "$A/base_real.png" 42 "$KR walking through a busy night market lit by paper lanterns. Full body."
run qid_real_1 identity_real "$A/base_real.png" 42 "$KR standing on a rainy city street at night with neon reflections. Full body."

run qex_real_to_ghibli exemplar "$A/base_real.png,$A/base_ghibli.png" 42 "Redraw the boy from image 1 in the art style of image 2, keeping his pose and the meadow scene."

run qrs_ghibli_to_3d prompt_restyle "$A/base_ghibli.png" 42 "Repaint this image in a polished 3D rendered video-game art style, keeping the same boy, pose and meadow scene."

run qchain_0 chain "$A/base_ghibli.png" 42 "$K walking through a busy night market lit by paper lanterns. Full body."
run qchain_1 chain "$B/qchain_0.png" 42 "$K standing on a rainy city street at night with neon reflections. Full body."
run qchain_2 chain "$B/qchain_1.png" 42 "$K standing on a beach at sunset. Full body."

echo "### DRIVER DONE ### items: $(ls $B/*.png | wc -l)"
