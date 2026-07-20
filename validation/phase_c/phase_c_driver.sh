#!/bin/bash
# Quality ladder: rung 1 = Q4 no-Lightning | rung 2 = Q6 no-Lightning | rung 3 = Q6 + Lightning.
# Same prompts/seeds as phase B for direct comparison. Skips existing PNGs (resumable).
set -u
cd /root
A=/root/frames
mkdir -p /root/outc

run() { # name group refs seed prompt
  local name="$1" group="$2" refs="$3" seed="$4" prompt="$5"
  if [ -f "/root/outc/$name.png" ]; then echo "SKIP $name"; return; fi
  echo "$prompt" | timeout 1200 python3 phase_c_item.py "$name" "$group" "$refs" "$seed" 2>&1 \
    | grep -E "ITEM_OK|Error|Traceback|error" | tail -2
}

K="Keep the same boy character and the same art style, but place him"
SC0="walking through a busy night market lit by paper lanterns. Full body."
SC1="standing on a rainy city street at night with neon reflections. Full body."
SC2="standing on a beach at sunset. Full body."
SC3="hiking through a snowy mountain pass. Full body."
SC4="sitting by a campfire in a dark forest. Full body."

rung() { # prefix
  local p="$1"
  run "${p}_ghibli_0" "$p" "$A/base_ghibli.png" 42 "$K $SC0"
  run "${p}_ghibli_1" "$p" "$A/base_ghibli.png" 42 "$K $SC1"
  run "${p}_ghibli_2" "$p" "$A/base_ghibli.png" 42 "$K $SC2"
  run "${p}_ghibli_3" "$p" "$A/base_ghibli.png" 42 "$K $SC3"
  run "${p}_ghibli_4" "$p" "$A/base_ghibli.png" 42 "$K $SC4"
  run "${p}_exemplar" "$p" "$A/base_real.png,$A/base_ghibli.png" 42 \
    "Redraw the boy from image 1 in the art style of image 2, keeping his pose and the meadow scene."
}

echo "=== RUNG 1: Q4_K_M, no Lightning, 40 steps cfg4 ==="
export GGUF_FILE=Qwen-Image-Edit-2509-Q4_K_M.gguf LIGHTNING=0 STEPS=40 CFG=4.0
rung l1q4

echo "=== RUNG 2: Q6_K, no Lightning, 40 steps cfg4 ==="
export GGUF_FILE=Qwen-Image-Edit-2509-Q6_K.gguf LIGHTNING=0 STEPS=40 CFG=4.0
rung l2q6

echo "=== RUNG 3: Q6_K + Lightning 8-step cfg1 ==="
export GGUF_FILE=Qwen-Image-Edit-2509-Q6_K.gguf LIGHTNING=1 STEPS=8 CFG=1.0
rung l3q6L

echo "### LADDER DONE ### items: $(ls /root/outc/*.png | wc -l)"
