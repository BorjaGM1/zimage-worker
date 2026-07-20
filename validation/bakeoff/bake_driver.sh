#!/bin/bash
# Bake-off driver: 4 model configs × (5 stylized bare + 5 stylized enriched + 2 photoreal + exemplar).
# Fresh process per edit; resumable (skips existing PNGs). Timings per item land in manifest.jsonl.
set -u
cd /root
A=/root/frames
mkdir -p /root/outbake

run() { # model name group refs seed prompt
  local model="$1" name="$2" group="$3" refs="$4" seed="$5" prompt="$6"
  if [ -f "/root/outbake/$name.png" ]; then echo "SKIP $name"; return; fi
  echo "$prompt" | MODEL="$model" timeout 1500 python3 bake_item.py "$name" "$group" "$refs" "$seed" 2>&1 \
    | grep -E "ITEM_OK|OOM|TypeError|Error|Traceback" | tail -3
}

SC=("walking through a busy night market lit by paper lanterns"
    "standing on a rainy city street at night with neon reflections"
    "standing on a beach at sunset"
    "hiking through a snowy mountain pass"
    "sitting by a campfire in a dark forest")

BARE="Keep the same boy character and the same art style, but place him"
CHAR="The boy is a young adventurer with messy chestnut hair, a round freckled face, bright green eyes, wearing a red scarf, a mustard-yellow jacket with brass buttons, and a brown leather satchel, drawn in a soft hand-painted Ghibli-like anime style with painterly backgrounds. Keep this exact character and this exact art style, but place him"
KR="Keep the same boy and the photorealistic style, but place him"

for model in klein longcat_turbo longcat qwen2511; do
  echo "=== MODEL: $model ==="
  for i in 0 1 2 3 4; do
    run "$model" "${model}_bare_$i" stylized_bare "$A/base_ghibli.png" 42 "$BARE ${SC[$i]}. Full body."
    run "$model" "${model}_rich_$i" stylized_rich "$A/base_ghibli.png" 42 "$CHAR ${SC[$i]}. Full body."
  done
  run "$model" "${model}_real_0" photoreal "$A/base_real.png" 42 "$KR ${SC[0]}. Full body."
  run "$model" "${model}_real_1" photoreal "$A/base_real.png" 42 "$KR ${SC[1]}. Full body."
  run "$model" "${model}_exemplar" exemplar "$A/base_real.png,$A/base_ghibli.png" 42 \
    "Redraw the boy from image 1 in the art style of image 2, keeping his pose and the meadow scene."
done

echo "### BAKE DONE ### items: $(ls /root/outbake/*.png 2>/dev/null | wc -l)"
