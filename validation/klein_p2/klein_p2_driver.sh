#!/bin/bash
# klein phase-2: poses, catalog restyles, other-style sources, local edits, multi-ref, chain.
set -u
cd /root
F=/root/frames
mkdir -p /root/outbake

run() { # name group refs seed prompt
  local name="$1" group="$2" refs="$3" seed="$4" prompt="$5"
  if [ -f "/root/outbake/$name.png" ]; then echo "SKIP $name"; return; fi
  echo "$prompt" | MODEL=klein timeout 900 python3 bake_item.py "$name" "$group" "$refs" "$seed" 2>&1 \
    | grep -E "ITEM_OK|OOM|TypeError|Error|Traceback" | tail -2
}

K="Keep the same boy character and the same art style."

echo "=== A: POSE changes (ghibli source) ==="
run p2_pose_sit     pose "$F/base_ghibli.png" 42 "$K Show him sitting cross-legged on the grass, reading a book."
run p2_pose_run     pose "$F/base_ghibli.png" 42 "$K Show him running at full speed, dynamic side view."
run p2_pose_back    pose "$F/base_ghibli.png" 42 "$K Show him from behind, walking away down a winding path."
run p2_pose_closeup pose "$F/base_ghibli.png" 42 "$K Close-up portrait of his face, laughing joyfully."
run p2_pose_jump    pose "$F/base_ghibli.png" 42 "$K Show him mid-air jumping over a small stream, action pose."
run p2_pose_bike    pose "$F/base_ghibli.png" 42 "$K Show him riding a bicycle down a country road."

echo "=== B: CATALOG RESTYLE (ghibli -> other styles, same pose/scene) ==="
run p2_style_3d    restyle "$F/base_ghibli.png" 42 "Repaint this image as a polished 3D rendered video-game character, keeping the same boy, same pose, and same meadow scene."
run p2_style_pixel restyle "$F/base_ghibli.png" 42 "Repaint this image as retro pixel art, keeping the same boy, same pose, and same meadow scene."
run p2_style_oil   restyle "$F/base_ghibli.png" 42 "Repaint this image as a classical oil painting, keeping the same boy, same pose, and same meadow scene."
run p2_style_photo restyle "$F/base_ghibli.png" 42 "Turn this into a photorealistic photograph of a real boy with the same outfit, same pose, and same meadow scene."

echo "=== C: OTHER SOURCE STYLES -> scene/pose change ==="
run p2_src3d_market   othersrc "$F/src_3d.png"    42 "Keep the same boy character and the same 3D art style, but place him walking through a busy night market lit by paper lanterns. Full body."
run p2_src3d_campfire othersrc "$F/src_3d.png"    42 "Keep the same boy character and the same 3D art style, but show him sitting by a campfire in a dark forest."
run p2_srcpixel_beach othersrc "$F/src_pixel.png" 42 "Keep the same boy character and the same pixel art style, but place him standing on a beach at sunset. Full body."
run p2_srcreal_run    othersrc "$F/base_real.png" 42 "Keep the same boy and the photorealistic style, but show him running at full speed, dynamic side view."

echo "=== D: LOCAL EDITS (ghibli source) ==="
run p2_edit_nobag   localedit "$F/base_ghibli.png" 42 "Remove the brown satchel bag. Keep everything else exactly the same."
run p2_edit_umbrella localedit "$F/base_ghibli.png" 42 "Make it rain and give him a red umbrella held over his head. Keep everything else the same."
run p2_edit_smile   localedit "$F/base_ghibli.png" 42 "Make him smile broadly. Keep everything else exactly the same."

echo "=== E: MULTI-REF ==="
run p2_mref_scene multiref "$F/base_ghibli.png,$F/scene_beach.png" 42 "Place the boy from image 1 into the beach scene from image 2, keeping his art style."
run p2_mref_style multiref "$F/base_ghibli.png,$F/src_pixel.png" 42 "Redraw the boy from image 1 in the pixel art style of image 2, keeping his pose and the meadow scene."

echo "=== F: CHAIN (2 hops) ==="
run p2_chain_0 chain "$F/base_ghibli.png" 42 "Keep the same boy character and the same art style, but place him walking through a busy night market lit by paper lanterns. Full body."
[ -f /root/outbake/p2_chain_0.png ] && run p2_chain_1 chain "/root/outbake/p2_chain_0.png" 42 "Keep the same boy character and the same art style, but place him standing on a rainy city street at night. Full body."

echo "### P2 DONE ### items: $(ls /root/outbake/*.png 2>/dev/null | wc -l)"
