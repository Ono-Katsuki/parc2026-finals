#!/usr/bin/env zsh
# ★ 11/18 照明を全部なめた camd3 を足して視点の網を学習し直す(cam_net5.pt)。camd3 の生成が終わってから・ロックで直列。印 CAMNET5_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy
until grep -q CAMD3_DONE work/t3lite/camd3.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "camnet5 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python work/t3lite/cam_net5.py work/t3lite/cam_net5.pt 30 > work/t3lite/cam_net5.out 2>&1
