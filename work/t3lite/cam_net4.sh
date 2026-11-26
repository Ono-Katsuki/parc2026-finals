#!/usr/bin/env zsh
# ★ 11/17 夜 視点の網にノイズ 5 種の増強を足して学習し直す(cam_net4.pt)。印 CAMNET4_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "camnet4 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python work/t3lite/cam_net4.py work/t3lite/cam_net4.pt 30
