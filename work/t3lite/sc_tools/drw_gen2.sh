#!/bin/zsh
# 引き出しの椀の学習の絵を増やす(配置 40/課題・別の種 → 全重ねの絵 24 環境 × 10 配置)。レーンの外・sim は 1 本ずつ
cd /Users/USER/dev/PARC2026_pre || exit 1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
./venv/bin/python work/t3lite/fxh/mk_drw_init_tr.py work/t3_drw_init_tr2 40 1 || { echo GEN2_FAIL; exit 1; }
C7_HOME=1 ./venv/bin/python work/t3lite/cam_gen7.py work/t3lite/c7_drw2 0/1 work/t3_drw_init_tr2 24 10 8 || { echo GEN2_FAIL; exit 1; }
echo GEN2_DONE
