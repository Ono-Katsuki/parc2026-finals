#!/bin/zsh
# ★ 11/06 先生の移植の確認: u40 を自前のループで。tool_f15 は 18/80・持ち上げ 26 → ここで揃わなければ先へ進まない。
cd ~/dev/PARC2026_pre; mkdir -p work/t3lite/mini
for k in 0 1 2; do env PYTHONPATH=/Users/USER/dev/LIBERO-plus PARC_LIBERO=/Users/USER/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 ./venv/bin/python work/t3lite/mini_dagger.py eval --teacher --shard $k/3 --out work/t3lite/mini/teacher_u40_$k.json > work/t3lite/mini/teacher_u40_$k.log 2>&1 & done; wait
grep -h EVAL_DONE work/t3lite/mini/teacher_u40_*.log; echo MINI_CHECK_DONE
