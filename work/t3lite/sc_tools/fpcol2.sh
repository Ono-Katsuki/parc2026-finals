#!/bin/zsh
# 11/13 フライパンの柄の向きの網の追加データ: 1 課題 96 枚(ep0 3000)+ 手が開始時の位置でない版 48 枚(NOHOME、ep0 5000)
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
PY=./venv/bin/python; S=work/t3lite; Y=$S/yawd
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
env ENDS_ALL=1 JYAW=3.1416 $PY $S/yaw_collect.py --bddl work/t3_train --pat frying --gen 96 --ep0 3000 --out $Y/fp_tr2.npz > $Y/fp_tr2.log 2>&1 < /dev/null
env ENDS_ALL=1 JYAW=3.1416 NOHOME=1 $PY $S/yaw_collect.py --bddl work/t3_train --pat frying --gen 48 --ep0 5000 --out $Y/fp_tr3.npz > $Y/fp_tr3.log 2>&1 < /dev/null
ls -la $Y/fp_tr*.npz | awk '{print $5, $9}'; echo "$(date +%H:%M) FPCOL2_DONE"
