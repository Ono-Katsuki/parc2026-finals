#!/bin/zsh
# 11/13 フライパンの柄の向き(全周)の網のデータ: t3_train の 13 課題 × 48 枚(学習)+ 8 枚(検証)+ 物差し 3 つ
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
PY=./venv/bin/python; S=work/t3lite; Y=$S/yawd
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
env ENDS_ALL=1 JYAW=3.1416 $PY $S/yaw_collect.py --bddl work/t3_train --pat frying --gen 48 --ep0 2000 --out $Y/fp_tr.npz > $Y/fp_tr.log 2>&1 < /dev/null
env ENDS_ALL=1 JYAW=3.1416 $PY $S/yaw_collect.py --bddl work/t3_train --pat frying --gen 8 --ep0 7000 --out $Y/fp_va.npz > $Y/fp_va.log 2>&1 < /dev/null
$PY $S/yaw_collect.py --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_w --eps 0-1 --pat frying --out $Y/fp_w.npz > $Y/fp_w.log 2>&1 < /dev/null
$PY $S/yaw_collect.py --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --eps 0-1 --pat frying --out $Y/fp_g.npz > $Y/fp_g.log 2>&1 < /dev/null
$PY $S/yaw_collect.py --bddl work/t3_u55 --init-dir work/t3_u55_init --eps 0-1 --pat frying --out $Y/fp_u.npz > $Y/fp_u.log 2>&1 < /dev/null
ls -la $Y/fp_*.npz | awk '{print $5, $9}'; echo "$(date +%H:%M) FPCOL_DONE"
