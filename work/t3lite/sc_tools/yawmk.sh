#!/bin/zsh
# 11/13 モカの向きのラベルを作る(sim は reset だけ)→ 向きのモデル yaw2(本 + モカ)
cd ~/dev/PARC2026_pre; setopt null_glob
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MOKAYC=90
PY=./venv/bin/python; S=work/t3lite; Y=$S/yawd
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "yawmk $$" > $L ) 2>/dev/null; do sleep 20; done
env ENDS_ALL=1 JYAW=3.1416 $PY $S/yaw_collect.py --bddl work/t3_train --pat moka --gen 48 --ep0 2000 --out $Y/mk_tr.npz > $Y/mk_tr.log 2>&1 < /dev/null &
P1=$!
env ENDS_ALL=1 JYAW=3.1416 $PY $S/yaw_collect.py --bddl work/t3_train --pat moka --gen 8 --ep0 7000 --out $Y/mk_va.npz > $Y/mk_va.log 2>&1 < /dev/null
$PY $S/yaw_collect.py --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --eps 0-1 --pat moka --out $Y/mk_g.npz > $Y/mk_g.log 2>&1 < /dev/null
$PY $S/yaw_collect.py --bddl work/t3_u55 --init-dir work/t3_u55_init --eps 0-1 --pat moka --out $Y/mk_u.npz > $Y/mk_u.log 2>&1 < /dev/null
wait $P1
for f in mk_tr mk_va mk_g mk_u; do tail -1 $Y/$f.log; done
rm -f $L; echo "$(date +%H:%M) YAWMK_DONE"
