#!/bin/zsh
# 11/13 順方向の終わりの状態が無いモカ 4 課題(bddl 配置で yaw が ±180 に固定だった)を、回してから撮り直す
cd ~/dev/PARC2026_pre; setopt null_glob
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MOKAYC=90 ENDS_ALL=1 JYAW=3.1416 NOENDS=1
PY=./venv/bin/python; S=work/t3lite; Y=$S/yawd
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "yawmk2 $$" > $L ) 2>/dev/null; do sleep 20; done
$PY $S/yaw_collect.py --bddl work/t3_train --pat moka --gen 48 --ep0 2000 --out $Y/mk_tr2.npz > $Y/mk_tr2.log 2>&1 < /dev/null &
P1=$!
$PY $S/yaw_collect.py --bddl work/t3_train --pat moka --gen 8 --ep0 7000 --out $Y/mk_va2.npz > $Y/mk_va2.log 2>&1 < /dev/null
wait $P1
for f in mk_tr2 mk_va2; do tail -1 $Y/$f.log; done
rm -f $L; echo "$(date +%H:%M) YAWMK2_DONE"
