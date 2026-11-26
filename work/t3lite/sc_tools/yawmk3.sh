#!/bin/zsh
# 11/13 モカの向きラベルを増やす: ホーム始まり 8 課題 × 96、腕が順方向の終わりの姿勢のまま(u40 の init と同じ見え方)× 48 → モカだけの向きの網 yawmk1
cd ~/dev/PARC2026_pre; setopt null_glob
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MOKAYC=90 ENDS_ALL=1 JYAW=3.1416 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
PY=./venv/bin/python; S=work/t3lite; Y=$S/yawd
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "yawmk3 $$" > $L ) 2>/dev/null; do sleep 20; done
$PY $S/yaw_collect.py --bddl work/t3_train --pat moka --gen 96 --ep0 3000 --out $Y/mk_tr3.npz > $Y/mk_tr3.log 2>&1 < /dev/null &
P1=$!
env NOHOME=1 $PY $S/yaw_collect.py --bddl work/t3_train --pat moka --gen 48 --ep0 5000 --out $Y/mk_tr4.npz > $Y/mk_tr4.log 2>&1 < /dev/null
wait $P1
for f in mk_tr3 mk_tr4; do tail -1 $Y/$f.log; done
$PY $S/yaw_net.py --tr $Y/mk_tr.npz,$Y/mk_tr2.npz,$Y/mk_tr3.npz,$Y/mk_tr4.npz --val $Y/mk_va.npz,$Y/mk_va2.npz,$Y/mk_g.npz,$Y/mk_u.npz --ref $S/refd/dref6.pt --out $Y/yawmk1.pt > $Y/yawmk1.log 2>&1 < /dev/null
grep -E "^周 200" $Y/yawmk1.log | tr '|' '\n' | cut -c1-110
rm -f $L; echo "$(date +%H:%M) YAWMK3_DONE"
