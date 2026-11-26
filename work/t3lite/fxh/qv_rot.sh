#!/bin/zsh
# ★ 11/22 穴の大きさを学習なしで測る: 今の読み手(bake_ft23b = 掴む点・置く点)の机上の誤差を、カメラの条件(ずらし・回転・寄り)で分けて読む。走らせ直し(rerun_c0)の後・ロックを取って 1 本だけ。印 QV_ROT_DONE
cd ~/dev/PARC2026_pre || exit 1; F=work/t3lite/fxh; L=work/t2eval/.mac_busy
until grep -aq 'RERUN_C0_DONE' $F/rq27h.out 2>/dev/null; do sleep 60; done
until ( set -o noclobber; echo "qv_rot $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
cd work/t3lite && ../../venv/bin/python pod7/qv7.py bake_ft23b '' fxh/qv_rot_ft23b.json gt_view_ho gt_u40e gt_off > fxh/qv_rot.log 2>&1
echo "$(date +%H:%M) QV_ROT_DONE" >> fxh/qv_rot.log
