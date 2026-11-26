#!/bin/zsh
# ★ 11/22 qv_rot.sh の続き: gt_off(カメラ行列なし・課題名に部屋なし)で落ちて json が出なかった → 2 組だけで測り直す。印 QV_ROT_DONE
cd ~/dev/PARC2026_pre || exit 1; L=$HOME/dev/PARC2026_pre/work/t2eval/.mac_busy
until ( set -o noclobber; echo "qv_rot $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
cd work/t3lite && ../../venv/bin/python pod7/qv7.py bake_ft23b '' fxh/qv_rot_ft23b.json gt_view_ho gt_u40e > fxh/qv_rot2.log 2>&1
echo "$(date +%H:%M) QV_ROT_DONE" >> fxh/qv_rot2.log
