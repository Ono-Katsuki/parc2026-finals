#!/bin/zsh
# 11/16 置く点の外れ方を 1 枚ごとに残す(掴む ft19v・置く ft19p)。出力 work/t3lite/qview20.json、印 QVIEW_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "qview20 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
QV_OUT=$S/qview20.json MODEL=$PWD/$S/bake_ft19v MODELP=$PWD/$S/bake_ft19p ./venv/bin/python $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
