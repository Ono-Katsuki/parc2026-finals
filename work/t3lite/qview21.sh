#!/usr/bin/env zsh
# ★ 11/18 提出中の Qwen(ft20v)が摂動つきの画でどこを指すか(確かめ用 gt_view_ho・本当のカメラ行列で逆投影)。出力 qview21.json、印 QVIEW_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "qview21 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 QV_OUT=$S/qview21.json MODEL=$PWD/$S/bake_ft20v MODELP=$PWD/$S/bake_ft20v ./venv/bin/python $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
