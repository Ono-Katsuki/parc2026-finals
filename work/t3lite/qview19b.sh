#!/bin/zsh
# 11/16 qview19 のやり直し(測定側の殻に camn が無く落ちた)。印 QVIEW19_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite; PY=./venv/bin/python; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "qview19b $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
echo "$(date +%H:%M) 今の提出(qwen / qwen_place)"; $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
echo "$(date +%H:%M) ft19v(掴む・置くとも)"; MODEL=$PWD/$S/bake_ft19v MODELP=$PWD/$S/bake_ft19v $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
echo "$(date +%H:%M) QVIEW19_DONE"
