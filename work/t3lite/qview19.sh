#!/bin/zsh
# ★ 11/16 ft19v(摂動つきで追い学習した掴む点)を焼き、学習外 init の摂動つき 177 枚で今の提出(qwen/qwen_place)と比べる。出力 work/t3lite/qview19.out、印 QVIEW19_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite; PY=./venv/bin/python; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
while ps -axo command | grep -q "[g]tview.sh"; do sleep 30; done
grep -q FT_DONE $S/ft19v_q08.log || { echo "学習が終わっていない"; exit 1 }
until ( set -o noclobber; echo "qview19 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
$PY $S/bake_q.py $S/ft19v_q08 $PWD/$S/bake_ft19v 2>&1 | grep -a BAKE_DONE || { echo "焼き込み失敗"; exit 1 }
echo "$(date +%H:%M) 今の提出(qwen / qwen_place)"; $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW"
echo "$(date +%H:%M) ft19v(掴む・置くとも)"; MODEL=$PWD/$S/bake_ft19v MODELP=$PWD/$S/bake_ft19v $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW"
echo "$(date +%H:%M) QVIEW19_DONE"
