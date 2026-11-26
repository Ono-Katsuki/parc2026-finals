#!/bin/zsh
# ★ 11/11 補正器の手本の 2 周目(別 seed)。1 周目(perc6_collect.sh)が終わってから走る。ホーム始まりの手本を旧来分(1,235 本)より多くする
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd
until grep -q PERC6_COLLECT_DONE work/t3lite/perc6_collect.out 2>/dev/null; do sleep 20; done
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export RIMC=1 RIMV_AX=1 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1
N=${1:-4}
P=(); for k in $(seq 0 $((N-1))); do caffeinate -i $PY work/t3lite/refine_collect.py --out $D/h2 --eps 6 --seed 31 --miss .15 --shard $k/$N > $D/ch2_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
[ "$(cat $D/ch2_?.log | grep -c COLLECT_DONE)" = $N ] || { echo "収集が完走せず停止 h2"; exit 1; }
echo "$(date '+%H:%M') h2 $(ls $D/h2 | wc -l) 本"
P=(); for k in $(seq 0 $((N-1))); do env ENDS_ALL=1 caffeinate -i $PY work/t3lite/refine_collect.py --tasks work/t3_u55 --out $D/hu2 --eps 6 --seed 32 --miss .15 --shard $k/$N > $D/chu2_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
[ "$(cat $D/chu2_?.log | grep -c COLLECT_DONE)" = $N ] || { echo "収集が完走せず停止 hu2"; exit 1; }
echo "$(date '+%H:%M') hu2 $(ls $D/hu2 | wc -l) 本"; echo PERC6_COLLECT2_DONE
