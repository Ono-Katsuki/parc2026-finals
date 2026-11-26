#!/bin/zsh
# ★ 11/11 補正器の手本を今の規則(縁つまみ RIMC・ホーム始まり)で集め直す。軽い sim 3 本(提出サーバの測定と並べて良い)。学習は perc6_train.sh
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export RIMC=1 RIMV_AX=1 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1
N=${1:-3}
P=(); for k in $(seq 0 $((N-1))); do caffeinate -i $PY work/t3lite/refine_collect.py --out $D/h1 --eps 6 --seed 21 --miss .15 --shard $k/$N > $D/ch1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
[ "$(cat $D/ch1_?.log | grep -c COLLECT_DONE)" = $N ] || { echo "収集が完走せず停止 h1"; exit 1; }
echo "$(date '+%H:%M') h1(gtr・ホーム・縁つまみ) $(ls $D/h1 | wc -l) 本"
P=(); for k in $(seq 0 $((N-1))); do env ENDS_ALL=1 caffeinate -i $PY work/t3lite/refine_collect.py --tasks work/t3_u55 --out $D/hu1 --eps 6 --seed 22 --miss .15 --shard $k/$N > $D/chu1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
[ "$(cat $D/chu1_?.log | grep -c COLLECT_DONE)" = $N ] || { echo "収集が完走せず停止 hu1"; exit 1; }
echo "$(date '+%H:%M') hu1(u55・ホーム・縁つまみ) $(ls $D/hu1 | wc -l) 本"; echo PERC6_COLLECT_DONE
