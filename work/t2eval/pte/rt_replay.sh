#!/bin/zsh
# ★ 11/17 作り直した手本(retime.py)を Mac の sim で再生して成否を確かめる(方策なし・1 本)。usage: rt_replay.sh <名前>
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
N=$1; D=work/t2eval/pte/rt/$N; LP=$HOME/dev/LIBERO-plus; KIT=$HOME/dev/PARC2026_pre
[ -s $D/$N.json ] || { echo "★ $D/$N.json が無い"; exit 1; }
rm -rf $D/out; mkdir -p $D/out work/t1csv
env MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    PARC_REPLAY=$D/$N.json PARC_REC_JOINT=1 PARC_EVAL=1 PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 PARC_TASKS_ORDER=file \
    PARC_TC=work/evalcfg/tc.json PARC_TASKS=$D/$N.txt PARC_OUT=$D/out PARC_MODEL_ID=retime_$N PARC_T1_TASKS_CSV=work/t1csv/rt_$N.csv \
    nice -n 5 ./venv/bin/python work/collect_dpo.py 1 $(grep -c . $D/$N.txt) > $D/replay.log 2>&1
echo "$(date '+%H:%M') RT_REPLAY_DONE $N rc=$? $(ls $D/out/*.npz | wc -l | tr -d ' ') 本"
