#!/bin/zsh
# ★ 11/18 学習用の手本プールを先生で作り直して再生(CPU・4 分割)。usage: rt_pool.sh <名前> <手本の dir>。印 RT_POOL_DONE
cd ~/dev/PARC2026_pre || exit 1; N=$1; S=$2; P=()
for k in 0 1 2 3; do ( ./venv/bin/python work/t2eval/pte/retime.py ${N}$k $S --stride 4 --offset $k | tail -2; work/t2eval/pte/rt_replay.sh ${N}$k ) > work/t2eval/pte/rt/${N}$k.out 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done
echo "$(date +%H:%M) RT_POOL_DONE $N $(cat work/t2eval/pte/rt/${N}?.out | grep -a RT_REPLAY_DONE | tr '\n' ' ')"
