#!/bin/zsh
# ★ 11/18 rt_pool.sh に retime.py の追加引数を渡せる版。usage: rt_pool2.sh <名前> <手本の dir> <追加引数...>。印 RT_POOL_DONE
cd ~/dev/PARC2026_pre || exit 1; N=$1; S=$2; shift 2; X=($@); P=()
for k in 0 1 2 3; do ( ./venv/bin/python work/t2eval/pte/retime.py ${N}$k $S --stride 4 --offset $k $X | tail -2; work/t2eval/pte/rt_replay.sh ${N}$k ) > work/t2eval/pte/rt/${N}$k.out 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done
echo "$(date +%H:%M) RT_POOL_DONE $N $(cat work/t2eval/pte/rt/${N}?.out | grep -a RT_REPLAY_DONE | tr '\n' ' ')"
