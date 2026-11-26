#!/bin/zsh
# ★ 11/20 夜 rt_pool2.sh のシャード数を選べる版(M4 Pro は性能コア 8・sim 1 本 2.5〜2.9GB → 6 本まで)。usage: rt_pool3.sh <シャード数> <名前> <手本の dir> <追加引数...>。印 RT_POOL_DONE
cd ~/dev/PARC2026_pre || exit 1; NS=$1; N=$2; S=$3; shift 3; X=($@); P=()
for k in {0..$((NS-1))}; do ( ./venv/bin/python work/t2eval/pte/retime.py ${N}$k $S --stride $NS --offset $k $X | tail -2; work/t2eval/pte/rt_replay.sh ${N}$k ) > work/t2eval/pte/rt/${N}$k.out 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done
echo "$(date +%H:%M) RT_POOL_DONE $N $(cat work/t2eval/pte/rt/${N}?.out | grep -a RT_REPLAY_DONE | tr '\n' ' ')"
