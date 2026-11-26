#!/bin/zsh
# ★ 11/24 案 B の鎖(records/2026-11-24/head_retrain_B.md の 1〜5)。前の対(rq28 の pid を引数 1)が終わってから始める。止まったら先へ進まない。印 B_CHAIN_DONE
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre || exit 1
W=${1:-}; [ -n "$W" ] && while kill -0 $W 2>/dev/null; do /bin/sleep 20; done
S=work/t3lite; D=$S/mini27; D0=$S/mini25; N=$S/hnet/noise; PY=./venv/bin/python; mkdir -p $N
echo "$(date +%H:%M) 1 付け直し"
OLD=$D/old_rl,$D/old_rlu,$D0/rlp,$D/old_rl2,$D/old_rlu2,$D/old_r1,$D/old_u1,$D/old_r2,$D/old_u2
BKS=$D/c1,$D/o1,$D/s1,$D/d1,$D/c2,$D/o2,$D/s2,$D/d2
$PY $S/hnet/relabel_noise.py --data $OLD --out $N/s0 --seed 0 > $N/relabel_s0.log 2>&1 || { echo "★ 付け直し s0 失敗"; exit 1; }
for k in 1 2 3 4 5; do $PY $S/hnet/relabel_noise.py --data $BKS --out $N/bk$k --seed $k > $N/relabel_bk$k.log 2>&1 || { echo "★ 付け直し bk$k 失敗"; exit 1; }; done
[ "$(cat $N/relabel_*.log | grep -c RELABEL_NOISE_DONE)" = 6 ] || { echo "★ 付け直しの印が 6 でない"; exit 1; }
for d in ${(s:,:)OLD}; do a=$(ls $d | grep -c '\.npz$'); b=$(ls $N/s0/${d:t} | grep -c '\.npz$'); [ $a = $b ] || { echo "★ 本数違い ${d:t} $a $b"; exit 1; }; done
for k in 1 2 3 4 5; do for d in ${(s:,:)BKS}; do a=$(ls $d | grep -c '\.npz$'); b=$(ls $N/bk$k/${d:t} | grep -c '\.npz$'); [ $a = $b ] || { echo "★ 本数違い bk$k ${d:t}"; exit 1; }; done; done
tail -1 $N/relabel_s0.log
echo "$(date +%H:%M) 2 頭の学習"
NO=$N/s0/old_rl,$N/s0/old_rlu,$N/s0/rlp,$N/s0/old_rl2,$N/s0/old_rlu2,$N/s0/old_r1,$N/s0/old_u1,$N/s0/old_r2,$N/s0/old_u2
NB=""; for k in 1 2 3 4 5; do for b in c1 o1 s1 d1 c2 o2 s2 d2; do NB="$NB,$N/bk$k/$b"; done; done
FX=$S/fxd/t1,$S/fxd/t2,$S/fxd/dg1,$S/fxd/dg2
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
$PY $S/fxtrain.py --base $S/mini27/head_c2.pt --old "$NO$NB" --fx $FX --head $S/fxh/head_nb.pt --steps 12000 > $S/fxh/head_nb.log 2>&1 || { echo "★ 頭の学習失敗"; exit 1; }
grep -a "コマ\|終わり\|FXTRAIN_DONE" $S/fxh/head_nb.log | head -6
grep -aq FXTRAIN_DONE $S/fxh/head_nb.log || { echo "★ FXTRAIN_DONE が無い"; exit 1; }
echo "$(date +%H:%M) 3 終わりの枝"
GATE=1 MIX=xl_u951 $PY $S/done_fit5.py $S/fxh/head_nb.pt $S/fxh/head_nbD.pt > $S/done_fit5_nb.out 2>&1 || { echo "★ 終わりの枝失敗"; exit 1; }
tail -4 $S/done_fit5_nb.out; grep -q DONEFIT5_DONE $S/done_fit5_nb.out || { echo "★ DONEFIT5_DONE が無い"; exit 1; }
echo "$(date +%H:%M) 4 測定用の写し"
V=kzs15fdcgymfwhrnbdbg; T=work/t3sub_${V}s
[ -e $T ] && { echo "★ もうある $T"; exit 1; }; cp -R work/t3sub_kzs15fdcgymfwhrdbgs $T
ln -sfn $PWD/$S/fxh/head_nbD.pt $T/model_weights/head.pt; readlink $T/model_weights/head.pt
[ -e $T/model_weights/hnet.pt ] && { echo "★ 網が入っている"; exit 1; }
cmp $T/policy_server.py work/t3sub_kzs15fdcgymfwhrdbgs/policy_server.py || { echo "★ サーバが違う"; exit 1; }
echo "$(date +%H:%M) 5 通しの対"
work/t3lite/rq28.sh "${V}:u951 ${V}:off951" > work/t3lite/fxh/rq28_nb.out 2>&1
grep '合計\|DONE' work/t3lite/fxh/rq28_nb.out
echo B_CHAIN_DONE
