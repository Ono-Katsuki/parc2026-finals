#!/bin/zsh
# ★ 11/20 作り直した手本の最終の一覧 → 1 本ごとの締め(rt_zfilter)→ 束ねた点検(rt_guard)→ Pod 用の束。
#   段の順(先に挙げた段で採れた本が勝つ): A(σ3.5)→ D(4.0)→ E(4.5)→ F(5.5)→ B(3.0)→ C(2.5)。強く均した段を先に(a3 が小さい側)。
#   鎖(rt_smchain2.sh)と後段(rt_smhi_run.sh)の両方の終わりの印を確かめてから打つ(途中の out を読まない)。鎖が書く <P>_take.json(A・B・C だけ)とは別の名前 <P>_takeU.json に書く。
#   点検が落ちたら束は作らない(閾値は緩めない)。
#   usage: rt_final.sh <t1|t2> <接頭辞 例 t1L> <束の出力 dir>   印 RT_FINAL_DONE
set -e
cd ~/dev/PARC2026_pre
S=$1; P=$2; D=$3; R=work/t2eval/pte/rt
grep -aq "RT_SMCHAIN_DONE $P" $R/$P.smchain2 || { echo "★ 鎖が終わっていない($R/$P.smchain2)"; exit 1; }
grep -aq "RT_SMHI_RUN_DONE $P" $R/$P.smhi || { echo "★ 後段が終わっていない($R/$P.smhi)"; exit 1; }
[ -e $D ] && { echo "★ $D が既にある"; exit 1; }
names=()
for g in A D E F B C; do for k in 0 1 2 3 4 5 6 7; do [ -d $R/${P}p$g$k/out ] && names+=(${P}p$g$k); done; done
echo "段: $names"
export RT_SET=$S
./venv/bin/python work/t2eval/pte/rt_smooth.py list $R/${P}_takeU.json $names
./venv/bin/python work/t2eval/pte/rt_zfilter.py $R/${P}_takeU.json $R/${P}_takeUz.json
./venv/bin/python work/t2eval/pte/rt_guard.py $R/${P}_takeUz.json | tee $R/${P}_guardU.txt
grep -q RT_GUARD_PASS $R/${P}_guardU.txt || { echo "★ 点検が落ちた → 束は作らない"; exit 1; }
./venv/bin/python work/t2eval/pte/rt_smooth.py export $D $R/${P}_takeUz.json
echo "RT_FINAL_DONE $P $D"
