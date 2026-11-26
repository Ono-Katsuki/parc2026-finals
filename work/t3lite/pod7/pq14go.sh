#!/bin/bash
# ★ 11/20 16:50 pq13go.sh の差し替え(親だけ pid で止めた後に起動。pq12go.sh は触らない)
# きっかけ: 候補 kzp の摂動なし cs60(kzpt_ccl)が 53/60 で基準 pbs_ccl 56 より低く、失 6 のうち 5 本が「持ち上げ 0〜1cm」(本 ×2・サラダドレッシング ×2・フライパン)。
#   基準は done 60/60 だった = 重ねた部品のどれかが、摂動なしの掴みを壊している疑い。摂動なしは種を固定しないので、揺れの幅も一緒に測る。
#   (A) khy(種類の頭 + 向き)と khz(+ 高さの止め)の摂動なし → どの部品で落ちるか
#   (B) 基準 pbs と候補 kzp の摂動なしをもう 1 回 → 摂動なしの揺れの幅
#   (C) 滑らかさの変種 kzs15 / kzs10 の全重ね c951(pq13go.sh と同じ) 印 PQ14_DONE
cd /root/sim || exit 1
until [ -e pq12_done ]; do sleep 30; done
grep -q PQ12_DONE pq12_done || { echo "★ pq12 が正常に終わっていない" > pq14_done; exit 1; }
two() {   # two <名1> <写し1> <名2> <写し2> <ポート> <条件>
  for d in $2 $4; do [ -d pre/$d ] || { echo "★ 写しが無い $d" > pq14_done; exit 1; }; done
  bash pq2t.sh $1 $2 $5 $6 > pq_$1.out 2>&1 &
  sleep 40
  bash pq2t.sh $3 $4 $(($5 + 20)) $6 > pq_$3.out 2>&1 &
  wait
  echo "$(date +%H:%M) $1 $3 $6 終わり" >> pq14go.log
}
two khyc work/t3sub_s6q_ft23b_khy khzc work/t3sub_s6q_ft23b_khz 9640 ccl
two pbs2 work/t3sub_s6q_ft23b kzpu work/t3sub_s6q_ft23b_kzp 9680 ccl
two kzs15 work/t3sub_s6q_ft23b_kzs15 kzs10 work/t3sub_s6q_ft23b_kzs10 9720 c951
echo PQ14_DONE > pq14_done
