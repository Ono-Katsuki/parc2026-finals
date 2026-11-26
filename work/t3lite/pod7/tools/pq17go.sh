#!/bin/bash
# ★ 11/20 17:05 pq16go.sh の後ろに並べる、版の選び方に依らない測定(走っている台本は触らない。pq16_done を待つ)
#   (1) 基準 pbs と候補 kzp の全重ね 学習外 u40h を 種 952 で(pq16 の c952 と合わせて「積み上げが 2 つ目の種でも出るか」の全体)
#   (2) 配布 4 課題 × init 10 の全重ね 種 951(off951。基準 pbs_off951 = 14/40・黄色い本 3/10)を kzp と kzn(切り出し版の向きの網なし)で
#       = 切り出し版の向きの網は「全重ねの本」を取り戻すために入れた部品。摂動なしで本を 2 本衝突させる(Mac の提出の形 kzps_off: 本 10 → 8)代わりに、全重ねの本で得があるかを見る
#   印 PQ17_DONE(/root/sim/pq17_done)・進み /root/sim/pq17go.log
cd /root/sim || exit 1
until [ -e pq16_done ]; do sleep 30; done
grep -q PQ16_DONE pq16_done || { echo "★ pq16 が正常に終わっていない" > pq17_done; exit 1; }
two() {   # two <台本> <名1> <写し1> <名2> <写し2> <ポート> <条件>
  for d in $3 $5; do [ -d pre/$d ] || { echo "★ 写しが無い $d" > pq17_done; exit 1; }; done
  bash $1 $2 $3 $6 $7 > pq_$2_$7.out 2>&1 &
  sleep 40
  bash $1 $4 $5 $(($6 + 20)) $7 > pq_$4_$7.out 2>&1 &
  wait
  echo "$(date +%H:%M) $2 $4 $7 終わり: $(grep -ah '合計' out/$2_$7_?.out out/$4_$7_?.out | tr '\n' ' ')" >> pq17go.log
}
B=work/t3sub_s6q_ft23b
two pq2s.sh pbs $B kzp ${B}_kzp 9800 u952
two pq2t.sh kzp ${B}_kzp kzn ${B}_kzn 9840 off951
echo PQ17_DONE > pq17_done
