#!/bin/bash
# ★ 11/20 17:00 pq14go.sh の差し替え(親だけ pid で止めた後に起動。pq12go.sh は触らない)。順番を「候補が本物か」→「滑らかさの変種」に並べ直した。
# きっかけ: 候補 kzp の摂動なし cs60 が 53/60(基準 56)で、失 6 のうち 5 本が掴めず。軌跡を見ると サラダドレッシング ep0 ×2 は閉じる高さが 4cm 高い(高さの止め)、
#   フライパン ep0・本(STUDY2 ep1)は回す向きが基準と逆(向きの頭)。採否は全部 種 951 の対だけで決めていた → 別の種 952 で積み上げが再現するかを先に見る。
#   (A) khy・khz の摂動なし(どの部品で落ちるか) (B) pbs・kzp の摂動なしをもう 1 回(揺れの幅)
#   (D) pbs と kzp の全重ね 種 952(学習済み c952 → 学習外 u952。pq2s.sh) (C) 滑らかさの変種 kzs15 / kzs10 の全重ね c951   印 PQ15_DONE
cd /root/sim || exit 1
until [ -e pq12_done ]; do sleep 30; done
grep -q PQ12_DONE pq12_done || { echo "★ pq12 が正常に終わっていない" > pq15_done; exit 1; }
two() {   # two <台本> <名1> <写し1> <名2> <写し2> <ポート> <条件>(出力は pq_<名>_<条件>.out)
  for d in $3 $5; do [ -d pre/$d ] || { echo "★ 写しが無い $d" > pq15_done; exit 1; }; done
  bash $1 $2 $3 $6 $7 > pq_$2_$7.out 2>&1 &
  sleep 40
  bash $1 $4 $5 $(($6 + 20)) $7 > pq_$4_$7.out 2>&1 &
  wait
  echo "$(date +%H:%M) $2 $4 $7 終わり: $(grep -ah '合計' out/$2_$7_?.out out/$4_$7_?.out | tr '\n' ' ')" >> pq15go.log
}
B=work/t3sub_s6q_ft23b
two pq2t.sh khyc ${B}_khy khzc ${B}_khz 9640 ccl
two pq2t.sh pbs2 $B kzpu ${B}_kzp 9680 ccl
two pq2s.sh pbs $B kzp ${B}_kzp 9720 c952
two pq2s.sh pbs $B kzp ${B}_kzp 9760 u952
two pq2t.sh kzs15 ${B}_kzs15 kzs10 ${B}_kzs10 9800 c951
echo PQ15_DONE > pq15_done
