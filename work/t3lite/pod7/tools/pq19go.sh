#!/bin/bash
# ★ 11/20 17:50 pq17go.sh・pq18go.sh の差し替え(どちらも pq16_done を待っている間に親だけ pid で止めてから起動。走っている pq16go.sh は触らない)
# 変えた理由: (a) 向きの網なし kzn は全重ねで 2 本失って候補から外れた → pq17 の off951 の相手を kzn から kzg に替える
#            (b) 新しい測定専用の写し kzg = kzp + 「開いた指のまま『持っている』と読む誤読を止める」(hg_patch.py)を先に測る
#   1) kzg 全重ね c951・u951(相手は kzp_c951 46・kzp_u951 24。厳密な対)
#   2) kzg 摂動なし ccl・ucl(相手は kzpt_ccl ほか 6 走り・kzpt_ucl。本ごとに読む)
#   3) kza 学習外 u951・ucl(kzp と kza のどちらか)
#   4) 基準 pbs と kzp の学習外 u952(2 つ目の種)
#   5) 配布 4 課題 × init 10 の全重ね off951 を kzp と kzg で(基準 pbs_off951 = 14/40)
#   6) 滑らかさの変種 kzs15 / kzs10 の全重ね c951(相手は軌跡つきの kzpt_c951)
#   印 PQ19_DONE(/root/sim/pq19_done)・進み /root/sim/pq19go.log
cd /root/sim || exit 1
until [ -e pq16_done ]; do sleep 30; done
grep -q PQ16_DONE pq16_done || { echo "★ pq16 が正常に終わっていない" > pq19_done; exit 1; }
B=work/t3sub_s6q_ft23b
for d in $B ${B}_kzp ${B}_kza ${B}_kzg ${B}_kzs15 ${B}_kzs10; do [ -d pre/$d ] || { echo "★ 写しが無い $d" > pq19_done; exit 1; }; done
log() { echo "$(date +%H:%M) $1 終わり: $(for t in $2; do echo -n "$t: $(grep -ah '合計' out/${t}_?.out | tr '\n' ' ')| "; done)" >> pq19go.log; }
two() {   # two <台本> <名1> <写し1> <名2> <写し2> <ポート> <条件>
  bash $1 $2 $3 $6 $7 > pq_$2_$7.out 2>&1 &
  sleep 40
  bash $1 $4 $5 $(($6 + 20)) $7 > pq_$4_$7.out 2>&1 &
  wait
}
bash pq2s.sh kzg ${B}_kzg 10000 c951 u951 > pq_kzg_951.out 2>&1
log 1 "kzg_c951 kzg_u951"
bash pq2s.sh kzg ${B}_kzg 10020 ccl ucl > pq_kzg_cl.out 2>&1
log 2 "kzg_ccl kzg_ucl"
bash pq2s.sh kza ${B}_kza 10040 u951 ucl > pq_kza_u951ucl.out 2>&1
log 3 "kza_u951 kza_ucl"
two pq2s.sh pbs $B kzp ${B}_kzp 10060 u952
log 4 "pbs_u952 kzp_u952"
two pq2t.sh kzp ${B}_kzp kzg ${B}_kzg 10100 off951
log 5 "kzp_off951 kzg_off951"
two pq2t.sh kzs15 ${B}_kzs15 kzs10 ${B}_kzs10 10140 c951
log 6 "kzs15_c951 kzs10_c951"
echo PQ19_DONE > pq19_done
