#!/bin/bash
# ★ 11/20 17:35 pq17go.sh の後ろ(走っている台本は触らない。pq17_done を待つ)
# ここまで(pq16 の 1〜3 つ目): 片側の止め kza は全重ね c951 で kzp と 得 0 失 0(46)・摂動なし 57(kzpt 53・基準 56 / 取り直し 53 = 摂動なしの揺れ ±3)。
#   向きの網なし kzan は全重ね c951 で 44(フライパン 2 本を失う)= 向きの網は全重ねで効いている → 候補は kzp か kza。
#   (A) kza の学習外: 全重ね u951(kzp_u951 24 と厳密な対)と 摂動なし ucl(kzpt_ucl 25)→ kzp と kza のどちらを出すか
#   (B) 滑らかさの変種(並進の指令の立ち上がりの上限。kzp の上に sl_patch.py): kzs15 / kzs10 の全重ね c951(対の相手は軌跡つきの kzpt_c951。kza は c951 で kzp と成功の集合が同じ)
#   (C) kza の 2 つ目の種: c952・u952(相手は pq16 の pbs_c952 と pq17 の pbs_u952)
#   印 PQ18_DONE(/root/sim/pq18_done)・進み /root/sim/pq18go.log
cd /root/sim || exit 1
until [ -e pq17_done ]; do sleep 30; done
grep -q PQ17_DONE pq17_done || { echo "★ pq17 が正常に終わっていない" > pq18_done; exit 1; }
B=work/t3sub_s6q_ft23b
for d in ${B}_kza ${B}_kzs15 ${B}_kzs10; do [ -d pre/$d ] || { echo "★ 写しが無い $d" > pq18_done; exit 1; }; done
log() { echo "$(date +%H:%M) $1 終わり: $(for t in $2; do echo -n "$t: $(grep -ah '合計' out/${t}_?.out | tr '\n' ' ')| "; done)" >> pq18go.log; }
bash pq2s.sh kza ${B}_kza 9900 u951 ucl > pq_kza_u951ucl.out 2>&1
log A "kza_u951 kza_ucl"
bash pq2t.sh kzs15 ${B}_kzs15 9940 c951 > pq_kzs15_c951.out 2>&1 &
sleep 40
bash pq2t.sh kzs10 ${B}_kzs10 9960 c951 > pq_kzs10_c951.out 2>&1 &
wait
log B "kzs15_c951 kzs10_c951"
bash pq2s.sh kza ${B}_kza 9980 c952 u952 > pq_kza_952.out 2>&1
log C "kza_c952 kza_u952"
echo PQ18_DONE > pq18_done
