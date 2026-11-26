#!/bin/bash
# ★ 11/20 17:00 滑らかさの段の 1 つ目(pq12go.sh が終わってから。走っている台本は触らない)
# 候補 kzp に「並進の指令の立ち上がりの上限」(sl_patch.py)を足した測定専用の写し 2 つを、学習済みの型の全重ね c951(60 本・軌跡つき)で並べて回す。
#   kzs15 = SLEW 0.15 / kzs10 = SLEW 0.10。対の基準は同じ台本(pq2t.sh)で取り直した kzpt_c951(成功は kzp_c951 と一致するはず)。
#   採否: 成功が同じか上・かつ両方成功の本で採点の 9 項目(smq_metrics.py)が良くなること。良い方だけ u951 へ(次の台本)。印 PQ13_DONE
cd /root/sim || exit 1
until [ -e pq12_done ]; do sleep 30; done
grep -q PQ12_DONE pq12_done || { echo "★ pq12 が正常に終わっていない" > pq13_done; exit 1; }
for v in kzs15 kzs10; do [ -d pre/work/t3sub_s6q_ft23b_$v ] || { echo "★ 写しが無い $v" > pq13_done; exit 1; }; done
bash pq2t.sh kzs15 work/t3sub_s6q_ft23b_kzs15 9600 c951 > pq_kzs15.out 2>&1 &
sleep 40
bash pq2t.sh kzs10 work/t3sub_s6q_ft23b_kzs10 9620 c951 > pq_kzs10.out 2>&1 &
wait
echo PQ13_DONE > pq13_done
