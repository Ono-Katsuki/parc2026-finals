#!/bin/bash
# ★ 11/20 14:30 pq5go.sh / pq6go.sh の残りの並べ替え(親だけ止めてから起動。走っている pbs u951 はそのまま終わらせる)。
#   先頭に kn(種類の値を Qwen の答えた名前から決める測定専用の上限。work/t3lite/pod7/kn_patch.py)を入れる。
#   順: kn c951/u951 → ycb u951/ucl → kn ucl/ccl → ycb c951/ccl → c7 c951/u951 → y3 c951/u951
#   usage: nohup bash /root/sim/pq7go.sh > /root/sim/pq7go.out 2>&1 &    印 /root/sim/pq7_done
cd /root/sim || exit 1
until grep -q "PQ_DONE pbs" pq_pbs_u.out 2>/dev/null; do sleep 30; done
bash pq2.sh kn work/t3sub_s6q_ft23b_kn 9460 c951 u951 > pq_kn.out 2>&1
bash pq2.sh ycb work/t3sub_s6q_ft23b_ycb 9440 u951 ucl > pq_ycb.out 2>&1
bash pq2.sh kn work/t3sub_s6q_ft23b_kn 9460 ucl ccl >> pq_kn.out 2>&1
bash pq2.sh ycb work/t3sub_s6q_ft23b_ycb 9440 c951 ccl >> pq_ycb.out 2>&1
bash pq2.sh c7 work/t3sub_s6q_ft23b_c7 9420 c951 u951 > pq_c7.out 2>&1
bash pq2.sh y3 work/t3sub_s6q_ft23b_y3 9380 c951 u951 > pq_y3.out 2>&1
echo PQ7_DONE > pq7_done
