#!/bin/bash
# ★ 11/20 14:37 pq7go.sh の並べ替え(pq7go の親を止めてから起動。走っている pbs u951 はそのまま終わらせる)。
#   kh = 種類の頭(Qwen 版。work/t3lite/kh_patch.py + kh.pt = 層 14)。規約に沿う形。khy = kh + 切り出し版の向きの網(本・フライパン)。kn = 名前から決めた値(測定専用の上限)。
#   順: kh c951/u951 → ycb u951/ucl → kh ucl/ccl → ycb c951/ccl → khy c951/u951 → khy ucl/ccl → kn c951/u951 → c7 c951/u951 → y3 c951/u951
#   usage: nohup bash /root/sim/pq8go.sh > /root/sim/pq8go.out 2>&1 &    印 /root/sim/pq8_done
cd /root/sim || exit 1
until grep -q "PQ_DONE pbs" pq_pbs_u.out 2>/dev/null; do sleep 30; done
bash pq2.sh kh work/t3sub_s6q_ft23b_kh 9480 c951 u951 > pq_kh.out 2>&1
bash pq2.sh ycb work/t3sub_s6q_ft23b_ycb 9440 u951 ucl > pq_ycb.out 2>&1
bash pq2.sh kh work/t3sub_s6q_ft23b_kh 9480 ucl ccl >> pq_kh.out 2>&1
bash pq2.sh ycb work/t3sub_s6q_ft23b_ycb 9440 c951 ccl >> pq_ycb.out 2>&1
bash pq2.sh khy work/t3sub_s6q_ft23b_khy 9500 c951 u951 > pq_khy.out 2>&1
bash pq2.sh khy work/t3sub_s6q_ft23b_khy 9500 ucl ccl >> pq_khy.out 2>&1
bash pq2.sh kn work/t3sub_s6q_ft23b_kn 9460 c951 u951 > pq_kn.out 2>&1
bash pq2.sh c7 work/t3sub_s6q_ft23b_c7 9420 c951 u951 > pq_c7.out 2>&1
bash pq2.sh y3 work/t3sub_s6q_ft23b_y3 9380 c951 u951 > pq_y3.out 2>&1
echo PQ8_DONE > pq8_done
