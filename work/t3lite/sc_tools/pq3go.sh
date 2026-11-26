#!/bin/bash
# ★ 11/20 13:10 Pod: 共有版の基準 pbs の後に、網の差し替えを 1 つずつ通しで比べる(全重ねの 2 条件を先に)。印 PQ3_DONE
#   k8b = 種類の網 kind8b / y3 = 本の向き yaw3 + フライパン fpn5(全重ねの画を足して学習し直した版。モカは伸びなかったので元のまま)
cd /root/sim || exit 1
until grep -q "PQ_DONE pbs" pq_pbs.out 2>/dev/null; do sleep 30; done
bash pq2.sh k8b work/t3sub_s6q_ft23b_k8b 9360 c951 u951 > pq_k8b.out 2>&1
bash pq2.sh y3 work/t3sub_s6q_ft23b_y3 9380 c951 u951 > pq_y3.out 2>&1
bash pq2.sh pbs work/t3sub_s6q_ft23b 9340 u951 > pq_pbs_u.out 2>&1
bash pq2.sh k8b work/t3sub_s6q_ft23b_k8b 9360 ccl ucl >> pq_k8b.out 2>&1
bash pq2.sh y3 work/t3sub_s6q_ft23b_y3 9380 ccl ucl >> pq_y3.out 2>&1
echo PQ3_DONE > pq3_done
