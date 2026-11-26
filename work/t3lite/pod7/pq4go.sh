#!/bin/bash
# ★ 11/20 13:30 pq3go.sh の順番の入れ替え(切り出し版の向きの網 yc を先に)。pq3go.sh の親だけ止めてから起動する(走っている k8b の c951/u951 はそのまま終わらせる)。
#   usage: nohup bash /root/sim/pq4go.sh > /root/sim/pq4go.out 2>&1 &    印 /root/sim/pq4_done
cd /root/sim || exit 1
until grep -q "PQ_DONE k8b" pq_k8b.out 2>/dev/null; do sleep 30; done
bash pq2.sh yc work/t3sub_s6q_ft23b_yc 9400 c951 u951 > pq_yc.out 2>&1
bash pq2.sh pbs work/t3sub_s6q_ft23b 9340 u951 > pq_pbs_u.out 2>&1
bash pq2.sh y3 work/t3sub_s6q_ft23b_y3 9380 c951 u951 > pq_y3.out 2>&1
bash pq2.sh yc work/t3sub_s6q_ft23b_yc 9400 ccl ucl >> pq_yc.out 2>&1
bash pq2.sh k8b work/t3sub_s6q_ft23b_k8b 9360 ccl ucl >> pq_k8b.out 2>&1
echo PQ4_DONE > pq4_done
