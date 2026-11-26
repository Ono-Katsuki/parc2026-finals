#!/bin/bash
# ★ 11/20 14:02 pq4go.sh の残りの入れ替え(k8b は 2 条件とも負け = 外す。視点の網 cam_net7 の差し替え c7 を足す)。pq4go.sh の親だけ止めてから起動(走っている yc の c951/u951 はそのまま終わらせる)。
#   usage: nohup bash /root/sim/pq5go.sh > /root/sim/pq5go.out 2>&1 &    印 /root/sim/pq5_done
cd /root/sim || exit 1
until grep -q "PQ_DONE yc" pq_yc.out 2>/dev/null; do sleep 30; done
bash pq2.sh pbs work/t3sub_s6q_ft23b 9340 u951 > pq_pbs_u.out 2>&1
bash pq2.sh c7 work/t3sub_s6q_ft23b_c7 9420 c951 u951 > pq_c7.out 2>&1
bash pq2.sh y3 work/t3sub_s6q_ft23b_y3 9380 c951 u951 > pq_y3.out 2>&1
echo PQ5_DONE > pq5_done
