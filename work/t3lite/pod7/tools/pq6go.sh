#!/bin/bash
# ★ 11/20 14:17 pq5go.sh の後ろ。切り出し版の向きの網のうちモカを外した版 ycb(本・フライパンだけ。yc はモカで 1 本落とした)と、摂動なしの確認。
#   usage: nohup bash /root/sim/pq6go.sh > /root/sim/pq6go.out 2>&1 &    印 /root/sim/pq6_done
cd /root/sim || exit 1
until [ -f pq5_done ]; do sleep 30; done
bash pq2.sh ycb work/t3sub_s6q_ft23b_ycb 9440 u951 ucl > pq_ycb.out 2>&1
bash pq2.sh ycb work/t3sub_s6q_ft23b_ycb 9440 c951 ccl >> pq_ycb.out 2>&1
echo PQ6_DONE > pq6_done
