#!/bin/bash
# 基準 pb の u951(共有なし)と画づくりの終わりを待って、共有つきの基準 pbs を 2 条件並走で: c951(共有なしの pb_c951 と同じ本が成功するか = 共有の確かめ + Pod の揺れの底)‖ ccl → ucl ‖ off951
until grep -q PODRUN_DONE /root/sim/out/pb_u951_0.out && grep -q PODRUN_DONE /root/sim/out/pb_u951_1.out && grep -q YG_DONE /root/sim/yg.out; do sleep 20; done
echo "$(date +%H:%M) pb_u951: $(grep -ah '合計' /root/sim/out/pb_u951_?.out | tr '\n' ' ')" >> /root/sim/pq_pb.out
exec bash /root/sim/pq2.sh pbs work/t3sub_s6q_ft23b 9340 c951 ccl ucl off951
