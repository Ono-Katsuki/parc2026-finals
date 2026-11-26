#!/bin/bash
# ★ 11/20 16:05 pq10go.sh の差し替え(親だけ pid で止めた後に起動。走っている khz c951/u951 の塊はそのまま終わらせる)
# 高さ版 khz が cs60 全重ねで khy 38 → 44(得 8 失 2)→ 置く Jev は pbs との対をやめ、khz の上に重ねた kzp を khz と対にする。その後 khz の摂動なし(壊れていないかだけ)
cd /root/sim || exit 1
until grep -q "PQ_DONE khz" pq_khz.out 2>/dev/null; do sleep 30; done
bash pq2.sh kzp work/t3sub_s6q_ft23b_kzp 9560 c951 u951 > pq_kzp.out 2>&1
bash pq2.sh khz work/t3sub_s6q_ft23b_khz 9540 ucl ccl >> pq_khz.out 2>&1
echo PQ11_DONE > pq11_done
