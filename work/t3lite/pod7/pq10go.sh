#!/bin/bash
# ★ 11/20 pq9go.sh の差し替え(親だけ pid で止めた後に起動。走っている khy c951/u951 の塊はそのまま終わらせる)
# 順: 高さを最初の点に収める khz(khy と対)→ 置く点の中央値 pj(pbs と対)→ 候補 khy の摂動なし(壊れていないかだけ)
cd /root/sim || exit 1
until grep -q "PQ_DONE khy" pq_khy.out 2>/dev/null; do sleep 30; done
bash pq2.sh khz work/t3sub_s6q_ft23b_khz 9540 c951 u951 > pq_khz.out 2>&1
bash pq2.sh pj work/t3sub_s6q_ft23b_pj 9520 c951 u951 > pq_pj.out 2>&1
bash pq2.sh khy work/t3sub_s6q_ft23b_khy 9500 ucl ccl >> pq_khy.out 2>&1
echo PQ10_DONE > pq10_done
