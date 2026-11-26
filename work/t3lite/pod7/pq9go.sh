#!/bin/bash
# ★ 11/20 15:15 pq8go.sh の残りを削った版(pq8go の親を止めてから起動。走っている ycb u951/ucl はそのまま終わらせる)。
#   残すのは候補の採否に要るものだけ: khy(kh + 切り出し版の向きの網)全重ね → khy 摂動なし → kh 摂動なし → pj(置く点の中央値・測定専用)全重ね。
#   削ったもの: ycb c951/ccl(khy と kh の対で読める)・kn(上限・kh が効いたので不要)・c7・y3。
#   usage: nohup bash /root/sim/pq9go.sh > /root/sim/pq9go.out 2>&1 &    印 /root/sim/pq9_done
cd /root/sim || exit 1
until grep -q "PQ_DONE ycb" pq_ycb.out 2>/dev/null; do sleep 30; done
bash pq2.sh khy work/t3sub_s6q_ft23b_khy 9500 c951 u951 > pq_khy.out 2>&1
bash pq2.sh khy work/t3sub_s6q_ft23b_khy 9500 ucl ccl >> pq_khy.out 2>&1
bash pq2.sh kh work/t3sub_s6q_ft23b_kh 9480 ucl ccl >> pq_kh.out 2>&1
bash pq2.sh pj work/t3sub_s6q_ft23b_pj 9520 c951 u951 > pq_pj.out 2>&1
echo PQ9_DONE > pq9_done
