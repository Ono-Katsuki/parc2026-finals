#!/bin/zsh
# ★ 11/03 T1 の採用判定の基準: r3t1ms 14k(zip 73f0344e、work/r3t1ms4/base に展開済み)を Mac の memG(T1 の 400 課題、r3t1m_select.py で作り直し)で。
#   t3lite の列が終わってから(ロック)。T1 の照明は Mac で一部が真っ黒に描かれる → 対の比べ(同じ機械)なので両方に同じ影響
cd ~/dev/PARC2026_pre
until grep -q QUEUE5_DONE work/t3lite/queue5.log 2>/dev/null; do sleep 60; done
L=work/t2eval/.mac_busy; while [ -f $L ]; do sleep 60; done
echo "t1base $$" > $L
POL=work/r3t1ms4/base   # zip の model_weights/policy をそのまま展開済み(model.safetensors 直下)
MEMG_TASKS=work/t2eval/r3t1m_memE.txt caffeinate -i zsh work/t2eval/mac_memg.sh r3t1msc14000_t1 $POL
rm -f $L; echo T1BASE_DONE
