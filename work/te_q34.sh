#!/bin/zsh
# 10/18 速さで強さを変える GROOVE(PARC_GV_SPD): 強くならす(μ0.01)と物の近くの細かい修正まで消えて衝突が増えた(gvP2 18・gvP3 19)
#   → 空中の速い移動だけ強く、遅い操作は gvP1 と同じ μ0.03。速さの分位(telog/ttalog 8,483 チャンク): 25% 0.335・50% 0.574・75% 0.802
cd ~/dev/PARC2026_pre
until grep -q TE_Q33_DONE work/logs/te_q33.out; do sleep 60; done
zsh work/te_full.sh gvP5 PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100 PARC_GV_SPD=0.4,0.75,0.01
echo TE_Q34_DONE
