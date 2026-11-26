#!/bin/zsh
# 10/17 終点固定 GROOVE(PARC_GV_ENDPIN): 強めると元の計画から離れて戻す動きが増えた(gvX・gvY)→ 8 step の合計移動だけ元に固定して途中だけならす
cd ~/dev/PARC2026_pre
until grep -q TE_Q31_DONE work/logs/te_q31.out; do sleep 60; done
zsh work/te_full.sh gvP1 PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100
zsh work/te_full.sh gvP2 PARC_GROOVE=1 PARC_GV_MU=0.01 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100
echo TE_Q32_DONE
