#!/bin/zsh
# 10/18 ユーザーの指示: gvP1 + 速い区間だけ 1.2 倍(PARC_SPD_SCALE)。全区間 1.15 倍の gvf15 は衝突増で T1 33→30・step −12%
cd ~/dev/PARC2026_pre
until grep -q TE_Q34_DONE work/logs/te_q34.out; do sleep 60; done
zsh work/te_full.sh gvP6 PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100 PARC_SPD_SCALE=0.4,0.75,1.2
echo TE_Q35_DONE
