#!/bin/zsh
# ★ 11/04 重みの直接編集(Weight-Space Programming の型、ユーザーの指示)。
#   q25goal の頭は判断の約 3 割を指示文に頼り、目標の位置は 3〜4% → 1 層目の指示文の列を弱め・目標の列を強める。上限の試しの条件(PARC_ORACLE_GOAL=1)で
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy; while [ -f $L ]; do sleep 60; done; echo "t3lite queue8 $$" > $L
caffeinate -i env PARC_ORACLE_GOAL=1 zsh -c "
zsh work/t3lite/trial2.sh q25goalOR_t0 feats.pt '' '' '--w-text 0' q25goal
zsh work/t3lite/trial2.sh q25goalOR_t05 feats.pt '' '' '--w-text 0.5' q25goal
zsh work/t3lite/trial2.sh q25goalOR_t0g3 feats.pt '' '' '--w-text 0 --w-goal 3' q25goal
"
rm -f $L; echo QUEUE8_DONE
