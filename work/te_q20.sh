#!/bin/zsh
until grep -q TE_Q19_DONE /tmp/te_q19.out; do sleep 60; done
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh rs3 PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_ROT_SOFT=0.03'
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh tta5 PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_TTA=0.9,0.86,0.94,0.88,0.92'
echo TE_Q20_DONE
