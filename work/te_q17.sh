#!/bin/zsh
until grep -q TE_Q16_DONE /tmp/te_q16.out; do sleep 60; done
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh tta3 PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_TTA=0.9,0.86,0.94'
echo TE_Q17_DONE
