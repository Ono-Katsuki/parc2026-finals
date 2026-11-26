#!/bin/zsh
until grep -q TE_Q18_DONE /tmp/te_q18.out; do sleep 60; done
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh ttaSSr PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ROT_KEEP=1 PARC_TTA=0.9,0.86,0.94'
echo TE_Q19_DONE
