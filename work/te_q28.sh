#!/bin/zsh
until grep -q T3GV_DONE /tmp/t3_gv.out; do sleep 60; done
zsh /tmp/te_full.sh gvSSz PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ZDESC_RAW=1
zsh /tmp/te_full.sh ttaSSz PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ZDESC_RAW=1 PARC_GV_ROT_KEEP=1 PARC_TTA=0.9,0.86,0.94
zsh /tmp/te_full.sh tern PARC_TE_K=1 PARC_TE_M=0.01 PARC_ROT_EMA=0 PARC_TE_RNEW=1
echo TE_Q28_DONE
