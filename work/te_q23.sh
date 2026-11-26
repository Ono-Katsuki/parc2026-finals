#!/bin/zsh
until grep -q TE_Q22_DONE /tmp/te_q22.out; do sleep 60; done
zsh /tmp/te_full.sh gvre PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_K8_ROT_EMA=0.5
zsh /tmp/te_full.sh gvf15 PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_ACT_SCALE=1.15
zsh /tmp/te_full.sh w4g PARC_TE_K=1 PARC_TE_M=0.01 PARC_ROT_EMA=0.5 PARC_TE_WIN=4 PARC_TE_GNEW=1
echo TE_Q23_DONE
