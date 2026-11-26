#!/bin/zsh
until grep -q TE_Q26_DONE /tmp/te_q26.out; do sleep 60; done
zsh /tmp/te_full.sh cf2 PARC_TE_K=1 PARC_TE_M=0.01 PARC_ROT_EMA=0.5 PARC_TE_CF=0.2
echo TE_Q27_DONE
