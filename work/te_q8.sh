#!/bin/zsh
until grep -q TE_AB7_DONE /tmp/te_ab7.out; do sleep 30; done
zsh /tmp/te_full.sh m3 PARC_TE_K=1 PARC_TE_M=-0.3 PARC_ROT_EMA=0.5
zsh /tmp/te_full.sh w4 PARC_TE_K=1 PARC_TE_M=0.01 PARC_TE_WIN=4 PARC_ROT_EMA=0.5
zsh /tmp/te_full.sh m1 PARC_TE_K=1 PARC_TE_M=-0.1 PARC_ROT_EMA=0.5
zsh /tmp/te_full.sh m10 PARC_TE_K=1 PARC_TE_M=-1.0 PARC_ROT_EMA=0.5
echo TE_Q8_DONE
