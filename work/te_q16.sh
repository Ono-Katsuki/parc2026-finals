#!/bin/zsh
export PARC_REC_JOINT=1
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh bj PARC_TE_K=0'
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh gvj PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15'
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh gc10 PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_D2CLIP=0.1'
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh gvS PARC_GROOVE=1 PARC_GV_MU=0.1 PARC_GV_EPS=0.3'
zsh -c 'export PARC_REC_JOINT=1; zsh /tmp/te_full.sh gvSS PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5'
echo TE_Q16_DONE
