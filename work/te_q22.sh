#!/bin/zsh
source <(sed -n '1,16p' /tmp/te_ab2.sh | grep -v '^#!')
export PARC_REC_JOINT=1
TF=/tmp/te_tasks.txt run tej PARC_TE_K=1 PARC_TE_M=0.01 PARC_ROT_EMA=0.5
TF=/tmp/te_tasks_t2.txt run tej_t2 PARC_TE_K=1 PARC_TE_M=0.01 PARC_ROT_EMA=0.5
echo TE_Q22_DONE
