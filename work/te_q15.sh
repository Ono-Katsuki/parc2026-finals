#!/bin/zsh
source <(sed -n '1,16p' /tmp/te_ab2.sh | grep -v '^#!')
E=(PARC_TE_K=1 PARC_TE_M=0.01 PARC_ROT_EMA=0 PARC_TE_RNEW=1 PARC_TE_GNEW=1 PARC_TE_PHASE=1 PARC_PH_POST=15)
TF=/tmp/flip_t1b.txt run f1rn $E
TF=/tmp/flip_t2.txt run f2rn $E
echo FLIP_DONE
zsh /tmp/te_full.sh rn $E
echo TE_Q15_DONE
