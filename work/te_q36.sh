#!/bin/zsh
# 10/18 14:19 Mac 再起動で te_q33(gvP4_t2b 開始直後)・te_q34(gvP5)・te_q35(gvP6)が止まった → 残りを直列で再開
source <(sed -n '1,16p' $HOME/dev/PARC2026_pre/work/te_cfg/te_ab2.sh | grep -v '^#!')
TF=$HOME/dev/PARC2026_pre/work/te_cfg/te_tasks_t2b.txt run gvP4_t2b PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.3 PARC_GV_ENDPIN=100
zsh work/te_full.sh gvP5 PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100 PARC_GV_SPD=0.4,0.75,0.01
zsh work/te_full.sh gvP6 PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100 PARC_SPD_SCALE=0.4,0.75,1.2
echo TE_Q36_DONE
