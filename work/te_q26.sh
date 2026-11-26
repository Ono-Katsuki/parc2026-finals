#!/bin/zsh
until grep -q TE_Q25_DONE /tmp/te_q25.out; do sleep 60; done
rm -f /tmp/ens_dlog.txt
zsh /tmp/te_full.sh gvens PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_ENS_DIR=$HOME/dev/PARC2026_pre/work/adapters_sub/adapters/r2t1sel_pod/ckpt_18000 PARC_ENS_DLOG=/tmp/ens_dlog.txt
echo TE_Q26_DONE
