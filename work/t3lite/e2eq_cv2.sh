#!/bin/zsh
# 11/16 cv_b の片方(cs_1)のやり直し(サーバが立たず空振り)。印 CV2_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite
while ps -axo command | grep -q "[q]view19b.sh"; do sleep 30; done
until ( set -o noclobber; echo "e2eqcv2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
XENV="T3_CAMNET=1" VIS_ONLY=view EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh cv_b_1 work/t3sub_h work/t3sub/cs_1 work/t3_gtr_init_h 2 8797 > $S/fxh/cv_b_1.out 2>&1 < /dev/null
echo "$(date +%H:%M) cv_b_1: $(grep -ah '合計' $S/fxh/cv_b_1.out | tr '\n' ' ')"; echo "$(date +%H:%M) CV2_DONE"
