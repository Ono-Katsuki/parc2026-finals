#!/bin/zsh
# 11/15 夜 既定(LFR .08 + LFRO 1・聞き直しあり)で公式 4 課題 × 10。聞き直しなし 28/40 と並べる
cd ~/dev/PARC2026_pre; S=work/t3lite; F=$HOME/dev/PARC2026_final/compe/t3/assets
$S/e2eqx.sh off_rq2 work/t3sub_g $F/bddl_files/libero_t3 $F/init_files/libero_t3 10 8823 > $S/fxh/off_rq2.out 2>&1 < /dev/null; tail -2 $S/fxh/off_rq2.out | head -1
echo "$(date +%H:%M) OFFRQ_DONE"
