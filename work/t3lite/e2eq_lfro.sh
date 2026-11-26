#!/bin/zsh
# 11/15 LFR .08 + LFRO 1: 公式 2 マグ × 10 → u40 → gtrh → 什器(e2eq_reg5.sh)
cd ~/dev/PARC2026_pre; S=work/t3lite; F=$HOME/dev/PARC2026_final/compe/t3/assets; export XENV="T3_LFR=.08 T3_LFRO=1"
$S/e2eqx.sh two_lfro work/t3sub_g work/t3sub/two1 $F/init_files/libero_t3 10 8793 > $S/fxh/two_lfro.out 2>&1 < /dev/null
tail -2 $S/fxh/two_lfro.out | head -1; sleep 20
PFX=lfro $S/e2eq_reg5.sh
