#!/bin/zsh
# 11/15 夜 LFR .08 + LFRO 1 を既定にした確認: 環境変数なしで公式 2 マグ × 10(聞き直しあり)→ 聞き直しなし(T3_REQ=0 = 重みを入れない提出の形)で公式 4 課題 × 10
cd ~/dev/PARC2026_pre; S=work/t3lite; F=$HOME/dev/PARC2026_final/compe/t3/assets
$S/e2eq.sh two_dflt work/t3sub_g work/t3sub/two1 $F/init_files/libero_t3 10 8821 > $S/fxh/two_dflt.out 2>&1 < /dev/null; tail -2 $S/fxh/two_dflt.out | head -1; sleep 20
XENV="T3_REQ=0" $S/e2eqx.sh off_noreq work/t3sub_g $F/bddl_files/libero_t3 $F/init_files/libero_t3 10 8822 > $S/fxh/off_noreq.out 2>&1 < /dev/null; tail -2 $S/fxh/off_noreq.out | head -1
echo "$(date +%H:%M) DFLT_DONE"
