#!/bin/zsh
# 12:10 w2 の通しで起動し損ねた分割(gh_0・fx_1: サーバが立たず接続拒否)だけを順に測り直す
cd ~/dev/PARC2026_pre; S=work/t3lite; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "e2eqfill $$" > $L ) 2>/dev/null; do sleep 20; done
export XENV="T3_WM=2" EXTRA="--meta work/t3_train/BENCH.json"
$S/e2eqx.sh w2_gh_0 work/t3sub_g work/t3sub/g17_gh_0 work/t3_gtr_init_h 2 8797 > $S/fxh/w2_gh_0.out 2>&1 < /dev/null
$S/e2eqx.sh w2_fx_1 work/t3sub_g work/t3sub/g17_fx_1 work/t3_fx_init 2 8798 > $S/fxh/w2_fx_1.out 2>&1 < /dev/null
rm -f $L; echo "$(date +%H:%M) FILL_DONE"
