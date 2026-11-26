#!/bin/zsh
# 11/15 通しの揺れの測定: 同じ設定(既定)で什器 24 本を 2 回。lf を使わない什器でも LFRO 版で 2 本入れ替わった = 通し自体が再現していない疑い
cd ~/dev/PARC2026_pre; S=work/t3lite; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "e2eqnz $$" > $L ) 2>/dev/null; do sleep 20; done
export EXTRA="--meta work/t3_train/BENCH.json"; pt=8801
for r in 1 2; do for k in 0 1; do $S/e2eq.sh nz${r}_fx_$k work/t3sub_g work/t3sub/g17_fx_$k work/t3_fx_init 2 $pt > $S/fxh/nz${r}_fx_$k.out 2>&1 < /dev/null; pt=$((pt+1)); sleep 10; done; done
rm -f $L; echo "$(date +%H:%M) NZ_DONE"
