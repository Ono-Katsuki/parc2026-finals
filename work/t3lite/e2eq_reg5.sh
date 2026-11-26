#!/bin/zsh
# 11/15 聞き直し入り t3sub_g の退行確認(通し・2 分割並走): u40 → gtrh → 什器。g17 の同じ分割と対で比べる。印 REG_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite
until ( set -o noclobber; echo "e2eqreg $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
for st in "u40 work/t3_u55_init" "gh work/t3_gtr_init_h" "fx work/t3_fx_init"; do a=(${=st}); P=()
  for k in 0 1; do EXTRA="--meta work/t3_train/BENCH.json" $S/e2eqx.sh ${PFX}_${a[1]}_$k work/t3sub_g work/t3sub/g17_${a[1]}_$k ${a[2]} 2 $((8795+k)) > $S/fxh/${PFX}_${a[1]}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done; sleep 20
  echo "$(date +%H:%M) ${a[1]}: $(grep -ah '合計' $S/fxh/${PFX}_${a[1]}_?.out | tr '\n' ' ')"
done
echo "$(date +%H:%M) REG_DONE"
