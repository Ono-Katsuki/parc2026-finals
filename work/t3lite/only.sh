#!/bin/zsh
# ★ 11/19 15:30 s6 の全重ね 29/60 の残りがどの摂動か: 摂動を 1 種類だけ残して回す(VIS_ONLY = view / bg / noise。乱数の引きは全重ねと同じ = 対になる)。
#   根拠: 60 本の動画の最初のコマで 正面のぼけ具合 と成功は無関係(ぼけ強 9/20・中 13/20・鮮明 7/20)。ノイズ σ も無関係(13:20)。印 ONLY_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until ( set -o noclobber; echo "only $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
n=0; for m in view bg noise; do P=(); for k in 0 1; do
  XENV="T3_CAMNET=1" VIS_ONLY=$m EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6_only${m}_$k work/t3sub_s6 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8991+n+k)) > $S/fxh/s6_only${m}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) s6_only$m: $(grep -ah '合計' $S/fxh/s6_only${m}_?.out | tr '\n' ' ')"; n=$((n+2)); sleep 20; done
echo ONLY_DONE
