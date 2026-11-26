#!/bin/zsh
# ★ 11/19 13:20 全重ねの残り(s6_3 29/60・回し直し 28、入替 1)の切り分け: ノイズを 画像だけ / 画像以外(proprio)だけ にして s6 を回す。
#   根拠: マグ 3 個の場面は最初の掴む点のずれが 1cm 前後なのに持ち上がらない(素 14/14 → 全重ね 2/14)= 点の後ろ(補正器・頭・状態)で落ちている。
#   相手は s6_3 29(両方のノイズ)。視点・見た目・init・種は同じ。印 NSPLIT_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until ( set -o noclobber; echo "nsplit $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
n=0; for m in image nonimage; do P=(); for k in 0 1; do
  PARC_T3_NOISE_ONLY=$m XENV="T3_CAMNET=1" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6_${m}_$k work/t3sub_s6 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8971+n+k)) > $S/fxh/s6_${m}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) s6_$m: $(grep -ah '合計' $S/fxh/s6_${m}_?.out | tr '\n' ' ')"; n=$((n+2)); sleep 20; done
echo NSPLIT_DONE
