#!/bin/zsh
# ★ 11/17 ft20v + 視点の網で 5 条件の表の残り: 見た目だけ(今 32/60)・ノイズだけ(今 24/60)・3 種重ね(同じ 30 課題。今の提出も測る)。出力 e2eq_f20b.out、印 F20B_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite; H=work/t3sub_h; C="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951"
while ps -axo command | grep -q "[f]t20.sh"; do sleep 30; done
until ( set -o noclobber; echo "f20b $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="$2" VIS_ONLY="$4" EXTRA="$C" $S/e2eqx.sh $1_$k $5 work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; }
run f20_b "T3_CAMNET=1" 8817 bg $H; run f20_n "T3_CAMNET=1" 8819 noise $H
unset VIS_ONLY
run3() { P=(); for k in 0 1; do XENV="$2" EXTRA="$C" $S/e2eqx.sh $1_$k $4 work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; }
run3 f20_3 "T3_CAMNET=1" 8821 $H; run3 g_3 "" 8823 work/t3sub_g
echo "$(date +%H:%M) F20B_DONE"
