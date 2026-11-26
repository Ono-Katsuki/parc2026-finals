#!/bin/zsh
# ★ 11/17 dref9v(視点つきで学習し直した遠目の補正器)+ ft20v の続き: 素で視点の網なし(素の −6 が網か補正器かの切り分け)→ 見た目だけ・ノイズだけ・3 種重ね(網あり)。印 D9B_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy; I=work/t3sub_i
until ( set -o noclobber; echo "d9b $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="$2" VIS_ONLY="$4" EXTRA="$5" $ST/e2eqx.sh $1_$k $I work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $ST/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $ST/fxh/$1_?.out | tr '\n' ' ')"; }
C="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951"
run d9_r0 "" 8831 "" ""; run d9_b "T3_CAMNET=1" 8833 bg "$C"; run d9_n "T3_CAMNET=1" 8835 noise "$C"; run d9_3 "T3_CAMNET=1" 8837 "" "$C"
echo "$(date +%H:%M) D9B_DONE"
