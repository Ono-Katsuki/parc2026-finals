#!/usr/bin/env zsh
# ★ 11/17 夕 t3sub_k(作り直した視点の網 cam_net3)で残りの条件: 見た目(bg)・ノイズ・全重ね(旧網 43/28/17、A 32/24/2)。直列・印 D9J_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy; K=work/t3sub_k
until ( set -o noclobber; echo "d9j $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="T3_CAMNET=1" VIS_ONLY="$3" EXTRA="$4" $ST/e2eqx.sh $1_$k $K work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($2+k)) > $ST/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $ST/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
C="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951"
run k_b 8861 bg "$C"; run k_n 8863 noise "$C"; run k_3 8865 "" "$C"
echo "$(date +%H:%M) D9J_DONE"
