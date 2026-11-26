#!/bin/zsh
# ★ 11/16 素の条件で 60 → 52 に下がった原因の切り分け: (r) 視点の網なし + ft19v(掴む・置く) (s) 視点の網あり + 今の Qwen。出力 e2eq_cy.out、印 CY_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite
while ps -axo command | grep -q "[e]2eq_cx.sh"; do sleep 30; done
until ( set -o noclobber; echo "e2eqcy $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="$2" $S/e2eqx.sh $1_$k $4 work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; }
run cy_r "" 8809 work/t3sub_h; run cy_s "T3_CAMNET=1" 8811 work/t3sub_g
echo "$(date +%H:%M) CY_DONE"
