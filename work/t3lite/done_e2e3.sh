#!/bin/zsh
# ★ 11/20 学んだ「終わり」の出力のサーバ(work/t3sub_s6d)を全重ね(視点+ぼけ+見た目・種 951)で。相手は聞き直しなしの s6k_all 32/60・s6k_u40_3 9/80。
#   見るもの: 摂動の下で「終わり」が誤って立って 1 つ運ぶ課題を壊していないか(対の得失)。印 DONEE2E3_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6d
until ( set -o noclobber; echo "done_e2e3 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  P=(); for k in 0 1; do XENV="T3_DBG=$PWD/$S/fxh/$1_$k.dbg" VIS_ONLY="" EXTRA="$4" $S/e2eqx.sh $1_$k $D $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run s6d_all work/t3sub/cs work/t3_gtr_init_h "$B --cond-hard --cond-seed 951" 9083 2
run s6d_u40_3 work/t3sub/g17_u40 work/t3_u55_init "$B --cond-hard --cond-seed 951" 9085 2
echo DONEE2E3_DONE
