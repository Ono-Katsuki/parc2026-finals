#!/bin/zsh
# ★ 11/20 04:40 xl2.sh の 3 本を、全重ねの画の生成(c7_ho・c7_all、pid は引数)が済んでから回す。
#   根拠: 生成 4 本と 2 シャードの通しを重ねると swap が 16GB まで増え、通しは 1 課題 3 分(単独 1.5 分)・生成も 3 本で 80 枚/分に落ちた → 生成(Pod の学習の入口)を先に通す。通しは Pod の学習中に回す。
#   uh_all951 = u40h 全重ね(相手 xl_u951 10/80)、uh_cl = u40h 摂動なし(相手 26/80)、xl_c952 = 「終わり」の枝の学習用。印 XL3_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6dx
for p in "$@"; do while kill -0 $p 2>/dev/null; do sleep 15; done; done
echo "$(date +%H:%M) 生成の終わり: c7_ho $(ls $S/c7_ho | grep -c npz) 枚・c7_all $(ls $S/c7_all | grep -c npz) 枚(課題 $(ls $S/c7_all | grep -c '\.ok'))・印 $(grep -ac CAMGEN7_DONE $S/c7_all_?.log | tr '\n' ' ')"
until ( set -o noclobber; echo "xl3 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <追加の引数> <ポート>
  P=(); for k in 0 1; do rm -f $S/xl/$1_$k.xlog $S/xl/$1_$k.xlog.ans; PARC_T3_GT_DUMP=$S/xl/$1_gt PARC_T3_GDUMP=$S/xl/$1_$k XENV="T3_NOFIRE=1 T3_XLOG=$PWD/$S/xl/$1_$k.xlog" VIS_ONLY="" EXTRA="$B $4" $S/e2eqx.sh $1_$k $D $2_$k $3 2 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run uh_all951 work/t3sub/g17_u40 work/t3_u55_init_h "--cond-hard --cond-seed 951" 9097
run uh_cl work/t3sub/g17_u40 work/t3_u55_init_h "" 9093
run xl_c952 work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 952" 9095
echo XL3_DONE
