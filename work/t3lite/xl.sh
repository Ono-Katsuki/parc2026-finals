#!/bin/zsh
# ★ 11/20 「終わり」の枝の直し用の記録集め: 全重ね(視点+ぼけ+見た目)で、聞き直しを止めた s6d(測定専用の写し work/t3sub_s6dx・T3_NOFIRE)を回し、
#   頭の入力 x(サーバ T3_XLOG)と step ごとの本当の状態(評価 PARC_T3_GDUMP)を残す。聞き直さないので x の列は枝に依らない → どの枝でも同じ記録で誤発火を数えられる。
#   最初の画面と本当の位置(PARC_T3_GT_DUMP → xl/<名前>_gt)も残す = 通しと同じ条件の点の物差し。
#   種 951 = 物差し(成功数は s6k_all 32・s6k_u40_3 9 と揃うはず)、種 952 = 学習用。印 XL_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6dx
until grep -q "PFIX_DONE" $S/pfix.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "xl $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <種> <ポート>
  P=(); for k in 0 1; do rm -f $S/xl/$1_$k.xlog $S/xl/$1_$k.xlog.ans; PARC_T3_GT_DUMP=$S/xl/$1_gt PARC_T3_GDUMP=$S/xl/$1_$k XENV="T3_NOFIRE=1 T3_XLOG=$PWD/$S/xl/$1_$k.xlog" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed $4" $S/e2eqx.sh $1_$k $D $2_$k $3 2 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run xl_u951 work/t3sub/g17_u40 work/t3_u55_init 951 9097
run xl_c951 work/t3sub/cs work/t3_gtr_init_h 951 9091
run xl_u952 work/t3sub/g17_u40 work/t3_u55_init 952 9093
run xl_c952 work/t3sub/cs work/t3_gtr_init_h 952 9095
echo XL_DONE
