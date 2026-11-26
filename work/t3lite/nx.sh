#!/bin/zsh
# ★ 11/20 05:15 xl3.sh の差し替え(xl3 は待機中に止めた・鍵は持っていなかった)。全重ねの画の生成(pid は引数)が済んでから、Mac の通しを 1 本ずつ:
#   (1) s6e_all  = 門つきの「終わり」の枝(head_d5D・work/t3sub_s6e)を cs60 全重ね 種 951 で。相手: 聞き直しなし 32/60・fit3 の枝 28/60(1 勝 5 敗)
#   (2) s6e_off  = 公式 4 課題 × init 10 素。相手: fit3 の枝 39/40(2 マグ 10/10)
#   (3) uh_all951 = u40h 全重ね(s6dx・聞き直しなし。相手 xl_u951 10/80)(4) uh_cl = u40h 素(相手 26/80)= Qwen の学習し直しの物差しの基準
#   (5) s6e_off3 = 公式 4 課題 × init 10 全重ね 種 951(2 つ運ぶ課題が摂動の下で取れるか)(6) xl_c952 = 枝の学習用の記録
#   印 NX_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; F=$HOME/dev/PARC2026_final/compe/t3/assets
for p in "$@"; do while kill -0 $p 2>/dev/null; do sleep 15; done; done
echo "$(date +%H:%M) 生成の終わり: c7_ho $(ls $S/c7_ho | grep -c npz) 枚・c7_all $(ls $S/c7_all | grep -c npz) 枚(課題 $(ls $S/c7_all | grep -c '\.ok'))・印 $(grep -ac CAMGEN7_DONE $S/c7_all_?.log | tr '\n' ' ')"
until ( set -o noclobber; echo "nx $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <SUB> <課題の前置き> <init> <EXTRA> <ポート> <試行数> <XENV>
  P=(); for k in 0 1; do XENV="${8//@K/$k}" VIS_ONLY="" EXTRA="$5" $S/e2eqx.sh $1_$k $2 $3_$k $4 $7 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
xl() {    # xl <名前> <課題の前置き> <init> <追加の引数> <ポート>  (s6dx・聞き直しなし・記録つき)
  for k in 0 1; do rm -f $S/xl/$1_$k.xlog $S/xl/$1_$k.xlog.ans; done
  P=(); for k in 0 1; do PARC_T3_GT_DUMP=$S/xl/$1_gt PARC_T3_GDUMP=$S/xl/$1_$k XENV="T3_NOFIRE=1 T3_XLOG=$PWD/$S/xl/$1_$k.xlog" VIS_ONLY="" EXTRA="$B $4" $S/e2eqx.sh $1_$k work/t3sub_s6dx $2_$k $3 2 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
for k in 0 1; do rm -f $S/fxh/s6e_all_$k.dbg $S/fxh/s6e_off_$k.dbg $S/fxh/s6e_off3_$k.dbg; done
run s6e_all work/t3sub_s6e work/t3sub/cs work/t3_gtr_init_h "$B --cond-hard --cond-seed 951" 9101 2 "T3_DBG=$PWD/$S/fxh/s6e_all_@K.dbg"
run s6e_off work/t3sub_s6e work/t3sub/offb $F/init_files/libero_t3 "" 9103 10 "T3_DBG=$PWD/$S/fxh/s6e_off_@K.dbg"
xl uh_all951 work/t3sub/g17_u40 work/t3_u55_init_h "--cond-hard --cond-seed 951" 9097
xl uh_cl work/t3sub/g17_u40 work/t3_u55_init_h "" 9093
run s6e_off3 work/t3sub_s6e work/t3sub/offb $F/init_files/libero_t3 "--cond-hard --cond-seed 951" 9105 10 "T3_DBG=$PWD/$S/fxh/s6e_off3_@K.dbg"
xl xl_c952 work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 952" 9095
echo NX_DONE
