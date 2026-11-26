#!/bin/zsh
# ★ 11/20 09:15 Jev 化 2 の通し: 置く点を「生成 + 隠れ状態を読む頭 2 つ(層 14・18)の中央」で決める写し(work/t3sub_s6q_ft23bj = s6q_ft23b + model_weights/jev_place.pt)を、ft23b だけの回と対で比べる。
#   きっかけ: sim なしの確かめ(jev8_mix.py)で置く点の 8px 超が c7_ho 110→59・gt_view_ho 12→6・通しの最初の画 c951 6→2・u951 8→5(摂動なしは 0→0)。
#   順: cs60 全重ね 種 951(相手 qft23b_c951 32)→ u40h 全重ね(qft23b_u951 17)→ cs60 素(qft23b_ccl 56)→ u40h 素(qft23b_ucl 24)。印 NZ_DONE
#   usage: nz.sh <写しの名(ft23bj)> [段 ...]   段を省くと c951 u951 ccl ucl
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; n=$1; shift; X=work/t3sub_s6q_$n; [ -d $X ] || { echo "★ 写しが無い $X"; exit 1; }
ST=("$@"); [ ${#ST} -eq 0 ] && ST=(c951 u951 ccl ucl)
until ( set -o noclobber; echo "nz $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
xl() {    # xl <名前> <SUB> <課題の前置き> <init> <追加の引数> <ポート>  (聞き直しなし・記録つき)
  for k in 0 1; do rm -f $S/xl/$1_$k.xlog $S/xl/$1_$k.xlog.ans; done
  P=(); for k in 0 1; do PARC_T3_GT_DUMP=$S/xl/$1_gt PARC_T3_GDUMP=$S/xl/$1_$k XENV="T3_NOFIRE=1 T3_XLOG=$PWD/$S/xl/$1_$k.xlog" VIS_ONLY="" EXTRA="$B $5" $S/e2eqx.sh $1_$k $2 $3_$k $4 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
for st in $ST; do
  case $st in
    c951) xl q${n}_c951 $X work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 951" 9121 ;;
    u951) xl q${n}_u951 $X work/t3sub/g17_u40 work/t3_u55_init_h "--cond-hard --cond-seed 951" 9123 ;;
    ccl) xl q${n}_ccl $X work/t3sub/cs work/t3_gtr_init_h "" 9125 ;;
    ucl) xl q${n}_ucl $X work/t3sub/g17_u40 work/t3_u55_init_h "" 9127 ;;
  esac
done
echo NZ_DONE
