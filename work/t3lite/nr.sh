#!/bin/zsh
# ★ 11/20 11:20 (1) 通しそのものの揺れ: qft23b_c951 と同じ構成・同じ種をもう 1 回(qft23b_c951r)。きっかけ: 置く点の中央値の得失 9/11 のうち 7 本の失は掴む段階(置く点は同じか良い)→ 偶然の揺れか分からない(同じ構成を 2 回通した組が無い。s6e_all2 は 6 本で止まっていた)
#   (2) 配布 4 課題 × init 10 の全重ね(qft23b_off951)と素(qft23b_offcl)。きっかけ: LB の「終了したのに衝突扱い」。手元の衝突 0/40 は素だけで、摂動つきは未測定。
#   gfb.sh の後に鍵を取る。写しは測定専用の work/t3sub_s6q_ft23b(聞き直しなし・記録つき)。印 NR_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; X=work/t3sub_s6q_ft23b; F=$HOME/dev/PARC2026_final/compe/t3/assets
until ( set -o noclobber; echo "nr $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
xl() {    # xl <名前> <課題の前置き> <init> <追加の引数> <ポート> <試行数>
  for k in 0 1; do rm -f $S/xl/$1_$k.xlog $S/xl/$1_$k.xlog.ans; done
  P=(); for k in 0 1; do PARC_T3_GT_DUMP=$S/xl/$1_gt PARC_T3_GDUMP=$S/xl/$1_$k XENV="T3_NOFIRE=1 T3_XLOG=$PWD/$S/xl/$1_$k.xlog" VIS_ONLY="" EXTRA="$B $4" $S/e2eqx.sh $1_$k $X $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
xl qft23b_c951r work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 951" 9141 2
xl qft23b_off951 work/t3sub/offb $F/init_files/libero_t3 "--cond-hard --cond-seed 951" 9143 10
xl qft23b_offcl work/t3sub/offb $F/init_files/libero_t3 "" 9145 10
echo NR_DONE
