#!/bin/zsh
# ★ 11/20 16:25 滑らかさの段の準備(ユーザーの指示): 今の頭(head_d3・並進の指数平均 0.3)の軌跡を Mac で取り、
#   採点の 9 項目(smq_metrics.py)と「jerk がどこに集まっているか」(smq_where.py)を見る。成功の判定には使わない(Mac は ±2。判定は Pod の厳密な対)。
#   写し work/t3sub_s6q_ft23b は測定専用(聞き直しなし T3_REQ=0 = qft23b の基準と同じ起こし方)。条件: cs60 摂動なし → cs60 全重ね 種 951(観測ノイズ込み)。印 SM1_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6q_ft23b
[ -e $S/fxh/sm1_ccl_tj ] || [ -e $S/fxh/sm1_c951_tj ] && { echo "★ 軌跡の置き場がもうある"; exit 1; }
until ( set -o noclobber; echo "sm1 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  P=(); for k in 0 1; do PARC_T3_TRAJ=$PWD/$S/fxh/$1_tj XENV="T3_REQ=0" VIS_ONLY="" EXTRA="$4" $S/e2eqx.sh $1_$k $D $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"
  ./venv/bin/python $S/smq_metrics.py $S/fxh/$1_tj > $S/fxh/$1_smq.txt 2>&1; tail -2 $S/fxh/$1_smq.txt | cut -c1-400; sleep 20 }
run sm1_ccl work/t3sub/cs work/t3_gtr_init_h "" 9161 2
run sm1_c951 work/t3sub/cs work/t3_gtr_init_h "$B --cond-hard --cond-seed 951" 9163 2
echo SM1_DONE
