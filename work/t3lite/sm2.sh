#!/bin/zsh
# ★ 11/20 提出の形の置き場(work/t3sub_<版>s。mk_t3kz.sh)を 環境変数なし で起こし、Mac で cs60 の 摂動なし → 全重ね 種 951(軌跡つき)を回す。
#   相手は同じ台本の形で取った基準 sm1(測定専用 ft23b・聞き直しなし: 摂動なし 54/60・全重ね 33/60)。Mac は描画が Pod と違う = 積み上げの得が別の描画でも出るかの確認を兼ねる。
#   Mac の揺れは片側 ±2/60(全重ねは t=0 だけ厳密な対)。採否の判定は Pod の厳密な対で。usage: sm2.sh <kzp|kza|kzn|kzan>  印 SM2_DONE
cd ~/dev/PARC2026_pre || exit 1; V=$1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_${V}s; N=${V}s
[ -d $D/model_weights ] || { echo "★ 置き場が無い $D"; exit 1; }
[ -e $S/fxh/${N}_ccl_tj ] || [ -e $S/fxh/${N}_c951_tj ] && { echo "★ 軌跡の置き場がもうある"; exit 1; }
until ( set -o noclobber; echo "sm2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  P=(); for k in 0 1; do PARC_T3_TRAJ=$PWD/$S/fxh/$1_tj XENV="" VIS_ONLY="" EXTRA="$4" $S/e2eqx.sh $1_$k $D $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"
  ./venv/bin/python $S/smq_metrics.py $S/fxh/$1_tj > $S/fxh/$1_smq.txt 2>&1; tail -2 $S/fxh/$1_smq.txt | cut -c1-400; sleep 20 }
run ${N}_c951 work/t3sub/cs work/t3_gtr_init_h "$B --cond-hard --cond-seed 951" 9173 2
run ${N}_ccl work/t3sub/cs work/t3_gtr_init_h "" 9171 2
echo SM2_DONE
