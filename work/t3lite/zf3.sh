#!/bin/zsh
# ★ 11/21 zf3.sh = zf2.sh の写し + 網羅の地図の組: gx(gh 66 課題のうち毎日の物差し cs 30 に入っていない 36 課題 = work/t3sub/gx_{0,1}・各 18)・gx951(その全重ね)・fx(什器だけ 12 課題)・fx951。サーバの置き場(第 4 引数)は必須。印 ZF3_DONE
# ★ 11/21 測定専用の写し work/t3sub_kzp_zf(zf_patch.py。持っている間の物の高さの床 ZL + .03 を T3_ZFLOOR で変える口つき)を Mac で回す(sm2.sh と同じ形・軌跡つき)。
#   相手: 既定(.03)は提出の形 kzps と同じ動き → c951・ccl は sm2.sh の kzps_c951(46/60)・kzps_ccl(55/60)。c952・u951 は同じ写しを環境変数なしで回した版(名前の頭 zf03)。
#   Mac の揺れは片側 ±2/60。見るもの: 成功の得失 → 両方成功の対の step と 6 項(smq_pair.py)→ 這う本の数(creep_scan.py)。この写しは zip にしない。
#   usage: zf2.sh <名前の頭 例 zf02> "<サーバの環境変数 例 T3_ZFLOOR=.02。空なら既定>" "<回す組: c951 c952 ccl u951 ucl>"   印 ZF2_DONE(★ zf2.sh = zf1.sh の写し + 第 4 引数でサーバの置き場を変える。例 work/t3sub_kzs15_zf = kzs15s に zf_patch.py)
cd ~/dev/PARC2026_pre || exit 1; N=$1; XE=$2; SETS=(${=3}); S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=${4:?サーバの置き場}
[ -d $D/model_weights ] || { echo "★ 置き場が無い $D"; exit 1; }
for s in $SETS; do [ -e $S/fxh/${N}_${s}_tj ] && { echo "★ 軌跡の置き場がもうある ${N}_$s"; exit 1; }; done
until ( set -o noclobber; echo "zf3 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
echo "$(date +%H:%M) zf3 $N サーバ $D 環境変数 [$XE] 組 $SETS"
run() {   # run <名前> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  P=(); for k in 0 1; do PARC_T3_TRAJ=$PWD/$S/fxh/$1_tj XENV="$XE" VIS_ONLY="" EXTRA="$4" $S/e2eqx.sh $1_$k $D $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"
  ./venv/bin/python $S/smq_metrics.py $S/fxh/$1_tj > $S/fxh/$1_smq.txt 2>&1; tail -2 $S/fxh/$1_smq.txt | cut -c1-400; sleep 20 }
for s in $SETS; do
  case $s in
    c951) run ${N}_c951 work/t3sub/cs work/t3_gtr_init_h "$B --cond-hard --cond-seed 951" 9173 2;;
    c952) run ${N}_c952 work/t3sub/cs work/t3_gtr_init_h "$B --cond-hard --cond-seed 952" 9175 2;;
    ccl)  run ${N}_ccl work/t3sub/cs work/t3_gtr_init_h "" 9171 2;;
    u951) run ${N}_u951 work/t3sub/g17_u40 work/t3_u55_init_h "--cond-hard --cond-seed 951" 9155 2;;
    ucl)  run ${N}_ucl work/t3sub/g17_u40 work/t3_u55_init_h "" 9157 2;;
    gx)    run ${N}_gx work/t3sub/gx work/t3_gtr_init_h "" 9161 2;;
    gx951) run ${N}_gx951 work/t3sub/gx work/t3_gtr_init_h "$B --cond-hard --cond-seed 951" 9163 2;;
    fx)    run ${N}_fx work/t3sub/g17_fx work/t3_fx_init "" 9165 2;;
    fx951) run ${N}_fx951 work/t3sub/g17_fx work/t3_fx_init "$B --cond-hard --cond-seed 951" 9167 2;;
    *) echo "★ 知らない組 $s"; exit 1;;
  esac
done
echo ZF3_DONE
