#!/bin/zsh
# ★ 11/21 zf6.sh = zf5.sh の写し。2 つの組(シャード)を同時でなく順に回す = Qwen 4 本のサーバ(1 つ 9.3GB)を 2 つ並べると Mac(24GB)のスワップが 12GB を超えてディスクの空きが 5GB を切るため。時間は約 2 倍。印 ZF6_DONE
# ★ 11/21 zf5.sh = zf4.sh の写し + 什器の全部重ねの 2 つ目の種(fx952・ポート 9169)。印 ZF5_DONE
# ★ 11/21 zf4.sh = zf3.sh の写し + 第 5 引数で摂動を 1 種類だけ残す(VIS_ONLY: bg / view / noise。乱数の引きは全重ねと同じ = 全重ねの本と対になる)。全重ねの組(c951・fx951 など)と一緒に使う。什器の全重ねの切り分け用。印 ZF4_DONE
# ★ 11/21 測定専用の写し work/t3sub_kzp_zf(zf_patch.py。持っている間の物の高さの床 ZL + .03 を T3_ZFLOOR で変える口つき)を Mac で回す(sm2.sh と同じ形・軌跡つき)。
#   相手: 既定(.03)は提出の形 kzps と同じ動き → c951・ccl は sm2.sh の kzps_c951(46/60)・kzps_ccl(55/60)。c952・u951 は同じ写しを環境変数なしで回した版(名前の頭 zf03)。
#   Mac の揺れは片側 ±2/60。見るもの: 成功の得失 → 両方成功の対の step と 6 項(smq_pair.py)→ 這う本の数(creep_scan.py)。この写しは zip にしない。
#   usage: zf2.sh <名前の頭 例 zf02> "<サーバの環境変数 例 T3_ZFLOOR=.02。空なら既定>" "<回す組: c951 c952 ccl u951 ucl>"   印 ZF2_DONE(★ zf2.sh = zf1.sh の写し + 第 4 引数でサーバの置き場を変える。例 work/t3sub_kzs15_zf = kzs15s に zf_patch.py)
cd ~/dev/PARC2026_pre || exit 1; N=$1; XE=$2; SETS=(${=3}); S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=${4:?サーバの置き場}; VO=${5:-}
case "$VO" in ""|bg|view|noise) ;; *) echo "★ 知らない摂動 $VO"; exit 1;; esac
[ -d $D/model_weights ] || { echo "★ 置き場が無い $D"; exit 1; }
for s in $SETS; do [ -e $S/fxh/${N}_${s}_tj ] && { echo "★ 軌跡の置き場がもうある ${N}_$s"; exit 1; }; done
until ( set -o noclobber; echo "zf6 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
echo "$(date +%H:%M) zf6 $N サーバ $D 環境変数 [$XE] 組 $SETS 残す摂動 [$VO]"
run() {   # run <名前> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  for k in 0 1; do PARC_T3_TRAJ=$PWD/$S/fxh/$1_tj XENV="$XE" VIS_ONLY="$VO" EXTRA="$4" $S/e2eqx.sh $1_$k $D $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null ; done   # ★ zf6: 2 つの組を順に回す(同時に回さない)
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
    fx952) run ${N}_fx952 work/t3sub/g17_fx work/t3_fx_init "$B --cond-hard --cond-seed 952" 9169 2;;
    *) echo "★ 知らない組 $s"; exit 1;;
  esac
done
echo ZF6_DONE
