#!/bin/zsh
# ★ 11/22 01:25 全部重ねの絵で教え直した聞き直しの読み手(ft25r・取り置き 57 枚で掴む中央 9.1 → 2.0cm)を、提出の形で Mac の対に。
#   kzs15fd(= kzs15f + 学んだ「終わり」で聞き直し・REQ=bake_ft25r)対 kzs15f(聞き直しなし・4 本目 ft24a)。どちらも環境変数なし(提出の形のまま)。
#   組: off951 = 配布 4 課題 × init 10 の全部重ね(2 マグは今まで 0/10)・offcl = 同じ摂動なし・c951 = 学習済み 60 の全部重ね(物 1 つの課題で失 0 を確かめる)。
#   Qwen 5 本のサーバは 1 つ約 10GB → シャードは順に(zf6.sh と同じ理由)。印 RQ25_DONE
#   usage: nohup work/t3lite/rq25.sh "<組: off951 offcl c951>" "<版: kzs15fd kzs15f>" > work/t3lite/fxh/rq25.out 2>&1 &
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; F=$HOME/dev/PARC2026_final/compe/t3/assets
SETS=(${=1}); VERS=(${=2})
for v in $VERS; do [ -d work/t3sub_${v}s/model_weights ] || { echo "★ 置き場が無い $v"; exit 1; }; done
until ( set -o noclobber; echo "rq25 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <置き場> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  for k in 0 1; do [ -s $S/fxh/$1_$k.out ] && grep -aq '合計' $S/fxh/$1_$k.out && continue
    XENV="" VIS_ONLY="" EXTRA="$B $5" $S/e2eqx.sh $1_$k $2 $3_$k $4 $7 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null; sleep 15; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')" }
for s in $SETS; do for v in $VERS; do D=work/t3sub_${v}s
  case $s in
    off951) run rq_${v}_off951 $D work/t3sub/offb $F/init_files/libero_t3 "--cond-hard --cond-seed 951" 9181 10 ;;
    offcl)  run rq_${v}_offcl  $D work/t3sub/offb $F/init_files/libero_t3 "" 9183 10 ;;
    c951)   run rq_${v}_c951   $D work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 951" 9185 2 ;;
    *) echo "★ 知らない組 $s"; exit 1 ;;
  esac; done; done
echo "$(date +%H:%M) RQ25_DONE"
