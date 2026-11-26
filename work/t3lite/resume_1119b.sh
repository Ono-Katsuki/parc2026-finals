#!/bin/zsh
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1

until ( set -o noclobber; echo "r1119b $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <構成> <課題の分け方の前置き> <init> <全重ねなら 3> <ポート>
  P=(); for k in 0 1; do rm -f $PWD/$S/fxh/$1_$k.plog $PWD/$S/fxh/$1_$k.clog; X="T3_PLOG=$PWD/$S/fxh/$1_$k.plog T3_CAMLOG=$PWD/$S/fxh/$1_$k.clog"; E="$B"; [ "$5" = 3 ] && { X="T3_CAMNET=1 $X"; E="$B --cond-hard --cond-seed 951"; }
    XENV="$X" VIS_ONLY="" EXTRA="$E" $S/e2eqx.sh $1_$k $2 $3_$k $4 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
# ★ 11/19 3:05 構成 r = p5 + 什器の型を 3 本目の Qwen の途中の層(12 層)から読む頭(jevfx.py。名前の表も DINO の網も引かない)。
#   什器の課題(素・全重ね)を p5_fx 17/24・p5_fx3 2/24 と対で、全重ね gtrh を pg_3 15/60 と対で(誤認が無いか)。印 R8_DONE
run r_fx work/t3sub_r work/t3sub/g17_fx work/t3_fx_init 0 8943
run r_fx3 work/t3sub_r work/t3sub/g17_fx work/t3_fx_init 3 8945
run r_3 work/t3sub_r work/t3sub/cs work/t3_gtr_init_h 3 8947
echo "$(date +%H:%M) R8_DONE"
