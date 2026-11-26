#!/bin/zsh
# ★ 11/20 全重ねの上限その 2(測定専用の写し work/t3sub_s6k・聞き直しなし): 最初のコマの点(T3_PFIX)と掴み方の値(T3_GFIX)の両方を摂動なしの回(s6k_none)の同じ本の値に。
#   相手: s6k_all 32(何も直さない)・s6kx_all 34(掴み方だけ)・s6k_none 54(摂動なし)。戻る本数 = Qwen の点 + 視点の網を摂動に強くしたときの上限(Pod で Qwen を学習する価値の見積もり)。
#   残りは補正器(手首・正面の絵を毎コマ読む側)。u40 でも同じ(相手 s6k_u40_3 9・s6k_u40 26)。印 PFIX_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6k
until grep -q "DONEE2E3_DONE" $S/done_e2e3.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "pfix $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <摂動なしの回の名前> <ポート>
  P=(); for k in 0 1; do XENV="T3_CAMNET=1 T3_REQ=0 T3_GFIX=$PWD/$S/fxh/$4_$k.glog T3_PFIX=$PWD/$S/fxh/$4_$k.glog" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh $1_$k $D $2_$k $3 2 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run s6kp_all work/t3sub/cs work/t3_gtr_init_h s6k_none 9087
run s6kp_u40_3 work/t3sub/g17_u40 work/t3_u55_init s6k_u40 9089
echo PFIX_DONE
